import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import random


# -------------------------- 1. 频率-时间增强（FTAug，论文3.1节） --------------------------
class FTAug:
    """频率-时间增强：随机裁剪（时间域）+ 频率混合（频率域）"""

    def __init__(self, crop_ratio=0.7, mix_ratio=0.3):
        self.crop_ratio = crop_ratio  # 裁剪后保留的序列长度比例
        self.mix_ratio = mix_ratio  # 频率混合比例

    def random_crop(self, x):
        """随机裁剪（保留重叠区域用于对比学习）"""
        seq_len = x.shape[0]
        crop_len = int(seq_len * self.crop_ratio)
        # 采样两个重叠的裁剪区间 [a1, b1] 和 [a2, b2]
        a1 = random.randint(0, seq_len - crop_len)
        b1 = a1 + crop_len
        a2 = random.randint(a1, b1 - int(crop_len * 0.5))  # 保证重叠率≥50%
        b2 = a2 + crop_len
        return x[a1:b1], x[a2:b2], (a2, b1)  # 返回两个裁剪序列和重叠区间

    def frequency_mix(self, x1, x2):
        """频率混合：交换部分频率分量"""
        # FFT变换
        f1 = torch.fft.fft(x1, dim=0)
        f2 = torch.fft.fft(x2, dim=0)
        # 随机选择要混合的频率分量
        seq_len = x1.shape[0]
        mix_mask = torch.rand(seq_len, 1) < self.mix_ratio  # [seq_len, 1]
        # 频率混合
        f_mix = torch.where(mix_mask, f2, f1)
        # 逆FFT返回时间域
        x_mix = torch.fft.ifft(f_mix, dim=0).real
        return x_mix

    def __call__(self, x):
        """
        x: [seq_len, input_dim] 单条时间序列
        return: 两个增强视图 x1, x2 + 重叠区间 (start, end)
        """
        # 随机裁剪
        x_crop1, x_crop2, (overlap_start, overlap_end) = self.random_crop(x)
        # 频率混合
        x1 = self.frequency_mix(x_crop1, x_crop2)
        x2 = self.frequency_mix(x_crop2, x_crop1)
        # 提取重叠区域（用于对比学习的对齐）
        x1_overlap = x1[overlap_start - x_crop1.start:overlap_end - x_crop1.start]
        x2_overlap = x2[overlap_start - x_crop2.start:overlap_end - x_crop2.start]
        return x1_overlap, x2_overlap


# -------------------------- 2. TCN编码器（论文实验用 backbone） --------------------------
class TCNBlock(nn.Module):
    """TCN块：因果卷积+残差连接"""

    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.2):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=(kernel_size - 1) * dilation, dilation=dilation
        )
        self.norm = nn.BatchNorm1d(out_channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        # 残差投影
        self.res_proj = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        """x: [batch_size, channels, seq_len]"""
        residual = self.res_proj(x)
        out = self.conv(x)
        out = self.norm(out)
        out = self.activation(out)
        out = self.dropout(out)
        return out + residual


class TCNEncoder(nn.Module):
    """TCN编码器：堆叠TCN块提取时序特征"""

    def __init__(self, input_dim=1, hidden_dim=64, num_layers=4, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Conv1d(input_dim, hidden_dim, 1)
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            dilation = 2 ** i  # dilation 指数增长
            self.layers.append(TCNBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=dilation, dropout=dropout))
        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x, return_seq=False):
        """
        x: [batch_size, seq_len, input_dim]
        return_seq: 是否返回序列特征（用于对比学习），否则返回全局特征（用于分类）
        """
        x = x.transpose(1, 2)  # [batch, input_dim, seq_len]
        x = self.input_proj(x)  # [batch, hidden_dim, seq_len]
        for layer in self.layers:
            x = layer(x)  # [batch, hidden_dim, seq_len]
        if return_seq:
            return x.transpose(1, 2)  # [batch, seq_len, hidden_dim]（段级特征）
        else:
            x = self.global_pool(x).squeeze(-1)  # [batch, hidden_dim]（实例级特征）
            return x


# -------------------------- 3. 双宇宙硬负样本生成（论文3.2节） --------------------------
def generate_universums(r1, r2, lambda1=0.3, lambda2=0.3):
    """
    生成双宇宙硬负样本：时间级（temp）和实例级（inst）
    r1, r2: [batch_size, seq_len, hidden_dim] 两个增强视图的序列特征
    lambda1/lambda2: 混合系数（≤0.5，确保负样本主导）
    return: 时间级硬负样本 + 实例级硬负样本
    """
    batch_size, seq_len, hidden_dim = r1.shape

    # 1. 时间级宇宙（同一实例不同时间戳混合）
    temp_mask = torch.randperm(seq_len, device=r1.device)  # 随机时间戳排列
    r1_temp = lambda1 * r1 + (1 - lambda1) * r1[:, temp_mask, :]
    r2_temp = lambda1 * r2 + (1 - lambda1) * r2[:, temp_mask, :]

    # 2. 实例级宇宙（不同实例同一时间戳混合）
    inst_mask = torch.randperm(batch_size, device=r1.device)  # 随机实例排列
    r1_inst = lambda2 * r1 + (1 - lambda2) * r1[inst_mask, :, :]
    r2_inst = lambda2 * r2 + (1 - lambda2) * r2[inst_mask, :, :]

    return (r1_temp, r2_temp), (r1_inst, r2_inst)


# -------------------------- 4. 对比损失与重建损失（论文3.3-3.4节） --------------------------
class DualContrastiveLoss(nn.Module):
    """双对比损失：时间级 + 实例级"""

    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def compute_contrastive_loss(self, q, k, negatives):
        """
        q, k: [batch_size, seq_len, hidden_dim] 正样本对
        negatives: list of [batch_size, seq_len, hidden_dim] 负样本集合
        """
        batch_size, seq_len, hidden_dim = q.shape
        # 正样本相似度
        pos_sim = torch.sum(q * k, dim=-1) / self.temperature  # [batch, seq_len]
        # 负样本相似度
        neg_sim = []
        for neg in negatives:
            neg_sim.append(torch.sum(q * neg, dim=-1) / self.temperature)  # [batch, seq_len]
        neg_sim = torch.stack(neg_sim, dim=-1)  # [batch, seq_len, num_neg]
        # 合并计算softmax
        logits = torch.cat([pos_sim.unsqueeze(-1), neg_sim], dim=-1)  # [batch, seq_len, 1+num_neg]
        labels = torch.zeros(batch_size, seq_len, dtype=torch.long, device=q.device)  # 正样本在第0列
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
        return loss

    def forward(self, r1, r2, temp_negatives, inst_negatives):
        """
        r1, r2: 正样本对特征
        temp_negatives: 时间级负样本对 (r1_temp, r2_temp)
        inst_negatives: 实例级负样本对 (r1_inst, r2_inst)
        """
        # 负样本集合：时间级负样本 + 实例级负样本
        negatives = [temp_negatives[0], temp_negatives[1], inst_negatives[0], inst_negatives[1]]
        # 计算双向对比损失（r1→r2 和 r2→r1）
        loss1 = self.compute_contrastive_loss(r1, r2, negatives)
        loss2 = self.compute_contrastive_loss(r2, r1, negatives)
        return (loss1 + loss2) / 2


class TimeReconstructionLoss(nn.Module):
    """时间重建损失：掩码重建"""

    def __init__(self, mask_ratio=0.2):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.mse = nn.MSELoss()

    def generate_mask(self, x):
        """生成随机掩码：[batch_size, seq_len, input_dim]"""
        batch_size, seq_len, input_dim = x.shape
        mask = torch.rand(batch_size, seq_len, 1, device=x.device) < self.mask_ratio
        return mask.expand(-1, -1, input_dim)  # [batch, seq_len, input_dim]

    def forward(self, x, x_recon, mask):
        """
        x: 原始序列 [batch_size, seq_len, input_dim]
        x_recon: 重建序列 [batch_size, seq_len, input_dim]
        mask: 掩码 [batch_size, seq_len, input_dim]
        """
        # 仅计算掩码区域的重建损失
        masked_x = x * mask
        masked_recon = x_recon * mask
        loss = self.mse(masked_recon, masked_x)
        return loss


# -------------------------- 5. TimesURL预训练模型 --------------------------
class TimesURL_Pretrainer(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, num_tcn_layers=4, temperature=0.1, mask_ratio=0.2):
        super().__init__()
        # 编码器（共享权重）
        self.encoder = TCNEncoder(input_dim, hidden_dim, num_tcn_layers)
        # 重建解码器
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, input_dim)
        )
        # 损失函数
        self.dual_contrastive_loss = DualContrastiveLoss(temperature)
        self.reconstruction_loss = TimeReconstructionLoss(mask_ratio)
        self.ftaug = FTAug()

    def forward(self, x_batch):
        """
        x_batch: [batch_size, seq_len, input_dim]
        return: 总损失
        """
        batch_size = x_batch.shape[0]
        # 1. 生成增强视图和掩码序列
        aug1_list, aug2_list, mask_list = [], [], []
        for x in x_batch:
            # FTAug生成两个增强视图
            x1, x2 = self.ftaug(x)
            # 生成掩码
            mask = self.reconstruction_loss.generate_mask(x1.unsqueeze(0))[0]
            aug1_list.append(x1)
            aug2_list.append(x2)
            mask_list.append(mask)
        # 对齐序列长度（取最小长度，避免padding）
        min_len = min([x.shape[0] for x in aug1_list])
        aug1 = torch.stack([x[:min_len] for x in aug1_list])  # [batch, min_len, input_dim]
        aug2 = torch.stack([x[:min_len] for x in aug2_list])
        mask = torch.stack([m[:min_len] for m in mask_list])

        # 2. 编码得到序列特征（段级特征）
        r1 = self.encoder(aug1, return_seq=True)  # [batch, min_len, hidden_dim]
        r2 = self.encoder(aug2, return_seq=True)

        # 3. 生成双宇宙硬负样本
        temp_neg, inst_neg = generate_universums(r1, r2)

        # 4. 计算双对比损失
        contrastive_loss = self.dual_contrastive_loss(r1, r2, temp_neg, inst_neg)

        # 5. 计算重建损失（用增强视图1的编码重建原始增强视图1）
        x_recon = self.decoder(r1)  # [batch, min_len, input_dim]
        recon_loss = self.reconstruction_loss(aug1, x_recon, mask)

        # 6. 总损失（α=0.1，论文默认平衡系数）
        total_loss = contrastive_loss + 0.1 * recon_loss
        return total_loss

    def extract_features(self, x_batch):
        """提取实例级特征（用于分类）"""
        self.eval()
        with torch.no_grad():
            features = self.encoder(x_batch)  # [batch, hidden_dim]
        return features.cpu().numpy()


# -------------------------- 6. 数据集加载与分类流程 --------------------------
class TimeSeriesClsDataset(Dataset):
    def __init__(self, data, labels, normalize=True):
        self.labels = labels
        # 数据标准化
        if normalize:
            scaler = StandardScaler()
            num_samples, seq_len, input_dim = data.shape
            data = data.reshape(-1, input_dim)
            data = scaler.fit_transform(data)
            data = data.reshape(num_samples, seq_len, input_dim)
        self.data = torch.FloatTensor(data)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx], torch.LongTensor([self.labels[idx]])


def load_ucr_data(file_path):
    """加载UCR单变量数据集"""
    data = np.loadtxt(file_path, delimiter=',')
    labels = data[:, 0].astype(int)
    # 标签归一化（0开始连续整数）
    unique_labels = np.unique(labels)
    label_map = {l: i for i, l in enumerate(unique_labels)}
    labels = np.array([label_map[l] for l in labels])
    # 重塑为[num_samples, seq_len, 1]
    seq_len = data.shape[1] - 1
    data = data[:, 1:].reshape(-1, seq_len, 1)
    return data, labels


# -------------------------- 7. 运行示例（UCR数据集） --------------------------
if __name__ == "__main__":
    # 超参数（遵循论文实验设置）
    INPUT_DIM = 1  # 单变量=1，多变量设为特征数
    HIDDEN_DIM = 64  # 编码维度
    NUM_TCN_LAYERS = 4  # TCN层数
    BATCH_SIZE = 16
    PRETRAIN_EPOCHS = 100  # 预训练轮数
    LR = 1e-3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 加载数据集（UCR FordA）
    print("Loading dataset...")
    train_data, train_labels = load_ucr_data("FordA_TRAIN.txt")
    test_data, test_labels = load_ucr_data("FordA_TEST.txt")

    train_dataset = TimeSeriesClsDataset(train_data, train_labels)
    test_dataset = TimeSeriesClsDataset(test_data, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 2. TimesURL无监督预训练
    print("\nStarting TimesURL pretraining...")
    pretrainer = TimesURL_Pretrainer(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_tcn_layers=NUM_TCN_LAYERS
    ).to(DEVICE)

    optimizer = torch.optim.Adam(pretrainer.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PRETRAIN_EPOCHS)

    pretrainer.train()
    for epoch in range(PRETRAIN_EPOCHS):
        total_loss = 0.0
        for batch_x, _ in train_loader:
            batch_x = batch_x.to(DEVICE)
            optimizer.zero_grad()
            loss = pretrainer(batch_x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_x.shape[0]

        avg_loss = total_loss / len(train_dataset)
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"Pretrain Epoch [{epoch + 1}/{PRETRAIN_EPOCHS}] | Avg Loss: {avg_loss:.4f}")

    # 3. 提取训练集和测试集的特征
    print("\nExtracting features...")
    train_features = []
    train_true_labels = []
    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(DEVICE)
        feat = pretrainer.extract_features(batch_x)
        train_features.extend(feat)
        train_true_labels.extend(batch_y.numpy().squeeze())

    test_features = []
    test_true_labels = []
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(DEVICE)
        feat = pretrainer.extract_features(batch_x)
        test_features.extend(feat)
        test_true_labels.extend(batch_y.numpy().squeeze())

    train_features = np.array(train_features)
    test_features = np.array(test_features)

    # 4. 训练SVM分类器（论文用RBF核SVM）
    print("\nTraining SVM classifier...")
    svm = SVC(kernel='rbf', C=1.0, gamma='scale')
    svm.fit(train_features, train_true_labels)

    # 5. 评估分类性能
    train_pred = svm.predict(train_features)
    test_pred = svm.predict(test_features)

    train_acc = accuracy_score(train_true_labels, train_pred)
    test_acc = accuracy_score(test_true_labels, test_pred)

    print(f"\nTrain Accuracy: {train_acc * 100:.2f}%")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")