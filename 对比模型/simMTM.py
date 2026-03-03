import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# -------------------------- 1. 多掩码生成（论文3.1节） --------------------------
def generate_multiple_masks(x, mask_ratio=0.5, num_masks=3):
    """
    为单个时间序列生成多个随机掩码版本
    x: [seq_len, input_dim]
    mask_ratio: 掩码比例
    num_masks: 掩码版本数量（论文默认3）
    return: 多个掩码序列 [num_masks, seq_len, input_dim]
    """
    seq_len, input_dim = x.shape
    mask = torch.rand(num_masks, seq_len, 1) < mask_ratio  # [M, L, 1]
    mask = mask.expand(-1, -1, input_dim)  # [M, L, C]
    masked_x = x.unsqueeze(0).repeat(num_masks, 1, 1)  # [M, L, C]
    masked_x[mask] = 0.0  # 掩码位置置0
    return masked_x


# -------------------------- 2. 编码器与投影器（论文3.1节） --------------------------
class Encoder(nn.Module):
    """1D-ResNet编码器（分类任务默认 backbone，论文4.1节）"""

    def __init__(self, input_dim=1, hidden_dim=128, num_layers=3):
        super().__init__()
        self.input_proj = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(hidden_dim)
            ))
            self.layers.append(nn.ReLU())

    def forward(self, x, return_seq=False):
        """
        x: [batch_size, seq_len, input_dim]
        return_seq: 是否返回序列特征（重建用）或全局特征（分类用）
        """
        x = x.transpose(1, 2)  # [batch, C, L]
        x = self.input_proj(x)  # [batch, hidden_dim, L]
        for i in range(0, len(self.layers), 2):
            residual = x
            x = self.layers[i](x)  # 残差块
            x = x + residual
            x = self.layers[i + 1](x)  # ReLU
        if return_seq:
            return x.transpose(1, 2)  # [batch, L, hidden_dim]（点级特征）
        else:
            return x.mean(dim=-1)  # [batch, hidden_dim]（全局特征）


class Projector(nn.Module):
    """序列级投影器：将点级特征映射为序列级表示（论文3.1节）"""

    def __init__(self, hidden_dim=128, proj_dim=64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim)
        )

    def forward(self, x):
        """
        x: [batch_size, seq_len, hidden_dim]（点级特征）
        return: 序列级表示 [batch_size, proj_dim]
        """
        x = x.mean(dim=1)  # 时间维度平均池化
        return self.proj(x)


# -------------------------- 3. 解码器（论文3.1节） --------------------------
class Decoder(nn.Module):
    """点级重建解码器：从聚合特征重建原始序列"""

    def __init__(self, hidden_dim=128, output_dim=1):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        """
        x: [batch_size, seq_len, hidden_dim]（聚合后的点级特征）
        return: 重建序列 [batch_size, seq_len, output_dim]
        """
        return self.decoder(x)


# -------------------------- 4. SimMTM 预训练模型（论文3.1-3.2节） --------------------------
class SimMTM_Pretrainer(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=128, proj_dim=64, num_masks=3, mask_ratio=0.5, temperature=0.1):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dim)
        self.projector = Projector(hidden_dim, proj_dim)
        self.decoder = Decoder(hidden_dim, input_dim)
        self.num_masks = num_masks
        self.mask_ratio = mask_ratio
        self.temperature = temperature

    def compute_series_similarity(self, s1, s2):
        """计算序列级表示的余弦相似度"""
        s1_norm = F.normalize(s1, p=2, dim=-1)
        s2_norm = F.normalize(s2, p=2, dim=-1)
        return torch.matmul(s1_norm, s2_norm.transpose(-2, -1))  # [batch, batch]

    def pointwise_aggregation(self, z_list, sim_matrix, batch_idx):
        """
        基于相似度的点级特征聚合
        z_list: 掩码序列的点级特征列表 [num_masks, batch, L, hidden_dim]
        sim_matrix: 序列级相似度矩阵 [batch*(1+num_masks), batch*(1+num_masks)]
        batch_idx: 原始序列在批次中的索引
        """
        batch_size = z_list[0].shape[0]
        agg_z = []
        for i in range(batch_size):
            # 原始序列的序列级表示索引
            original_idx = batch_idx[i]
            # 所有相关序列（原始+自身掩码）的相似度
            sim = sim_matrix[original_idx, :]  # [batch*(1+num_masks)]
            # 筛选自身掩码序列的相似度（排除其他样本的序列）
            mask_start = batch_size + i * self.num_masks
            mask_end = mask_start + self.num_masks
            mask_sim = sim[mask_start:mask_end]  # [num_masks]
            # softmax归一化相似度作为权重
            weights = F.softmax(mask_sim / self.temperature, dim=0).unsqueeze(-1).unsqueeze(-1)  # [M, 1, 1]
            # 加权聚合多个掩码序列的点级特征
            z_mask = torch.stack([z_list[m][i] for m in range(self.num_masks)])  # [M, L, hidden_dim]
            agg_z_i = (weights * z_mask).sum(dim=0)  # [L, hidden_dim]
            agg_z.append(agg_z_i)
        return torch.stack(agg_z)  # [batch, L, hidden_dim]

    def forward(self, x):
        """
        x: [batch_size, seq_len, input_dim]
        return: 重建损失 + 约束损失
        """
        batch_size, seq_len, input_dim = x.shape

        # 1. 生成多个掩码序列
        masked_x_list = []
        for i in range(batch_size):
            masked_x = generate_multiple_masks(x[i], self.mask_ratio, self.num_masks)
            masked_x_list.append(masked_x)
        masked_x = torch.cat(masked_x_list, dim=0)  # [batch*M, L, C]

        # 2. 编码所有序列（原始+掩码）
        # 原始序列编码
        z_original = self.encoder(x, return_seq=True)  # [batch, L, hidden_dim]
        s_original = self.projector(z_original)  # [batch, proj_dim]
        # 掩码序列编码
        z_masked = self.encoder(masked_x, return_seq=True)  # [batch*M, L, hidden_dim]
        s_masked = self.projector(z_masked)  # [batch*M, proj_dim]

        # 3. 计算序列级相似度
        all_s = torch.cat([s_original, s_masked], dim=0)  # [batch*(1+M), proj_dim]
        sim_matrix = self.compute_series_similarity(all_s, all_s)  # [batch*(1+M), batch*(1+M)]

        # 4. 点级聚合（仅用自身掩码序列聚合重建原始序列）
        z_masked_list = [z_masked[i * batch_size:(i + 1) * batch_size] for i in
                         range(self.num_masks)]  # M * [batch, L, hidden_dim]
        batch_idx = torch.arange(batch_size)  # 原始序列在all_s中的索引（前batch个）
        agg_z = self.pointwise_aggregation(z_masked_list, sim_matrix, batch_idx)  # [batch, L, hidden_dim]

        # 5. 重建原始序列
        x_recon = self.decoder(agg_z)  # [batch, L, C]
        recon_loss = F.mse_loss(x_recon, x)

        # 6. 流形约束损失（论文3.2节）
        # 正样本对：原始序列与自身掩码序列
        # 负样本对：原始序列与其他样本（原始+掩码）
        pos_mask = torch.zeros_like(sim_matrix)
        neg_mask = torch.ones_like(sim_matrix)
        for i in range(batch_size):
            # 正样本掩码：自身掩码序列的索引
            mask_start = batch_size + i * self.num_masks
            mask_end = mask_start + self.num_masks
            pos_mask[i, mask_start:mask_end] = 1.0
            # 负样本掩码：排除自身和自身掩码序列
            neg_mask[i, i] = 0.0
            neg_mask[i, mask_start:mask_end] = 0.0

        # 计算约束损失
        logits = sim_matrix / self.temperature
        logits = logits - torch.max(logits, dim=-1, keepdim=True)[0].detach()  # 数值稳定
        exp_logits = torch.exp(logits)
        pos_logits = (exp_logits * pos_mask).sum(dim=-1)
        neg_logits = (exp_logits * neg_mask).sum(dim=-1)
        constraint_loss = -torch.log(pos_logits / (pos_logits + neg_logits + 1e-8)).mean()

        # 总损失（论文用自适应权重，此处简化为固定权重1.0）
        total_loss = recon_loss + constraint_loss
        return total_loss


# -------------------------- 5. 数据集加载与分类流程 --------------------------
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


# -------------------------- 6. 分类头与微调逻辑 --------------------------
class Classifier(nn.Module):
    def __init__(self, hidden_dim=128, num_classes=2):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, num_classes)
        )

    def forward(self, x):
        """x: [batch_size, hidden_dim]"""
        return self.classifier(x)


def finetune_classifier(pretrained_encoder, train_loader, test_loader, num_classes=2, epochs=50, lr=1e-3,
                        device='cuda'):
    """微调分类器"""
    # 冻结编码器部分参数（可选，小数据集建议冻结）
    for param in pretrained_encoder.parameters():
        param.requires_grad = False

    # 构建分类模型
    hidden_dim = pretrained_encoder.input_proj.out_channels
    model = nn.Sequential(
        pretrained_encoder,
        Classifier(hidden_dim, num_classes)
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_test_acc = 0.0
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device).squeeze()
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.shape[0]
        avg_train_loss = train_loss / len(train_loader.dataset)
        scheduler.step()

        # 测试阶段
        model.eval()
        test_preds, test_trues = [], []
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(device)
                logits = model(batch_x)
                preds = torch.argmax(logits, dim=1)
                test_preds.extend(preds.cpu().numpy())
                test_trues.extend(batch_y.numpy().squeeze())
        test_acc = accuracy_score(test_trues, test_preds)

        if test_acc > best_test_acc:
            best_test_acc = test_acc

        if (epoch + 1) % 10 == 0:
            print(
                f"Finetune Epoch [{epoch + 1}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Test Acc: {test_acc:.4f}")

    print(f"\nBest Test Accuracy: {best_test_acc * 100:.2f}%")
    return model, best_test_acc


# -------------------------- 7. 运行示例（UCR数据集） --------------------------
if __name__ == "__main__":
    # 超参数（遵循论文实验设置）
    INPUT_DIM = 1  # 单变量=1，多变量设为特征数
    HIDDEN_DIM = 128  # 编码器隐藏层维度
    PROJ_DIM = 64  # 投影器输出维度
    NUM_MASKS = 3  # 掩码版本数量（论文默认3）
    MASK_RATIO = 0.5  # 掩码比例（论文默认50%）
    PRETRAIN_EPOCHS = 100  # 预训练轮数
    FINETUNE_EPOCHS = 50  # 微调轮数
    BATCH_SIZE = 16
    LR = 1e-3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 加载数据集（UCR Epilepsy）
    print("Loading dataset...")
    train_data, train_labels = load_ucr_data("Epilepsy_TRAIN.txt")
    test_data, test_labels = load_ucr_data("Epilepsy_TEST.txt")

    train_dataset = TimeSeriesClsDataset(train_data, train_labels)
    test_dataset = TimeSeriesClsDataset(test_data, test_labels)

    pretrain_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 2. SimMTM无监督预训练
    print("\nStarting SimMTM pretraining...")
    pretrainer = SimMTM_Pretrainer(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        proj_dim=PROJ_DIM,
        num_masks=NUM_MASKS,
        mask_ratio=MASK_RATIO
    ).to(DEVICE)

    optimizer = torch.optim.Adam(pretrainer.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PRETRAIN_EPOCHS)

    pretrainer.train()
    for epoch in range(PRETRAIN_EPOCHS):
        total_loss = 0.0
        for batch_x, _ in pretrain_loader:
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

    # 3. 微调分类器
    print("\nFinetuning classifier...")
    finetune_model, best_acc = finetune_classifier(
        pretrained_encoder=pretrainer.encoder,
        train_loader=train_loader,
        test_loader=test_loader,
        num_classes=len(np.unique(train_labels)),
        epochs=FINETUNE_EPOCHS,
        lr=LR,
        device=DEVICE
    )