import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import random


# -------------------------- 1. 时间序列专用增强（论文3.1节） --------------------------
class TimeSeriesAugmentor:
    """强弱增强组合：弱增强（缩放+抖动）+ 强增强（置换+抖动）"""

    def __init__(self, weak_jitter=0.05, strong_jitter=0.2, scale_ratio=2.0, num_segments=10):
        self.weak_jitter = weak_jitter  # 弱增强抖动强度
        self.strong_jitter = strong_jitter  # 强增强抖动强度
        self.scale_ratio = scale_ratio  # 缩放比例
        self.num_segments = num_segments  # 置换分段数

    def weak_augment(self, x):
        """弱增强：缩放 + 轻微抖动"""
        # 缩放
        scale = np.random.uniform(1 / self.scale_ratio, self.scale_ratio)
        x_scaled = x * scale
        # 抖动
        jitter = torch.randn_like(x_scaled) * self.weak_jitter
        return x_scaled + jitter

    def strong_augment(self, x):
        """强增强：分段置换 + 较强抖动"""
        seq_len, input_dim = x.shape
        # 分段置换
        segment_len = seq_len // self.num_segments
        segments = [x[i * segment_len:(i + 1) * segment_len] for i in range(self.num_segments)]
        random.shuffle(segments)
        x_permuted = torch.cat(segments, dim=0)
        # 补全长度（处理seq_len不能被num_segments整除的情况）
        if len(x_permuted) < seq_len:
            x_permuted = torch.cat([x_permuted, x[len(x_permuted):]], dim=0)
        # 抖动
        jitter = torch.randn_like(x_permuted) * self.strong_jitter
        return x_permuted + jitter

    def __call__(self, x):
        """生成弱增强和强增强视图"""
        x_weak = self.weak_augment(x)
        x_strong = self.strong_augment(x)
        return x_weak, x_strong


# -------------------------- 2. 编码器（论文3.1节） --------------------------
class Encoder(nn.Module):
    """3块卷积编码器（论文默认 backbone）"""

    def __init__(self, input_dim=1, hidden_dim=64):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            # 第一块
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.MaxPool1d(2),
            # 第二块
            nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            # 第三块
            nn.Conv1d(hidden_dim * 2, hidden_dim * 4, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim * 4),
            nn.ReLU()
        )
        self.output_dim = hidden_dim * 4

    def forward(self, x):
        """
        x: [batch_size, seq_len, input_dim]
        return:  latent特征 [batch_size, seq_len//4, output_dim]（下采样4倍）
        """
        x = x.transpose(1, 2)  # [batch, input_dim, seq_len]
        x = self.conv_blocks(x)  # [batch, output_dim, seq_len//4]
        return x.transpose(1, 2)  # [batch, seq_len//4, output_dim]


# -------------------------- 3. 时序对比模块（论文3.2节） --------------------------
class TemporalContrasting(nn.Module):
    """时序对比：跨视图未来预测"""

    def __init__(self, input_dim=256, hidden_dim=128, K=5):
        super().__init__()
        self.K = K  # 预测未来K个时间步
        self.autoregressive = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=input_dim,
                nhead=4,
                dim_feedforward=hidden_dim,
                batch_first=True,
                norm_first=True
            ),
            num_layers=4
        )
        self.predict_heads = nn.ModuleList([
            nn.Linear(input_dim, input_dim) for _ in range(K)
        ])

    def forward(self, z_weak, z_strong):
        """
        z_weak: 弱增强视图特征 [batch, seq_len, dim]
        z_strong: 强增强视图特征 [batch, seq_len, dim]
        return: 双向时序对比损失
        """
        batch_size, seq_len, dim = z_weak.shape
        max_t = seq_len - self.K  # 最大起始时间步（确保能预测K个未来步）
        if max_t <= 0:
            raise ValueError(f"序列长度{seq_len}过短，需大于K={self.K}")

        # 1. 强→弱 预测损失（L_TC^s）
        loss_s = 0.0
        for t in range(max_t):
            # 强增强的过去特征（1~t）
            z_s_past = z_strong[:, :t + 1, :]
            # 自回归建模上下文
            c_s = self.autoregressive(z_s_past)[:, -1, :]  # [batch, dim]（取最后一个时间步的上下文）
            # 预测弱增强的未来K个时间步（t+1~t+K）
            for k in range(self.K):
                z_w_future = z_weak[:, t + k + 1, :]  # [batch, dim]
                pred = self.predict_heads[k](c_s)  # [batch, dim]
                # 对比损失（批次内其他样本为负样本）
                logits = torch.matmul(pred, z_w_future.T)  # [batch, batch]
                labels = torch.arange(batch_size, device=z_weak.device)
                loss_s += F.cross_entropy(logits, labels)
        loss_s /= (max_t * self.K)

        # 2. 弱→强 预测损失（L_TC^w）
        loss_w = 0.0
        for t in range(max_t):
            # 弱增强的过去特征（1~t）
            z_w_past = z_weak[:, :t + 1, :]
            # 自回归建模上下文
            c_w = self.autoregressive(z_w_past)[:, -1, :]  # [batch, dim]
            # 预测强增强的未来K个时间步（t+1~t+K）
            for k in range(self.K):
                z_s_future = z_strong[:, t + k + 1, :]  # [batch, dim]
                pred = self.predict_heads[k](c_w)  # [batch, dim]
                # 对比损失（批次内其他样本为负样本）
                logits = torch.matmul(pred, z_s_future.T)  # [batch, batch]
                labels = torch.arange(batch_size, device=z_weak.device)
                loss_w += F.cross_entropy(logits, labels)
        loss_w /= (max_t * self.K)

        return (loss_s + loss_w) / 2


# -------------------------- 4. 上下文对比模块（论文3.3节） --------------------------
class ContextualContrasting(nn.Module):
    """上下文对比：无监督/监督"""

    def __init__(self, input_dim=256, temperature=0.2):
        super().__init__()
        self.temperature = temperature
        self.projection = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, input_dim)
        )

    def compute_contrastive_loss(self, features, labels=None):
        """
        features: [2*batch_size, dim]（weak+strong视图）
        labels: 若为None则无监督（仅同一样本的两个视图为正样本），否则监督（同标签为正样本）
        """
        batch_size = features.shape[0] // 2
        # L2归一化
        features = F.normalize(features, p=2, dim=-1)
        # 投影
        proj_features = self.projection(features)  # [2*batch, dim]
        # 计算相似度矩阵
        sim_matrix = torch.matmul(proj_features, proj_features.T) / self.temperature  # [2*batch, 2*batch]
        # 掩码：排除自身
        mask_self = torch.eye(2 * batch_size, device=features.device) == 1
        sim_matrix = sim_matrix.masked_fill(mask_self, -1e9)

        if labels is None:
            # 无监督：正样本对为（weak_i, strong_i）和（strong_i, weak_i）
            mask_pos = torch.zeros_like(sim_matrix)
            for i in range(batch_size):
                mask_pos[i, batch_size + i] = 1
                mask_pos[batch_size + i, i] = 1
        else:
            # 监督：正样本对为所有同标签样本
            labels = labels.repeat(2)  # [2*batch]（weak和strong视图标签相同）
            mask_pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~mask_self)

        # 计算损失
        exp_sim = torch.exp(sim_matrix)
        pos_sim = (exp_sim * mask_pos).sum(dim=-1)
        total_sim = exp_sim.sum(dim=-1)
        loss = -torch.log(pos_sim / (total_sim + 1e-8)).mean()
        return loss

    def forward(self, z_weak, z_strong, labels=None):
        """
        z_weak: [batch, seq_len, dim]
        z_strong: [batch, seq_len, dim]
        labels: [batch]（仅监督场景需要）
        """
        # 时间维度平均池化得到上下文向量
        c_weak = z_weak.mean(dim=1)  # [batch, dim]
        c_strong = z_strong.mean(dim=1)  # [batch, dim]
        # 拼接两个视图
        features = torch.cat([c_weak, c_strong], dim=0)  # [2*batch, dim]
        # 计算对比损失
        return self.compute_contrastive_loss(features, labels)


# -------------------------- 5. TS-TCC无监督预训练模型（论文3.1-3.3节） --------------------------
class TS_TCC(nn.Module):
    def __init__(self, input_dim=1, encoder_hidden=64, tc_hidden=128, K=5, temperature=0.2):
        super().__init__()
        self.encoder = Encoder(input_dim, encoder_hidden)
        self.temporal_contrasting = TemporalContrasting(self.encoder.output_dim, tc_hidden, K)
        self.contextual_contrasting = ContextualContrasting(self.encoder.output_dim, temperature)
        self.augmentor = TimeSeriesAugmentor()

    def forward(self, x):
        """
        x: [batch_size, seq_len, input_dim]
        return: 总无监督损失
        """
        # 1. 生成增强视图
        x_weak, x_strong = self.augmentor(x)  # [batch, seq, dim]

        # 2. 编码
        z_weak = self.encoder(x_weak)  # [batch, seq//4, output_dim]
        z_strong = self.encoder(x_strong)  # [batch, seq//4, output_dim]

        # 3. 时序对比损失
        tc_loss = self.temporal_contrasting(z_weak, z_strong)

        # 4. 上下文对比损失（无监督）
        cc_loss = self.contextual_contrasting(z_weak, z_strong)

        # 5. 总损失（论文设置λ1=1, λ2=0.7）
        total_loss = tc_loss + 0.7 * cc_loss
        return total_loss


# -------------------------- 6. CA-TCC半监督训练（论文3.4节） --------------------------
class CA_TCC:
    def __init__(self, input_dim=1, encoder_hidden=64, tc_hidden=128, K=5, temperature=0.2):
        # 初始化TS-TCC模型
        self.ts_tcc = TS_TCC(input_dim, encoder_hidden, tc_hidden, K, temperature)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.ts_tcc.to(self.device)

    def pretrain_ts_tcc(self, unlabeled_data, epochs=40, batch_size=128, lr=3e-4):
        """阶段1：无监督预训练TS-TCC"""
        dataset = TimeSeriesDataset(unlabeled_data)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.ts_tcc.parameters(), lr=lr, weight_decay=3e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        self.ts_tcc.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for batch_x in dataloader:
                batch_x = batch_x.to(self.device)
                optimizer.zero_grad()
                loss = self.ts_tcc(batch_x)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * batch_x.shape[0]

            avg_loss = total_loss / len(dataset)
            scheduler.step()
            if (epoch + 1) % 5 == 0:
                print(f"TS-TCC Pretrain Epoch [{epoch + 1}/{epochs}] | Avg Loss: {avg_loss:.4f}")
        return self.ts_tcc.encoder

    def finetune_with_labeled(self, encoder, labeled_data, labeled_labels, epochs=40, batch_size=32, lr=3e-4):
        """阶段2：用少量标签微调编码器"""

        # 构建分类模型
        class Classifier(nn.Module):
            def __init__(self, encoder, input_dim, num_classes):
                super().__init__()
                self.encoder = encoder
                self.fc = nn.Linear(input_dim, num_classes)

            def forward(self, x):
                z = self.encoder(x)  # [batch, seq//4, dim]
                c = z.mean(dim=1)  # [batch, dim]
                return self.fc(c)

        num_classes = len(np.unique(labeled_labels))
        model = Classifier(encoder, encoder.output_dim, num_classes).to(self.device)

        dataset = TimeSeriesClsDataset(labeled_data, labeled_labels)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=3e-4)

        model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for batch_x, batch_y in dataloader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device).squeeze()
                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * batch_x.shape[0]

            avg_loss = total_loss / len(dataset)
            if (epoch + 1) % 5 == 0:
                print(f"Finetune Epoch [{epoch + 1}/{epochs}] | Avg Loss: {avg_loss:.4f}")
        return model.encoder

    def generate_pseudo_labels(self, encoder, unlabeled_data, batch_size=128):
        """阶段3：生成伪标签"""
        encoder.eval()
        dataset = TimeSeriesDataset(unlabeled_data)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        pseudo_labels = []
        with torch.no_grad():
            for batch_x in dataloader:
                batch_x = batch_x.to(self.device)
                z = encoder(batch_x)  # [batch, seq//4, dim]
                c = z.mean(dim=1)  # [batch, dim]
                # 简单KNN生成伪标签（论文用微调后的分类器，此处简化为KNN）
                pseudo_labels.extend(self.knn_pseudo_label(c.cpu().numpy()))
        return np.array(pseudo_labels)

    def knn_pseudo_label(self, features, k=5):
        """KNN生成伪标签"""
        from sklearn.neighbors import KNeighborsClassifier
        # 用自身作为训练集（简化版，论文用微调后的分类器）
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(features, np.arange(len(features)))
        return knn.predict(features)

    def semi_supervised_train(self, encoder, pseudo_data, pseudo_labels, epochs=40, batch_size=128, lr=3e-4):
        """阶段4：类感知半监督训练"""

        # 构建半监督模型
        class CA_TCC_Model(nn.Module):
            def __init__(self, encoder, tc_hidden=128, K=5, temperature=0.2):
                super().__init__()
                self.encoder = encoder
                self.temporal_contrasting = TemporalContrasting(encoder.output_dim, tc_hidden, K)
                self.contextual_contrasting = ContextualContrasting(encoder.output_dim, temperature)
                self.augmentor = TimeSeriesAugmentor()

            def forward(self, x, labels):
                # 生成增强视图
                x_weak, x_strong = self.augmentor(x)
                # 编码
                z_weak = self.encoder(x_weak)
                z_strong = self.encoder(x_strong)
                # 时序对比损失（λ3=0.01）
                tc_loss = 0.01 * self.temporal_contrasting(z_weak, z_strong)
                # 类感知上下文对比损失（λ4=0.7）
                scc_loss = 0.7 * self.contextual_contrasting(z_weak, z_strong, labels)
                return tc_loss + scc_loss

        model = CA_TCC_Model(encoder).to(self.device)
        dataset = TimeSeriesClsDataset(pseudo_data, pseudo_labels)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=3e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for batch_x, batch_y in dataloader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device).squeeze()
                optimizer.zero_grad()
                loss = model(batch_x, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * batch_x.shape[0]

            avg_loss = total_loss / len(dataset)
            scheduler.step()
            if (epoch + 1) % 5 == 0:
                print(f"CA-TCC Train Epoch [{epoch + 1}/{epochs}] | Avg Loss: {avg_loss:.4f}")
        return model.encoder


# -------------------------- 6. 数据集类 --------------------------
class TimeSeriesDataset(Dataset):
    def __init__(self, data, normalize=True):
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
        return self.data[idx]


class TimeSeriesClsDataset(Dataset):
    def __init__(self, data, labels, normalize=True):
        self.labels = torch.LongTensor(labels)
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


# -------------------------- 7. 数据加载与分类评估 --------------------------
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


def evaluate_classifier(encoder, test_data, test_labels, batch_size=128):
    """评估分类性能"""

    # 构建分类器
    class Classifier(nn.Module):
        def __init__(self, encoder, input_dim, num_classes):
            super().__init__()
            self.encoder = encoder
            self.fc = nn.Linear(input_dim, num_classes)

        def forward(self, x):
            z = self.encoder(x)
            c = z.mean(dim=1)
            return self.fc(c)

    num_classes = len(np.unique(test_labels))
    model = Classifier(encoder, encoder.output_dim, num_classes).to(DEVICE)

    # 加载测试集
    test_dataset = TimeSeriesClsDataset(test_data, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(DEVICE)
            logits = model(batch_x)
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            trues.extend(batch_y.numpy().squeeze())

    acc = accuracy_score(trues, preds)
    f1 = f1_score(trues, preds, average='macro')
    print(f"Test Accuracy: {acc * 100:.2f}% | Test Macro-F1: {f1 * 100:.2f}%")
    return acc, f1


# -------------------------- 8. 运行示例（UCR数据集） --------------------------
if __name__ == "__main__":
    # 超参数（遵循论文实验设置）
    INPUT_DIM = 1  # 单变量=1，多变量设为特征数
    ENCODER_HIDDEN = 64  # 编码器隐藏层维度
    TC_HIDDEN = 128  # 时序对比隐藏层维度
    K = 5  # 预测未来K个时间步
    TEMPERATURE = 0.2  # 温度参数
    PRETRAIN_EPOCHS = 40
    FINETUNE_EPOCHS = 40
    BATCH_SIZE = 128
    LR = 3e-4
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    LABELED_RATIO = 0.01  # 少量标签比例（1%）

    # 1. 加载数据集（UCR Epilepsy）
    print("Loading dataset...")
    train_data, train_labels = load_ucr_data("Epilepsy_TRAIN.txt")
    test_data, test_labels = load_ucr_data("Epilepsy_TEST.txt")

    # 2. 划分少量标签数据和无标签数据
    num_labeled = int(len(train_data) * LABELED_RATIO)
    labeled_idx = random.sample(range(len(train_data)), num_labeled)
    labeled_data = train_data[labeled_idx]
    labeled_labels = train_labels[labeled_idx]
    unlabeled_data = train_data[np.setdiff1d(range(len(train_data)), labeled_idx)]

    # 3. CA-TCC四阶段训练
    print("\n=== Phase 1: TS-TCC Unsupervised Pretrain ===")
    ca_tcc = CA_TCC(INPUT_DIM, ENCODER_HIDDEN, TC_HIDDEN, K, TEMPERATURE)
    encoder = ca_tcc.pretrain_ts_tcc(unlabeled_data, PRETRAIN_EPOCHS, BATCH_SIZE, LR)

    print("\n=== Phase 2: Finetune with Labeled Data ===")
    encoder = ca_tcc.finetune_with_labeled(encoder, labeled_data, labeled_labels, FINETUNE_EPOCHS, BATCH_SIZE // 4, LR)

    print("\n=== Phase 3: Generate Pseudo Labels ===")
    pseudo_labels = ca_tcc.generate_pseudo_labels(encoder, unlabeled_data, BATCH_SIZE)

    print("\n=== Phase 4: CA-TCC Semi-supervised Train ===")
    encoder = ca_tcc.semi_supervised_train(encoder, unlabeled_data, pseudo_labels, FINETUNE_EPOCHS, BATCH_SIZE, LR)

    # 4. 评估分类性能
    print("\n=== Evaluation ===")
    acc, f1 = evaluate_classifier(encoder, test_data, test_labels, BATCH_SIZE)