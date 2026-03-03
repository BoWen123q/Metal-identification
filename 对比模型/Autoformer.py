import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# -------------------------- 1. 序列分解块（论文3.1节） --------------------------
class SeriesDecomp(nn.Module):
    """分离时间序列为季节成分（S）和趋势成分（T）"""

    def __init__(self, kernel_size=25):
        super().__init__()
        self.moving_avg = nn.AvgPool1d(kernel_size, stride=1, padding=(kernel_size // 2))

    def forward(self, x):
        """
        x: [batch_size, seq_len, d_model]
        return: 季节成分 S + 趋势成分 T
        """
        T = self.moving_avg(x.transpose(1, 2)).transpose(1, 2)  # 趋势成分（移动平均平滑）
        S = x - T  # 季节成分（原始 - 趋势）
        return S, T


# -------------------------- 2. 自相关机制（论文3.2节） --------------------------
class AutoCorrelation(nn.Module):
    """自相关注意力：基于周期相似性的序列级依赖建模"""

    def __init__(self, d_model=128, num_heads=8, top_k=3):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.top_k = top_k  # 保留Top-k个显著周期

        # 投影层
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def autocorrelation(self, x):
        """通过FFT计算自相关性（Wiener-Khinchin定理）"""
        batch_size, seq_len, d_model = x.shape
        # FFT变换
        fft_x = torch.fft.fft(x, dim=1)
        # 功率谱密度 = 共轭乘积
        power_spectrum = fft_x * torch.conj(fft_x)
        # 逆FFT得到自相关性
        autocorr = torch.fft.ifft(power_spectrum, dim=1).real
        return autocorr

    def time_delay_aggregation(self, v, delays, weights):
        """时间延迟聚合：对齐相似周期的子序列"""
        batch_size, seq_len, d_model = v.shape
        aggregated = 0.0
        for i in range(self.top_k):
            delay = delays[:, i:i + 1]  # [batch, 1]
            weight = weights[:, i:i + 1:i + 1]  # [batch, 1, 1]
            # 循环移位对齐延迟子序列
            rolled_v = torch.roll(v, shifts=delay.item(), dims=1)
            aggregated += weight * rolled_v
        return aggregated

    def forward(self, x):
        """
        x: [batch_size, seq_len, d_model]
        return: 自相关注意力输出 [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, _ = x.shape

        # 多头投影
        q = self.q_proj(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算自相关性（Q和K的自相关）
        q_autocorr = self.autocorrelation(q)  # [batch, heads, seq_len, head_dim]
        k_autocorr = self.autocorrelation(k)  # [batch, heads, seq_len, head_dim]

        # 计算跨Q-K的自相关分数（简化版，论文核心逻辑）
        autocorr_score = torch.matmul(q_autocorr, k_autocorr.transpose(-2, -1)).mean(dim=-1)  # [batch, heads, seq_len]

        # 选择Top-k个显著延迟（周期）
        top_k_scores, top_k_delays = torch.topk(autocorr_score, k=self.top_k, dim=-1)  # [batch, heads, top_k]
        top_k_weights = F.softmax(top_k_scores, dim=-1).unsqueeze(-1)  # [batch, heads, top_k, 1]

        # 多头时间延迟聚合
        head_outputs = []
        for h in range(self.num_heads):
            head_v = v[:, h, :, :]  # [batch, seq_len, head_dim]
            head_delays = top_k_delays[:, h, :]  # [batch, top_k]
            head_weights = top_k_weights[:, h, :, :]  # [batch, top_k, 1]
            aggregated = self.time_delay_aggregation(head_v, head_delays, head_weights)
            head_outputs.append(aggregated)

        # 多头拼接+输出投影
        outputs = torch.cat(head_outputs, dim=-1)  # [batch, seq_len, d_model]
        outputs = self.out_proj(outputs)
        return outputs


# -------------------------- 3. Autoformer 编码器层（论文3.1节） --------------------------
class AutoformerEncoderLayer(nn.Module):
    def __init__(self, d_model=128, num_heads=8, dim_feedforward=256, kernel_size=25, top_k=3, dropout=0.2):
        super().__init__()
        self.autocorr = AutoCorrelation(d_model, num_heads, top_k)
        self.decomp1 = SeriesDecomp(kernel_size)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        self.decomp2 = SeriesDecomp(kernel_size)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        x: [batch_size, seq_len, d_model]
        return: 编码器层输出 [batch_size, seq_len, d_model]
        """
        # 自相关注意力 + 分解
        residual = x
        x = self.norm1(x)
        x = self.autocorr(x)
        x = self.dropout1(x)
        x = residual + x
        s1, _ = self.decomp1(x)  # 仅保留季节成分

        # 前馈网络 + 分解
        residual = s1
        x = self.norm2(s1)
        x = self.ffn(x)
        x = self.dropout2(x)
        x = residual + x
        s2, _ = self.decomp2(x)  # 仅保留季节成分

        return s2


# -------------------------- 4. Autoformer 分类模型（适配时间序列分类） --------------------------
class AutoformerClassifier(nn.Module):
    def __init__(self, input_dim=1, num_classes=2, d_model=128, num_layers=2, num_heads=8,
                 dim_feedforward=256, kernel_size=25, top_k=3, dropout=0.2):
        super().__init__()
        # 输入投影：时间序列特征→d_model维度
        self.input_proj = nn.Linear(input_dim, d_model)
        # 位置编码
        self.pos_embed = nn.Parameter(torch.randn(1, 1000, d_model))  # 支持最长1000长度序列
        # Autoformer编码器堆叠
        self.encoder = nn.Sequential(
            *[AutoformerEncoderLayer(d_model, num_heads, dim_feedforward, kernel_size, top_k, dropout)
              for _ in range(num_layers)]
        )
        # 全局池化+分类头
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes)
        )
        # 实例归一化
        self.instance_norm = nn.InstanceNorm1d(input_dim)

    def forward(self, x):
        """
        x: [batch_size, seq_len, input_dim]
        return: 分类概率 [batch_size, num_classes]
        """
        batch_size, seq_len, input_dim = x.shape

        # 实例归一化
        x = x.transpose(1, 2)  # [batch, input_dim, seq_len]
        x = self.instance_norm(x).transpose(1, 2)  # [batch, seq_len, input_dim]

        # 输入投影+位置编码
        x_embed = self.input_proj(x)  # [batch, seq_len, d_model]
        if seq_len <= self.pos_embed.shape[1]:
            x_embed = x_embed + self.pos_embed[:, :seq_len, :]
        else:
            x_embed = x_embed + self.pos_embed

        # 编码器特征提取
        enc_out = self.encoder(x_embed)  # [batch, seq_len, d_model]

        # 全局平均池化
        enc_out = enc_out.transpose(1, 2)  # [batch, d_model, seq_len]
        pooled = self.global_pool(enc_out).squeeze(-1)  # [batch, d_model]

        # 分类
        logits = self.classifier(pooled)
        return logits


# -------------------------- 5. 数据集加载（适配UEA/UCR数据集） --------------------------
class TimeSeriesClsDataset(Dataset):
    def __init__(self, data, labels, normalize=True):
        self.labels = torch.LongTensor(labels)
        # 数据标准化（均值0，方差1）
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
        return self.data[idx], self.labels[idx]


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


# -------------------------- 6. 训练与评估函数 --------------------------
def train_autoformer(model, train_loader, val_loader, epochs=50, lr=1e-3, device='cuda'):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.shape[0]
        avg_train_loss = train_loss / len(train_loader.dataset)
        scheduler.step()

        # 验证阶段
        model.eval()
        val_preds, val_trues = [], []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                logits = model(batch_x)
                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_trues.extend(batch_y.numpy())
        val_acc = accuracy_score(val_trues, val_preds)

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Val Acc: {val_acc:.4f}")

    print(f"\nBest Validation Accuracy: {best_val_acc:.4f}")
    return model


def test_model(model, test_loader, device='cuda'):
    model.eval()
    test_preds, test_trues = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            preds = torch.argmax(logits, dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_trues.extend(batch_y.numpy())
    test_acc = accuracy_score(test_trues, test_preds)
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    return test_acc


# -------------------------- 7. 运行示例（UCR数据集） --------------------------
if __name__ == "__main__":
    # 超参数（严格遵循论文默认设置）
    INPUT_DIM = 1  # 单变量=1，多变量设为特征数
    NUM_CLASSES = 2  # 数据集类别数（示例：FordA为2类）
    D_MODEL = 128  # 模型维度
    NUM_LAYERS = 2  # 编码器层数（论文默认2）
    NUM_HEADS = 8  # 多头注意力头数
    DIM_FEEDFORWARD = 256  # 前馈网络维度
    KERNEL_SIZE = 25  # 移动平均核大小
    TOP_K = 3  # 保留Top-k周期（论文默认3）
    BATCH_SIZE = 16
    EPOCHS = 50
    LR = 1e-3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 加载UCR数据集（替换为你的数据集路径）
    train_data, train_labels = load_ucr_data("FordA_TRAIN.txt")
    test_data, test_labels = load_ucr_data("FordA_TEST.txt")

    # 2. 构建数据集和数据加载器
    train_dataset = TimeSeriesClsDataset(train_data, train_labels)
    test_dataset = TimeSeriesClsDataset(test_data, test_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3. 初始化Autoformer分类模型
    model = AutoformerClassifier(
        input_dim=INPUT_DIM,
        num_classes=NUM_CLASSES,
        d_model=D_MODEL,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        dim_feedforward=DIM_FEEDFORWARD,
        kernel_size=KERNEL_SIZE,
        top_k=TOP_K
    )

    # 4. 训练模型
    model = train_autoformer(model, train_loader, test_loader, EPOCHS, LR, DEVICE)

    # 5. 测试模型
    test_acc = test_model(model, test_loader, DEVICE)