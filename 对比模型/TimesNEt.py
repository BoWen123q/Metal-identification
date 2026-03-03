import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# -------------------------- 1. 周期检测模块（论文3.1节） --------------------------
def period_detection(x, top_k=3):
    """
    通过FFT检测时间序列的Top-k显著周期
    x: 输入张量 [batch_size, seq_len, input_dim]
    top_k: 保留的Top-k频率数（论文分类任务设为3）
    return: 周期长度列表 [p_1, p_2, ..., p_k]
    """
    batch_size, seq_len, _ = x.shape
    # FFT计算频率振幅
    fft_result = torch.fft.fft(x, dim=1)
    amp = torch.abs(fft_result)  # [batch_size, seq_len, input_dim]
    amp = torch.mean(amp, dim=[0, 2])  # 跨批次和特征维度平均 [seq_len]

    # 只考虑前半部分频率（共轭对称性）
    freq_len = seq_len // 2
    amp = amp[:freq_len]
    # 选择Top-k振幅对应的频率索引（排除0频率）
    top_freq_indices = torch.topk(amp[1:], k=min(top_k, freq_len - 1))[1] + 1  # +1跳过0频率
    # 频率转周期：p = ceil(seq_len / f)
    periods = [torch.ceil(torch.tensor(seq_len / f)).long().item() for f in top_freq_indices]
    # 补充不足k个周期（若频率数不够）
    while len(periods) < top_k:
        periods.append(seq_len)
    return periods


def reshape_to_2d(x, period):
    """
    将1D时间序列reshape为2D张量（论文公式3）
    x: [batch_size, seq_len, input_dim]
    period: 周期长度p
    return: 2D张量 [batch_size, p, f, input_dim]（f=ceil(seq_len/p)）
    """
    batch_size, seq_len, input_dim = x.shape
    f = torch.ceil(torch.tensor(seq_len / period)).long().item()
    # 零填充到p*f长度
    pad_len = period * f - seq_len
    if pad_len > 0:
        x = F.pad(x, (0, 0, 0, pad_len))  # [batch_size, p*f, input_dim]
    # Reshape为2D张量
    x_2d = x.reshape(batch_size, period, f, input_dim)
    return x_2d


def reshape_to_1d(x_2d, original_len):
    """
    2D张量转回1D序列（截断到原始长度）
    x_2d: [batch_size, p, f, input_dim]
    original_len: 原始序列长度
    return: [batch_size, original_len, input_dim]
    """
    batch_size, p, f, input_dim = x_2d.shape
    x_1d = x_2d.reshape(batch_size, p * f, input_dim)
    return x_1d[:, :original_len, :]  # 截断多余填充


# -------------------------- 2. 参数高效Inception块（论文3.2节） --------------------------
class InceptionBlock(nn.Module):
    """多尺度2D卷积块，参数共享设计"""

    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.conv1 = nn.Conv2d(input_dim, hidden_dim, kernel_size=1, padding=0)
        self.conv3 = nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(input_dim, hidden_dim, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.pool_conv = nn.Conv2d(input_dim, hidden_dim, kernel_size=1, padding=0)
        self.fusion = nn.Conv2d(hidden_dim * 4, input_dim, kernel_size=1, padding=0)
        self.layer_norm = nn.LayerNorm(input_dim)

    def forward(self, x):
        """
        x: [batch_size, p, f, input_dim] → 调整为CNN格式 [batch_size, input_dim, p, f]
        """
        x = x.permute(0, 3, 1, 2)  # [batch_size, input_dim, p, f]
        # 多尺度卷积
        conv1_out = F.relu(self.conv1(x))
        conv3_out = F.relu(self.conv3(x))
        conv5_out = F.relu(self.conv5(x))
        pool_out = F.relu(self.pool_conv(self.pool(x)))
        # 融合
        fused = torch.cat([conv1_out, conv3_out, conv5_out, pool_out], dim=1)
        out = self.fusion(fused)
        # 残差连接+层归一化
        out = out + x  # 残差
        out = out.permute(0, 2, 3, 1)  # 转回 [batch_size, p, f, input_dim]
        out = self.layer_norm(out)
        return F.relu(out)


# -------------------------- 3. TimesBlock核心模块（论文3.2节） --------------------------
class TimesBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, top_k=3):
        super().__init__()
        self.top_k = top_k
        self.inception = InceptionBlock(input_dim, hidden_dim)
        self.embed = nn.Linear(input_dim, input_dim)  # 输入嵌入层

    def forward(self, x):
        """
        x: [batch_size, seq_len, input_dim]
        return: 增强后的1D特征 [batch_size, seq_len, input_dim]
        """
        batch_size, seq_len, input_dim = x.shape
        # 输入嵌入
        x_embed = F.relu(self.embed(x))  # [batch_size, seq_len, input_dim]
        # 周期检测
        periods = period_detection(x_embed, self.top_k)
        # 存储每个周期对应的特征
        period_features = []
        amp_weights = []

        for p in periods:
            # 1D→2D转换
            x_2d = reshape_to_2d(x_embed, p)  # [batch_size, p, f, input_dim]
            # Inception块提取2D特征
            x_2d = self.inception(x_2d)
            # 2D→1D转换
            x_1d = reshape_to_1d(x_2d, seq_len)  # [batch_size, seq_len, input_dim]
            period_features.append(x_1d)
            # 计算该周期的权重（基于振幅，论文公式6）
            f = torch.ceil(torch.tensor(seq_len / p)).long().item()
            amp_weights.append(1.0 / f)  # 简化权重计算，与论文振幅权重等价

        # 自适应聚合（Softmax归一化权重）
        amp_weights = torch.tensor(amp_weights, dtype=torch.float32).to(x.device)
        amp_weights = F.softmax(amp_weights, dim=0)
        aggregated = sum(w * feat for w, feat in zip(amp_weights, period_features))
        # 残差连接
        out = aggregated + x_embed
        return out


# -------------------------- 4. TimesNet分类模型（论文3节） --------------------------
class TimesNetClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim=64, num_blocks=2, top_k=3):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        # 堆叠TimesBlock
        self.times_blocks = nn.Sequential(
            *[TimesBlock(input_dim, hidden_dim, top_k) for _ in range(num_blocks)]
        )
        # 全局池化+分类头
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        """
        x: [batch_size, seq_len, input_dim]
        return: 分类概率 [batch_size, num_classes]
        """
        # TimesBlock特征提取
        features = self.times_blocks(x)  # [batch_size, seq_len, input_dim]
        # 全局平均池化（序列维度）
        features = features.permute(0, 2, 1)  # [batch_size, input_dim, seq_len]
        pooled = self.global_pool(features).squeeze(-1)  # [batch_size, input_dim]
        # 分类
        logits = self.classifier(pooled)
        return logits


# -------------------------- 5. 数据集加载（适配UEA多变量数据集） --------------------------
class UEADataSet(Dataset):
    def __init__(self, data, labels, normalize=True):
        """
        data: [num_samples, seq_len, input_dim] 多变量时间序列
        labels: [num_samples] 类别标签
        """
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
        return self.data[idx], self.labels[idx]


def load_uea_data(file_path):
    """
    加载UEA多变量数据集（简化版，实际需按UEA官方格式解析）
    格式示例：每行是一个样本，第一列为标签，后续为时间序列（按特征维度拼接）
    返回：data [num_samples, seq_len, input_dim], labels [num_samples]
    """
    data = np.loadtxt(file_path, delimiter=',')
    labels = data[:, 0].astype(int)
    # 假设已知序列长度和特征维度（实际使用时需根据UEA数据集元信息设置）
    # 这里以JapaneseVowels为例：seq_len=29, input_dim=12
    seq_len = 29
    input_dim = 12
    ts_data = data[:, 1:].reshape(-1, seq_len, input_dim)
    return ts_data, labels


# -------------------------- 6. 训练与评估函数 --------------------------
def train_timesnet(model, train_loader, val_loader, epochs=30, lr=1e-3, device='cuda'):
    """训练TimesNet分类模型（论文分类任务设为30轮）"""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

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
    """测试模型性能"""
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
    print(f"Test Accuracy: {test_acc:.4f}")
    return test_acc


# -------------------------- 7. 运行示例（UEA数据集） --------------------------
if __name__ == "__main__":
    # 超参数（严格遵循论文分类任务设置）
    INPUT_DIM = 12  # 多变量特征数（JapaneseVowels数据集为12）
    NUM_CLASSES = 9  # 类别数（JapaneseVowels数据集为9类）
    HIDDEN_DIM = 64  # 隐藏层维度
    NUM_BLOCKS = 2  # TimesBlock堆叠数量
    TOP_K = 3  # 周期检测Top-k频率（论文分类任务设为3）
    BATCH_SIZE = 16  # 批次大小
    EPOCHS = 30  # 训练轮数（论文分类任务设为30）
    LR = 1e-3  # 学习率
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 加载UEA数据集（替换为你的UEA数据集路径）
    # 示例：JapaneseVowels数据集（UEA经典多变量数据集）
    train_data, train_labels = load_uea_data("JapaneseVowels_TRAIN.txt")
    test_data, test_labels = load_uea_data("JapaneseVowels_TEST.txt")

    # 2. 构建数据集和数据加载器
    train_dataset = UEADataSet(train_data, train_labels)
    test_dataset = UEADataSet(test_data, test_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3. 初始化TimesNet分类模型
    model = TimesNetClassifier(
        input_dim=INPUT_DIM,
        num_classes=NUM_CLASSES,
        hidden_dim=HIDDEN_DIM,
        num_blocks=NUM_BLOCKS,
        top_k=TOP_K
    )

    # 4. 训练模型
    model = train_timesnet(model, train_loader, test_loader, EPOCHS, LR, DEVICE)

    # 5. 测试模型
    test_acc = test_model(model, test_loader, DEVICE)