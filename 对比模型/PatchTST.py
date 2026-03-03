import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# -------------------------- 1. 时间序列分块模块（论文3.1节） --------------------------
def time_series_patching(x, patch_len=16, stride=8):
    """
    将时间序列分割为重叠/非重叠补丁
    x: 输入张量 [batch_size, seq_len, input_dim]
    patch_len: 补丁长度（论文默认16）
    stride: 步长（论文默认8，重叠率50%）
    return: 补丁张量 [batch_size, num_patches, patch_len, input_dim]
    """
    batch_size, seq_len, input_dim = x.shape
    # 计算补丁数量，不足时零填充
    num_patches = (seq_len - patch_len) // stride + 1
    pad_len = (num_patches - 1) * stride + patch_len - seq_len
    if pad_len > 0:
        x = F.pad(x, (0, 0, 0, pad_len))  # [batch_size, padded_seq_len, input_dim]

    # 提取补丁（使用unfold实现高效分块）
    patches = x.unfold(dim=1, size=patch_len, step=stride)  # [batch_size, num_patches, input_dim, patch_len]
    patches = patches.transpose(2, 3)  # [batch_size, num_patches, patch_len, input_dim]
    return patches


# -------------------------- 2. Transformer编码器模块（论文3.1节） --------------------------
class TransformerEncoderLayer(nn.Module):
    """Transformer编码器层（含多头注意力+前馈网络）"""

    def __init__(self, d_model=128, nhead=16, dim_feedforward=256, dropout=0.2):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.BatchNorm1d(d_model)  # 论文推荐BatchNorm优于LayerNorm
        self.norm2 = nn.BatchNorm1d(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.gelu  # GELU激活函数

    def forward(self, src):
        """
        src: [batch_size, num_patches, d_model]
        return: [batch_size, num_patches, d_model]
        """
        # 多头注意力
        src2 = self.self_attn(src, src, src)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src.transpose(1, 2)).transpose(1, 2)

        # 前馈网络
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src.transpose(1, 2)).transpose(1, 2)
        return src


class TransformerEncoder(nn.Module):
    def __init__(self, num_layers=3, d_model=128, nhead=16, dim_feedforward=256, dropout=0.2):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        """x: [batch_size, num_patches, d_model]"""
        for layer in self.layers:
            x = layer(x)
        return x


# -------------------------- 3. PatchTST分类模型（论文3.1节） --------------------------
class PatchTSTClassifier(nn.Module):
    def __init__(self, input_dim=1, num_classes=2, patch_len=16, stride=8, d_model=128,
                 num_layers=3, nhead=16, dim_feedforward=256, dropout=0.2):
        super().__init__()
        self.input_dim = input_dim
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model

        # 1. 补丁嵌入：将每个补丁映射到d_model维度（通道独立）
        self.patch_embed = nn.Linear(patch_len * input_dim, d_model)

        # 2. 位置编码：学习补丁的时间顺序信息
        self.pos_embed = nn.Parameter(torch.randn(1, 1000, d_model))  # 支持最多1000个补丁

        # 3. Transformer编码器骨干
        self.encoder = TransformerEncoder(num_layers, d_model, nhead, dim_feedforward, dropout)

        # 4. 分类头：全局池化+全连接
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes)
        )

        # 5. 实例归一化（缓解分布偏移，论文3.1节）
        self.instance_norm = nn.InstanceNorm1d(1)

    def forward(self, x):
        """
        x: [batch_size, seq_len, input_dim]（多变量时input_dim>1）
        return: 分类概率 [batch_size, num_classes]
        """
        batch_size, seq_len, _ = x.shape

        # 实例归一化（按每个时间序列实例归一化）
        x = x.transpose(1, 2)  # [batch_size, input_dim, seq_len]
        x = self.instance_norm(x).transpose(1, 2)  # [batch_size, seq_len, input_dim]

        # 时间序列分块
        patches = time_series_patching(x, self.patch_len,
                                       self.stride)  # [batch_size, num_patches, patch_len, input_dim]
        num_patches = patches.shape[1]

        # 补丁嵌入（通道独立：每个补丁展平后映射）
        patches_flat = patches.reshape(batch_size, num_patches, -1)  # [batch_size, num_patches, patch_len*input_dim]
        x_embed = self.patch_embed(patches_flat)  # [batch_size, num_patches, d_model]

        # 添加位置编码
        if num_patches <= self.pos_embed.shape[1]:
            x_embed = x_embed + self.pos_embed[:, :num_patches, :]
        else:
            x_embed = x_embed + self.pos_embed

        # Transformer编码
        encoder_out = self.encoder(x_embed)  # [batch_size, num_patches, d_model]

        # 全局平均池化（对补丁维度）
        encoder_out = encoder_out.transpose(1, 2)  # [batch_size, d_model, num_patches]
        pooled = self.global_pool(encoder_out).squeeze(-1)  # [batch_size, d_model]

        # 分类
        logits = self.classifier(pooled)
        return logits


# -------------------------- 4. 数据集加载（适配UEA/UCR数据集） --------------------------
class TimeSeriesClsDataset(Dataset):
    def __init__(self, data, labels, normalize=True):
        """
        data: [num_samples, seq_len, input_dim]
        labels: [num_samples]
        """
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


def load_uea_data(file_path):
    """
    加载UEA多变量数据集（简化版），格式：标签,特征1时间点1,特征1时间点2,...,特征M时间点T
    return: data [num_samples, seq_len, input_dim], labels [num_samples]
    """
    data = np.loadtxt(file_path, delimiter=',')
    labels = data[:, 0].astype(int)
    # 统一标签为0开始的连续整数
    unique_labels = np.unique(labels)
    label_map = {l: i for i, l in enumerate(unique_labels)}
    labels = np.array([label_map[l] for l in labels])

    # 解析特征数和序列长度（示例：JapaneseVowels数据集，input_dim=12, seq_len=29）
    input_dim = 12
    seq_len = 29
    data = data[:, 1:].reshape(-1, seq_len, input_dim)
    return data, labels


# -------------------------- 5. 训练与评估函数 --------------------------
def train_patchtst(model, train_loader, val_loader, epochs=50, lr=1e-3, device='cuda'):
    """训练PatchTST分类模型"""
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
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    return test_acc


# -------------------------- 6. 运行示例（UEA数据集） --------------------------
if __name__ == "__main__":
    # 超参数（严格遵循论文默认设置）
    INPUT_DIM = 12  # 多变量特征数（JapaneseVowels数据集）
    NUM_CLASSES = 9  # 类别数（JapaneseVowels数据集）
    PATCH_LEN = 16  # 补丁长度
    STRIDE = 8  # 步长（重叠率50%）
    D_MODEL = 128  # 模型维度
    NUM_LAYERS = 3  # Transformer编码器层数
    NHEAD = 16  # 多头注意力头数
    DIM_FEEDFORWARD = 256  # 前馈网络维度
    BATCH_SIZE = 16
    EPOCHS = 50
    LR = 1e-3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 加载UEA数据集（替换为你的数据集路径）
    train_data, train_labels = load_uea_data("JapaneseVowels_TRAIN.txt")
    test_data, test_labels = load_uea_data("JapaneseVowels_TEST.txt")

    # 2. 构建数据集和数据加载器
    train_dataset = TimeSeriesClsDataset(train_data, train_labels)
    test_dataset = TimeSeriesClsDataset(test_data, test_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3. 初始化PatchTST分类模型
    model = PatchTSTClassifier(
        input_dim=INPUT_DIM,
        num_classes=NUM_CLASSES,
        patch_len=PATCH_LEN,
        stride=STRIDE,
        d_model=D_MODEL,
        num_layers=NUM_LAYERS,
        nhead=NHEAD,
        dim_feedforward=DIM_FEEDFORWARD
    )

    # 4. 训练模型
    model = train_patchtst(model, train_loader, test_loader, EPOCHS, LR, DEVICE)

    # 5. 测试模型
    test_acc = test_model(model, test_loader, DEVICE)