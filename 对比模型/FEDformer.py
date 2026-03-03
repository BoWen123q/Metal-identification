import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# -------------------------- 1. 频率增强模块（论文4.2节） --------------------------
class FourierEnhancedBlock(nn.Module):
    """Fourier 频率增强块（FEB-f）：替换自注意力，线性复杂度"""

    def __init__(self, d_model=128, num_modes=64, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        self.num_modes = num_modes  # 随机选择的频率分量数（论文默认64）
        self.proj = nn.Linear(d_model, d_model)
        # 频率域核参数
        self.kernel = nn.Parameter(torch.randn(num_modes, d_model, d_model, dtype=torch.cfloat))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        x: [batch_size, seq_len, d_model]
        return: 频率增强特征 [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, _ = x
        # 线性投影
        x_proj = self.proj(x)  # [batch, seq, d_model]

        # 1. 时间域→频率域（FFT）
        x_fft = torch.fft.fft(x_proj, dim=1)  # [batch, seq, d_model]（复数）

        # 2. 随机选择频率分量（论文3.3节：随机选择优于仅保留低频）
        if seq_len >= self.num_modes:
            # 随机采样num_modes个频率索引
            mode_indices = torch.randint(0, seq_len, (self.num_modes,), device=x.device)
            x_fft_sampled = x_fft[:, mode_indices, :]  # [batch, num_modes, d_model]
        else:
            # 序列长度不足时直接使用所有频率
            x_fft_sampled = x_fft
            self.num_modes = seq_len

        # 3. 频率域特征变换（核乘法）
        x_fft_transformed = torch.einsum('bmd, mdd->bmd', x_fft_sampled, self.kernel[:self.num_modes])
        x_fft_transformed = self.dropout(x_fft_transformed)

        # 4. 频率域→时间域（IFFT）
        # 零填充恢复原序列长度
        pad_len = seq_len - self.num_modes
        if pad_len > 0:
            x_fft_padded = F.pad(x_fft_transformed, (0, 0, 0, pad_len))  # [batch, seq, d_model]
        else:
            x_fft_padded = x_fft_transformed
        x_ifft = torch.fft.ifft(x_fft_padded, dim=1).real  # 取实部

        # 残差连接+归一化
        out = self.norm(x + self.dropout(x_ifft))
        return out


# -------------------------- 2. 混合专家分解模块（MOEDecomp，论文4.4节） --------------------------
class MOEDecomp(nn.Module):
    """混合专家分解：多尺度平均池化提取趋势特征"""

    def __init__(self, d_model=128, window_sizes=[7, 12, 14, 24, 48]):
        super().__init__()
        self.window_sizes = window_sizes
        self.num_experts = len(window_sizes)
        # 多个平均池化专家
        self.pool_experts = nn.ModuleList([
            nn.AdaptiveAvgPool1d(window_size) for window_size in window_sizes
        ])
        # 数据依赖权重预测
        self.weight_proj = nn.Sequential(
            nn.Linear(d_model, self.num_experts),
            nn.Softmax(dim=-1)
        )
        # 趋势特征投影
        self.trend_proj = nn.Linear(d_model * self.num_experts, d_model)

    def forward(self, x):
        """
        x: [batch_size, seq_len, d_model]
        return: 分解后的季节特征 + 趋势特征
        """
        batch_size, seq_len, d_model = x.shape
        x_transposed = x.transpose(1, 2)  # [batch, d_model, seq_len]

        # 多个专家提取趋势特征
        expert_outputs = []
        for pool in self.pool_experts:
            pooled = pool(x_transposed)  # [batch, d_model, window_size]
            # 展平为趋势特征
            trend = pooled.reshape(batch_size, -1)  # [batch, d_model*window_size]
            expert_outputs.append(trend)

        # 预测专家权重（数据依赖）
        x_avg = x.mean(dim=1)  # [batch, d_model]
        weights = self.weight_proj(x_avg)  # [batch, num_experts]

        # 加权融合趋势特征
        fused_trend = 0.0
        for i in range(self.num_experts):
            fused_trend += weights[:, i:i + 1] * expert_outputs[i]  # [batch, d_model*window_size]
        fused_trend = self.trend_proj(fused_trend)  # [batch, d_model]

        # 季节特征 = 原始特征 - 趋势特征（广播到序列长度）
        trend_broadcast = fused_trend.unsqueeze(1).expand(-1, seq_len, -1)  # [batch, seq, d_model]
        seasonal = x - trend_broadcast

        return seasonal, fused_trend


# -------------------------- 3. FEDformer 编码器（论文4.1节） --------------------------
class FEDformerEncoder(nn.Module):
    def __init__(self, d_model=128, num_layers=3, num_modes=64, dropout=0.2):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.Sequential(
                FourierEnhancedBlock(d_model, num_modes, dropout),
                MOEDecomp(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout)
            ))
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        x: [batch_size, seq_len, d_model]
        return: 编码后的特征 [batch_size, seq_len, d_model]
        """
        for layer in self.layers:
            x = layer(x)[0]  # 仅保留季节特征继续编码
        return self.final_norm(x)


# -------------------------- 4. FEDformer 分类模型（适配时间序列分类） --------------------------
class FEDformerClassifier(nn.Module):
    def __init__(self, input_dim=1, num_classes=2, d_model=128, num_layers=3, num_modes=64, dropout=0.2):
        super().__init__()
        # 输入投影：将时间序列特征映射到d_model维度
        self.input_proj = nn.Linear(input_dim, d_model)
        # FEDformer编码器
        self.encoder = FEDformerEncoder(d_model, num_layers, num_modes, dropout)
        # 全局池化+分类头
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, num_classes)
        )
        # 实例归一化（缓解分布偏移）
        self.instance_norm = nn.InstanceNorm1d(input_dim)

    def forward(self, x):
        """
        x: [batch_size, seq_len, input_dim]
        return: 分类概率 [batch_size, num_classes]
        """
        batch_size, seq_len, input_dim = x.shape

        # 实例归一化
        x = x.transpose(1, 2)  # [batch, input_dim, seq_len]
        x = self.instance_norm(x).transpose(1, 2)  # [batch, seq, input_dim]

        # 输入投影
        x_embed = self.input_proj(x)  # [batch, seq, d_model]

        # 编码器特征提取
        enc_out = self.encoder(x_embed)  # [batch, seq, d_model]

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
def train_fedformer(model, train_loader, val_loader, epochs=50, lr=1e-3, device='cuda'):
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
    # 超参数（参考论文设置适配）
    INPUT_DIM = 1  # 单变量=1，多变量设为特征数
    NUM_CLASSES = 2  # 数据集类别数（示例：FordA为2类）
    D_MODEL = 128  # 模型维度
    NUM_LAYERS = 3  # 编码器层数（论文默认3）
    NUM_MODES = 64  # 频率分量数（论文默认64）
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

    # 3. 初始化FEDformer分类模型
    model = FEDformerClassifier(
        input_dim=INPUT_DIM,
        num_classes=NUM_CLASSES,
        d_model=D_MODEL,
        num_layers=NUM_LAYERS,
        num_modes=NUM_MODES
    )

    # 4. 训练模型
    model = train_fedformer(model, train_loader, test_loader, EPOCHS, LR, DEVICE)

    # 5. 测试模型
    test_acc = test_model(model, test_loader, DEVICE)