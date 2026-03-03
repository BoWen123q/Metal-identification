"""
Time Series Transformer (TST) - KDD 2021 论文复现
基于论文: "A Transformer-based Framework for Multivariate Time Series Representation Learning"
作者: George Zerveas et al.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Optional, Tuple
import copy


# ==================== 1. 基础组件 ====================

class LearnablePositionalEncoding(nn.Module):
    """
    可学习的位置编码 (论文第3.1节)
    比正弦/余弦位置编码表现更好
    """

    def __init__(self, max_len: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        # 可学习的参数 [max_len, 1, d_model]
        self.pe = nn.Parameter(torch.empty(max_len, 1, d_model))
        nn.init.uniform_(self.pe, -0.02, 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [seq_len, batch_size, d_model]
        """
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class FixedPositionalEncoding(nn.Module):
    """
    固定的正弦/余弦位置编码 (原始Transformer使用)
    """

    def __init__(self, max_len: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)  # [max_len, 1, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class BatchNormTransformerEncoderLayer(nn.Module):
    """
    使用批归一化的Transformer编码器层 (论文第3.1节关键创新)
    论文发现对于时间序列数据，BatchNorm比LayerNorm效果更好
    """

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048,
                 dropout: float = 0.1, activation: str = "gelu"):
        super().__init__()

        # 多头自注意力
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=False)

        # 前馈网络
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        # 使用批归一化替代层归一化
        # 注意：BatchNorm1d期望输入 [batch_size, channels, seq_len]
        self.norm1 = nn.BatchNorm1d(d_model)
        self.norm2 = nn.BatchNorm1d(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = F.gelu if activation == "gelu" else F.relu

    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None,
                src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            src: [seq_len, batch_size, d_model]
        """
        # 自注意力 + 残差连接
        src2 = self.self_attn(src, src, src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)

        # 批归一化1: 需要调整维度 [seq_len, batch_size, d_model] -> [batch_size, d_model, seq_len]
        src = src.permute(1, 2, 0)  # [batch_size, d_model, seq_len]
        src = self.norm1(src)
        src = src.permute(2, 0, 1)  # [seq_len, batch_size, d_model]

        # 前馈网络 + 残差连接
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)

        # 批归一化2
        src = src.permute(1, 2, 0)  # [batch_size, d_model, seq_len]
        src = self.norm2(src)
        src = src.permute(2, 0, 1)  # [seq_len, batch_size, d_model]

        return src


# ==================== 2. 主模型架构 ====================

class TSTransformerEncoder(nn.Module):
    """
    Time Series Transformer 编码器
    论文核心架构：仅使用Encoder，不使用Decoder
    """

    def __init__(self,
                 feat_dim: int,  # 输入特征维度 (变量数m)
                 max_len: int,  # 最大序列长度
                 d_model: int = 128,  # 模型维度
                 n_heads: int = 16,  # 注意力头数
                 num_layers: int = 3,  # 编码器层数
                 dim_feedforward: int = 256,  # 前馈网络维度
                 dropout: float = 0.1,
                 pos_encoding: str = 'learnable',  # 'learnable' 或 'fixed'
                 activation: str = 'gelu',
                 norm: str = 'BatchNorm',  # 'BatchNorm' 或 'LayerNorm'
                 freeze: bool = False):
        super().__init__()

        self.feat_dim = feat_dim
        self.max_len = max_len
        self.d_model = d_model
        self.dropout = dropout

        # 输入投影：将输入特征从feat_dim映射到d_model (论文公式1)
        self.input_projection = nn.Linear(feat_dim, d_model)

        # 位置编码
        if pos_encoding == 'learnable':
            self.pos_encoder = LearnablePositionalEncoding(max_len, d_model, dropout)
        else:
            self.pos_encoder = FixedPositionalEncoding(max_len, d_model, dropout)

        # Transformer编码器层
        if norm == 'BatchNorm':
            encoder_layer = BatchNormTransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation
            )
        else:
            # 使用标准PyTorch的LayerNorm版本
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
                batch_first=False
            )

        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 输出激活
        self.act = F.gelu if activation == 'gelu' else F.relu

        if freeze:
            self._freeze()

    def _freeze(self):
        """冻结所有层，仅用于特征提取"""
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor, padding_masks: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, feat_dim] 或 [batch_size, feat_dim, seq_len]
            padding_masks: [batch_size, seq_len] 的布尔掩码，True表示有效位置

        Returns:
            output: [batch_size, seq_len, d_model] 每个时间步的表示
        """
        # 确保输入维度正确 [batch_size, seq_len, feat_dim]
        if x.ndim == 3 and x.size(1) != self.max_len and x.size(2) == self.max_len:
            x = x.transpose(1, 2)  # [batch_size, max_len, feat_dim]

        batch_size, seq_len, _ = x.shape

        # 输入投影并缩放 (论文提到乘以sqrt(d_model))
        x = self.input_projection(x) * math.sqrt(self.d_model)  # [batch_size, seq_len, d_model]

        # 调整维度以适应Transformer [seq_len, batch_size, d_model]
        x = x.permute(1, 0, 2)

        # 添加位置编码
        x = self.pos_encoder(x)

        # 处理padding掩码 (论文第3.1节)
        # 将padding_masks转换为key_padding_mask (True表示忽略)
        key_padding_mask = None
        if padding_masks is not None:
            # padding_masks: True表示有效数据，False表示padding
            # key_padding_mask: True表示需要忽略的位置
            key_padding_mask = ~padding_masks

        # Transformer编码
        output = self.transformer_encoder(x, src_key_padding_mask=key_padding_mask)
        # output: [seq_len, batch_size, d_model]

        # 调整回 [batch_size, seq_len, d_model]
        output = output.permute(1, 0, 2)
        output = self.act(output)

        return output


class TSTransformerEncoderClassiregressor(nn.Module):
    """
    用于分类或回归的完整模型 (论文第3.2节)
    将编码器输出连接并通过线性层映射到预测目标
    """

    def __init__(self,
                 feat_dim: int,
                 max_len: int,
                 d_model: int = 128,
                 n_heads: int = 16,
                 num_layers: int = 3,
                 dim_feedforward: int = 256,
                 num_classes: int = 2,  # 分类：类别数；回归：输出维度(通常为1)
                 dropout: float = 0.1,
                 pos_encoding: str = 'learnable',
                 activation: str = 'gelu',
                 norm: str = 'BatchNorm',
                 freeze: bool = False):
        super().__init__()

        self.max_len = max_len
        self.d_model = d_model
        self.num_classes = num_classes

        # Transformer编码器
        self.encoder = TSTransformerEncoder(
            feat_dim=feat_dim,
            max_len=max_len,
            d_model=d_model,
            n_heads=n_heads,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            pos_encoding=pos_encoding,
            activation=activation,
            norm=norm,
            freeze=freeze
        )

        # 输出层：将所有时间步的表示连接后映射到预测目标 (论文公式4)
        # 输入维度: max_len * d_model
        self.output_layer = nn.Linear(max_len * d_model, num_classes)

    def forward(self, x: torch.Tensor, padding_masks: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, feat_dim]
            padding_masks: [batch_size, seq_len]

        Returns:
            logits: [batch_size, num_classes] (分类) 或 [batch_size, num_classes] (回归)
        """
        # 获取编码器输出 [batch_size, seq_len, d_model]
        z = self.encoder(x, padding_masks)

        # 展平所有时间步的表示 [batch_size, seq_len * d_model]
        z_flat = z.reshape(z.size(0), -1)

        # 输出预测
        output = self.output_layer(z_flat)

        return output


# ==================== 3. 自监督预训练组件 ====================

class MaskedInputReconstruction(nn.Module):
    """
    自监督预训练任务：掩码输入重建 (论文第3.3节)
    使用几何分布生成掩码，而非简单的伯努利分布
    """

    def __init__(self,
                 encoder: TSTransformerEncoder,
                 feat_dim: int,
                 mask_ratio: float = 0.15,
                 mean_mask_length: float = 3.0):
        super().__init__()

        self.encoder = encoder
        self.feat_dim = feat_dim
        self.mask_ratio = mask_ratio
        self.mean_mask_length = mean_mask_length

        # 重建头：将d_model映射回原始特征维度
        self.reconstruction_head = nn.Linear(encoder.d_model, feat_dim)

    def generate_mask(self, batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        生成状态转移掩码 (论文第3.3节)
        使用几何分布控制掩码段长度，而非独立采样
        """
        # 对每个样本和每个变量独立生成掩码
        # 掩码形状: [batch_size, seq_len, feat_dim]
        masks = torch.ones(batch_size, seq_len, self.feat_dim, device=device)

        # 状态转移概率
        p_mask = 1.0 / self.mean_mask_length  # 从unmasked转为masked的概率
        p_unmask = p_mask * self.mask_ratio / (1 - self.mask_ratio)  # 从masked转为unmasked的概率

        for b in range(batch_size):
            for f in range(self.feat_dim):
                state = 1  # 1=unmasked, 0=masked
                for t in range(seq_len):
                    if state == 1:  # 当前未掩码
                        if torch.rand(1).item() < p_mask:
                            state = 0
                    else:  # 当前掩码
                        if torch.rand(1).item() < p_unmask:
                            state = 1

                    masks[b, t, f] = state

        return masks

    def forward(self, x: torch.Tensor, padding_masks: Optional[torch.Tensor] = None) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch_size, seq_len, feat_dim] 原始输入

        Returns:
            reconstruction: [batch_size, seq_len, feat_dim] 重建输出
            mask: [batch_size, seq_len, feat_dim] 使用的掩码
            loss: 标量损失值
        """
        batch_size, seq_len, _ = x.shape
        device = x.device

        # 生成掩码
        mask = self.generate_mask(batch_size, seq_len, device)  # 1=保留, 0=掩码

        # 应用掩码 (将被掩码位置设为0)
        masked_input = x * mask

        # 编码
        z = self.encoder(masked_input, padding_masks)  # [batch_size, seq_len, d_model]

        # 重建
        reconstruction = self.reconstruction_head(z)  # [batch_size, seq_len, feat_dim]

        # 计算损失：仅在被掩码的位置计算MSE (论文公式)
        # 找到被掩码的位置 (mask == 0)
        mask_bool = (mask == 0)

        if mask_bool.sum() > 0:
            loss = F.mse_loss(reconstruction[mask_bool], x[mask_bool])
        else:
            loss = torch.tensor(0.0, device=device)

        return reconstruction, mask, loss


# ==================== 4. 训练工具 ====================

class TSTTrainer:
    """
    TST模型训练器，支持监督学习和自监督预训练
    """

    def __init__(self,
                 model: nn.Module,
                 learning_rate: float = 1e-3,
                 weight_decay: float = 1e-5,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):

        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def train_supervised_epoch(self, dataloader, task='classification'):
        """监督训练一个epoch"""
        self.model.train()
        total_loss = 0

        for batch in dataloader:
            if task == 'classification':
                x, y, padding_masks = batch
                x, y = x.to(self.device), y.to(self.device)
                padding_masks = padding_masks.to(self.device) if padding_masks is not None else None

                self.optimizer.zero_grad()
                logits = self.model(x, padding_masks)
                loss = F.cross_entropy(logits, y)

            else:  # regression
                x, y, padding_masks = batch
                x, y = x.to(self.device), y.to(self.device)
                padding_masks = padding_masks.to(self.device) if padding_masks is not None else None

                self.optimizer.zero_grad()
                pred = self.model(x, padding_masks)
                loss = F.mse_loss(pred, y)

            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / len(dataloader)

    def train_unsupervised_epoch(self, dataloader):
        """自监督预训练一个epoch"""
        if not hasattr(self.model, 'encoder'):
            raise ValueError("Model must have an encoder for unsupervised pretraining")

        # 创建掩码重建模块
        reconstructor = MaskedInputReconstruction(
            self.model.encoder,
            feat_dim=self.model.encoder.feat_dim
        ).to(self.device)

        reconstructor.train()
        total_loss = 0

        for batch in dataloader:
            x, _, padding_masks = batch  # 忽略标签
            x = x.to(self.device)
            padding_masks = padding_masks.to(self.device) if padding_masks is not None else None

            self.optimizer.zero_grad()
            _, _, loss = reconstructor(x, padding_masks)

            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / len(dataloader)

    def evaluate(self, dataloader, task='classification'):
        """评估模型"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in dataloader:
                if task == 'classification':
                    x, y, padding_masks = batch
                    x, y = x.to(self.device), y.to(self.device)
                    padding_masks = padding_masks.to(self.device) if padding_masks is not None else None

                    logits = self.model(x, padding_masks)
                    loss = F.cross_entropy(logits, y)
                    pred = logits.argmax(dim=1)
                    correct += (pred == y).sum().item()
                    total += y.size(0)

                else:  # regression
                    x, y, padding_masks = batch
                    x, y = x.to(self.device), y.to(self.device)
                    padding_masks = padding_masks.to(self.device) if padding_masks is not None else None

                    pred = self.model(x, padding_masks)
                    loss = F.mse_loss(pred, y)

                total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total if task == 'classification' else None

        return avg_loss, accuracy


# ==================== 5. 数据预处理工具 ====================

class TimeSeriesPreprocessor:
    """
    时间序列数据预处理 (论文第3.1节)
    包括标准化和padding处理
    """

    def __init__(self, max_len: int):
        self.max_len = max_len
        self.mean = None
        self.std = None

    def fit(self, X: np.ndarray):
        """
        计算训练集的均值和标准差
        X: [n_samples, seq_len, n_features]
        """
        # 按特征维度计算
        self.mean = np.mean(X, axis=(0, 1), keepdims=True)  # [1, 1, n_features]
        self.std = np.std(X, axis=(0, 1), keepdims=True) + 1e-8

    def transform(self, X: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        标准化并padding到max_len
        返回: (x_normalized, padding_masks)
        """
        # 标准化
        X_norm = (X - self.mean) / self.std

        n_samples, seq_len, n_features = X_norm.shape

        # 创建padding mask (True表示有效数据)
        padding_masks = torch.ones(n_samples, self.max_len, dtype=torch.bool)

        if seq_len < self.max_len:
            # 需要padding
            pad_len = self.max_len - seq_len
            X_padded = np.pad(X_norm, ((0, 0), (0, pad_len), (0, 0)), mode='constant')
            padding_masks[:, seq_len:] = False  # 标记padding位置
        elif seq_len > self.max_len:
            # 截断
            X_padded = X_norm[:, :self.max_len, :]
        else:
            X_padded = X_norm
            padding_masks = torch.ones(n_samples, seq_len, dtype=torch.bool)

        return torch.FloatTensor(X_padded), padding_masks

    def fit_transform(self, X: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        self.fit(X)
        return self.transform(X)


# ==================== 6. 使用示例 ====================

def create_sample_data(n_samples=1000, seq_len=100, n_features=10, n_classes=5, task='classification'):
    """创建示例数据用于测试"""
    X = np.random.randn(n_samples, seq_len, n_features).astype(np.float32)

    if task == 'classification':
        y = np.random.randint(0, n_classes, n_samples)
    else:
        y = np.random.randn(n_samples, 1).astype(np.float32)  # 回归任务

    return X, y


def demo():
    """演示完整流程"""
    print("=" * 50)
    print("TST (Time Series Transformer) 演示")
    print("基于 KDD 2021 论文复现")
    print("=" * 50)

    # 参数设置
    batch_size = 32
    seq_len = 50
    n_features = 8  # 多变量时间序列的变量数
    max_len = 64  # 模型最大序列长度
    d_model = 64
    n_heads = 4
    num_layers = 2
    n_classes = 3  # 分类类别数

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n使用设备: {device}")

    # 1. 创建示例数据
    print("\n1. 创建示例数据...")
    X_train, y_train = create_sample_data(800, seq_len, n_features, n_classes, 'classification')
    X_test, y_test = create_sample_data(200, seq_len, n_features, n_classes, 'classification')

    # 2. 数据预处理
    print("2. 数据预处理...")
    preprocessor = TimeSeriesPreprocessor(max_len=max_len)
    X_train_tensor, train_masks = preprocessor.fit_transform(X_train)
    X_test_tensor, test_masks = preprocessor.transform(X_test)

    y_train_tensor = torch.LongTensor(y_train)
    y_test_tensor = torch.LongTensor(y_test)

    print(f"   训练集形状: {X_train_tensor.shape}")
    print(f"   测试集形状: {X_test_tensor.shape}")

    # 创建DataLoader
    train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor, train_masks)
    test_dataset = torch.utils.data.TensorDataset(X_test_tensor, y_test_tensor, test_masks)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size)

    # 3. 创建模型
    print("\n3. 创建TST模型...")
    model = TSTransformerEncoderClassiregressor(
        feat_dim=n_features,
        max_len=max_len,
        d_model=d_model,
        n_heads=n_heads,
        num_layers=num_layers,
        dim_feedforward=d_model * 2,
        num_classes=n_classes,
        dropout=0.1,
        pos_encoding='learnable',  # 论文推荐
        activation='gelu',
        norm='BatchNorm'  # 论文关键创新
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   模型参数量: {n_params:,}")

    # 4. 训练
    print("\n4. 开始训练...")
    trainer = TSTTrainer(model, learning_rate=1e-3, device=device)

    epochs = 5
    for epoch in range(epochs):
        train_loss = trainer.train_supervised_epoch(train_loader, task='classification')
        test_loss, test_acc = trainer.evaluate(test_loader, task='classification')
        print(
            f"   Epoch {epoch + 1}/{epochs} - 训练损失: {train_loss:.4f}, 测试损失: {test_loss:.4f}, 测试准确率: {test_acc:.4f}")

    # 5. 自监督预训练演示
    print("\n5. 自监督预训练演示...")
    # 创建新的编码器用于预训练
    pretrain_encoder = TSTransformerEncoder(
        feat_dim=n_features,
        max_len=max_len,
        d_model=d_model,
        n_heads=n_heads,
        num_layers=num_layers,
        dim_feedforward=d_model * 2,
        dropout=0.1,
        pos_encoding='learnable',
        activation='gelu',
        norm='BatchNorm'
    )

    reconstructor = MaskedInputReconstruction(pretrain_encoder, feat_dim=n_features)
    reconstructor = reconstructor.to(device)
    optimizer = torch.optim.AdamW(reconstructor.parameters(), lr=1e-3)

    # 预训练几个epoch
    for epoch in range(3):
        total_loss = 0
        for batch in train_loader:
            x, _, masks = batch
            x = x.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            _, _, loss = reconstructor(x, masks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"   预训练 Epoch {epoch + 1} - 重建损失: {total_loss / len(train_loader):.4f}")

    print("\n" + "=" * 50)
    print("演示完成!")
    print("=" * 50)


if __name__ == "__main__":
    demo()