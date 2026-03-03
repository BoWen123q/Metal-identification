import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# -------------------------- 1. 时间序列→类代价体积转换（适配论文3.1节） --------------------------
def ts_to_cost_volume(x, win_size=8):
    """
    将时间序列转换为类代价体积（局部时间窗口×特征维度）
    x: 输入张量 [batch_size, seq_len, input_dim]
    win_size: 局部时间窗口大小（模拟论文代价图的局部关联）
    return: 类代价体积 [batch_size, seq_len-win_size+1, win_size, input_dim]
    """
    batch_size, seq_len, input_dim = x.shape
    if seq_len < win_size:
        x = F.pad(x, (0, 0, 0, win_size - seq_len))  # 零填充到窗口大小
        seq_len = win_size
    # 滑动窗口提取局部时间片段，形成类代价体积
    cost_volume = x.unfold(dim=1, size=win_size, step=1)  # [batch_size, num_windows, input_dim, win_size]
    cost_volume = cost_volume.transpose(2, 3)  # [batch_size, num_windows, win_size, input_dim]
    return cost_volume


# -------------------------- 2. 交替组注意力（AGT）核心模块（论文3.2节） --------------------------
class SpatiallySeparableSelfAttention(nn.Module):
    """空间可分离自注意力（SS-SelfAttention，论文3.2节）"""

    def __init__(self, d_model=128, nhead=8, dropout=0.2):
        super().__init__()
        self.nhead = nhead
        self.d_model = d_model
        self.head_dim = d_model // nhead
        assert self.head_dim * nhead == d_model, "d_model must be divisible by nhead"

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        """x: [batch_size * K, num_tokens, d_model]"""
        batch_size, num_tokens, _ = x.shape
        # 多头投影
        q = self.q_proj(x).reshape(batch_size, num_tokens, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(batch_size, num_tokens, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(batch_size, num_tokens, self.nhead, self.head_dim).transpose(1, 2)

        # 空间可分离注意力（简化版，适配时间序列）
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(self.dropout(attn_weights), v)

        # 聚合多头
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, num_tokens, self.d_model)
        out = self.out_proj(attn_output)
        return self.norm(x + self.dropout(out))


class AlternateGroupTransformerLayer(nn.Module):
    """交替组Transformer层（AGT，论文3.2节）"""

    def __init__(self, d_model=128, nhead=8, dim_feedforward=256, dropout=0.2):
        super().__init__()
        #  intra-cost-map 自注意力（组内注意力）
        self.intra_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        #  inter-cost-map 空间可分离自注意力（组间注意力）
        self.inter_attn = SpatiallySeparableSelfAttention(d_model, nhead, dropout)
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: [batch_size, num_windows, K, d_model]（K为latent token数）
        return: 编码后特征 [batch_size, num_windows, K, d_model]
        """
        batch_size, num_windows, K, d_model = x.shape

        # 1. intra-cost-map注意力（每个窗口的K个token内部交互）
        x_intra = x.reshape(-1, K, d_model)  # [batch_size*num_windows, K, d_model]
        attn_intra, _ = self.intra_attn(x_intra, x_intra, x_intra)
        x_intra = self.norm1(x_intra + self.dropout(attn_intra))
        x_intra = x_intra + self.dropout(self.ffn(x_intra))
        x_intra = self.norm2(x_intra)
        x_intra = x_intra.reshape(batch_size, num_windows, K, d_model)

        # 2. inter-cost-map注意力（所有窗口的第i个token交互）
        x_inter = x_intra.permute(0, 2, 1, 3)  # [batch_size, K, num_windows, d_model]
        x_inter = x_inter.reshape(-1, num_windows, d_model)  # [batch_size*K, num_windows, d_model]
        x_inter = self.inter_attn(x_inter)
        x_inter = x_inter.reshape(batch_size, K, num_windows, d_model)
        x_inter = x_inter.permute(0, 2, 1, 3)  # [batch_size, num_windows, K, d_model]

        return x_inter


# -------------------------- 3. 代价体积编码器（论文3.2节） --------------------------
class CostVolumeEncoder(nn.Module):
    def __init__(self, win_size=8, input_dim=1, K=8, d_model=128, num_agt_layers=3, nhead=8, dim_feedforward=256,
                 dropout=0.2):
        super().__init__()
        self.K = K  # latent token数
        self.d_model = d_model
        self.win_size = win_size

        # 1. 代价体积补丁化+嵌入
        self.patch_embed = nn.Linear(win_size * input_dim, d_model)

        # 2. Latent token聚合（论文3.2节：latent summarization）
        self.latent_tokens = nn.Parameter(torch.randn(1, K, d_model))  # 可学习的latent codewords
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # 3. 交替组Transformer层堆叠
        self.agt_layers = nn.ModuleList([
            AlternateGroupTransformerLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_agt_layers)
        ])

        # 位置编码
        self.pos_embed = nn.Parameter(torch.randn(1, 1000, d_model))  # 支持最多1000个窗口

    def forward(self, cost_volume):
        """
        cost_volume: [batch_size, num_windows, win_size, input_dim]
        return: 代价记忆 [batch_size, num_windows, K, d_model]
        """
        batch_size, num_windows, win_size, input_dim = cost_volume.shape

        # 1. 补丁嵌入
        patches_flat = cost_volume.reshape(batch_size, num_windows, -1)  # [batch_size, num_windows, win_size*input_dim]
        x = self.patch_embed(patches_flat)  # [batch_size, num_windows, d_model]

        # 2. 添加位置编码
        if num_windows <= self.pos_embed.shape[1]:
            x = x + self.pos_embed[:, :num_windows, :]
        else:
            x = x + self.pos_embed

        # 3. Latent token聚合（将每个窗口的d_model特征映射为K个latent token）
        latent_tokens = self.latent_tokens.expand(batch_size, -1, -1)  # [batch_size, K, d_model]
        q = self.q_proj(latent_tokens)  # [batch_size, K, d_model]
        k = self.k_proj(x)  # [batch_size, num_windows, d_model]
        v = self.v_proj(x)  # [batch_size, num_windows, d_model]

        # 注意力聚合
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.d_model)  # [batch_size, K, num_windows]
        attn_weights = F.softmax(attn_weights, dim=-1)
        latent_agg = torch.matmul(attn_weights, v)  # [batch_size, K, d_model]
        # 重塑为[batch_size, num_windows, K, d_model]（每个窗口对应K个latent token）
        x_latent = latent_agg.unsqueeze(1).expand(-1, num_windows, -1, -1)

        # 4. 交替组Transformer编码
        for agt_layer in self.agt_layers:
            x_latent = agt_layer(x_latent)

        return x_latent  # 代价记忆


# -------------------------- 4. 动态查询解码器（适配论文3.3节） --------------------------
class DynamicQueryDecoder(nn.Module):
    def __init__(self, d_model=128, K=8, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        # 动态位置查询生成
        self.query_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        # 交叉注意力（查询代价记忆）
        self.cross_attn = nn.MultiheadAttention(d_model, 8, dropout=dropout, batch_first=True)
        # 特征聚合
        self.agg_proj = nn.Linear(d_model * K, d_model)

    def forward(self, cost_memory):
        """
        cost_memory: [batch_size, num_windows, K, d_model]
        return: 聚合特征 [batch_size, d_model]
        """
        batch_size, num_windows, K, d_model = cost_memory.shape

        # 1. 生成动态位置查询（基于每个窗口的平均特征）
        window_avg = cost_memory.mean(dim=2)  # [batch_size, num_windows, d_model]
        dynamic_queries = self.query_proj(window_avg)  # [batch_size, num_windows, d_model]

        # 2. 交叉注意力查询代价记忆
        cost_memory_flat = cost_memory.reshape(batch_size * num_windows, K,
                                               d_model)  # [batch_size*num_windows, K, d_model]
        queries_flat = dynamic_queries.reshape(batch_size * num_windows, 1,
                                               d_model)  # [batch_size*num_windows, 1, d_model]

        attn_out, _ = self.cross_attn(queries_flat, cost_memory_flat, cost_memory_flat)
        attn_out = attn_out.squeeze(1)  # [batch_size*num_windows, d_model]

        # 3. 窗口维度聚合
        attn_out = attn_out.reshape(batch_size, num_windows, d_model)
        global_feat = attn_out.mean(dim=1)  # [batch_size, d_model]

        return global_feat


# -------------------------- 5. FlowFormer分类模型（适配时间序列分类） --------------------------
class FlowFormerClassifier(nn.Module):
    def __init__(self, input_dim=1, num_classes=2, win_size=8, K=8, d_model=128, num_agt_layers=3, dropout=0.2):
        super().__init__()
        # 类代价体积转换
        self.win_size = win_size
        # 代价体积编码器
        self.cost_encoder = CostVolumeEncoder(
            win_size=win_size,
            input_dim=input_dim,
            K=K,
            d_model=d_model,
            num_agt_layers=num_agt_layers,
            dropout=dropout
        )
        # 动态查询解码器
        self.decoder = DynamicQueryDecoder(d_model=d_model, K=K, dropout=dropout)
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, num_classes)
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
        x = x.transpose(1, 2)  # [batch_size, input_dim, seq_len]
        x = self.instance_norm(x).transpose(1, 2)  # [batch_size, seq_len, input_dim]

        # 1. 时间序列→类代价体积
        cost_volume = ts_to_cost_volume(x, self.win_size)  # [batch_size, num_windows, win_size, input_dim]

        # 2. 代价体积编码
        cost_memory = self.cost_encoder(cost_volume)  # [batch_size, num_windows, K, d_model]

        # 3. 动态查询解码
        global_feat = self.decoder(cost_memory)  # [batch_size, d_model]

        # 4. 分类
        logits = self.classifier(global_feat)
        return logits


# -------------------------- 6. 数据集加载（适配UEA/UCR数据集） --------------------------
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


# -------------------------- 7. 训练与评估函数 --------------------------
def train_flowformer(model, train_loader, val_loader, epochs=50, lr=1e-3, device='cuda'):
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


# -------------------------- 8. 运行示例（UCR数据集） --------------------------
if __name__ == "__main__":
    # 超参数（参考论文设置适配）
    INPUT_DIM = 1  # 单变量=1，多变量设为特征数
    NUM_CLASSES = 2  # 数据集类别数（示例：FordA为2类）
    WIN_SIZE = 8  # 局部时间窗口大小
    K = 8  # latent token数（论文默认8）
    D_MODEL = 128  # 模型维度
    NUM_AGT_LAYERS = 3  # AGT层数（论文默认3）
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

    # 3. 初始化FlowFormer分类模型
    model = FlowFormerClassifier(
        input_dim=INPUT_DIM,
        num_classes=NUM_CLASSES,
        win_size=WIN_SIZE,
        K=K,
        d_model=D_MODEL,
        num_agt_layers=NUM_AGT_LAYERS
    )

    # 4. 训练模型
    model = train_flowformer(model, train_loader, test_loader, EPOCHS, LR, DEVICE)

    # 5. 测试模型
    test_acc = test_model(model, test_loader, DEVICE)