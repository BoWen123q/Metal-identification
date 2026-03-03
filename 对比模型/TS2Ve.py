import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# -------------------------- 1. 数据增强模块（论文核心） --------------------------
def timestamp_mask(x, mask_prob=0.5):
    """时间戳掩码：对投影后的潜向量掩码，Bernoulli分布p=0.5"""
    batch_size, seq_len, feat_dim = x.shape
    mask = torch.bernoulli(torch.ones(batch_size, seq_len, 1) * (1 - mask_prob)).to(x.device)
    return x * mask

def random_crop(x, min_crop_len=16):
    """随机重叠裁剪：生成两个重叠子序列，保证上下文一致性"""
    batch_size, seq_len, feat_dim = x.shape
    if seq_len <= min_crop_len:
        return x, x
    crop_len = np.random.randint(min_crop_len, seq_len + 1)
    a1 = np.random.randint(0, seq_len - crop_len + 1)
    b1 = a1 + crop_len
    a2 = np.random.randint(max(0, a1 - crop_len // 2), min(b1 - crop_len // 2, seq_len - crop_len + 1))
    b2 = a2 + crop_len
    return x[:, a1:b1, :], x[:, a2:b2, :]

# -------------------------- 2. 空洞CNN骨干网络（论文指定） --------------------------
class DilatedCNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.LayerNorm(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.LayerNorm(out_channels)
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(nn.Conv1d(in_channels, out_channels, 1), nn.LayerNorm(out_channels))

    def forward(self, x):
        residual = self.shortcut(x)
        out = F.relu(self.norm1(self.conv1(x).transpose(1,2))).transpose(1,2)
        out = self.norm2(self.conv2(out).transpose(1,2)).transpose(1,2)
        return F.relu(out + residual)

class DilatedCNNBackbone(nn.Module):
    def __init__(self, in_channels, hidden_dim=320, num_blocks=10):
        super().__init__()
        self.blocks = nn.ModuleList()
        for l in range(num_blocks):
            self.blocks.append(DilatedCNNBlock(in_channels if l==0 else hidden_dim, hidden_dim, dilation=2**l))

    def forward(self, x):
        x = x.transpose(1,2)
        for block in self.blocks:
            x = block(x)
        return x.transpose(1,2)

# -------------------------- 3. TS2Vec核心模型 --------------------------
class TS2Vec(nn.Module):
    def __init__(self, input_dim, hidden_dim=320, temperature=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)  # 输入投影层
        self.backbone = DilatedCNNBackbone(hidden_dim, hidden_dim)  # 空洞CNN骨干
        self.temperature = temperature

    def encode(self, x, apply_mask=True):
        """编码得到时间戳级表征"""
        z = F.relu(self.input_proj(x))
        if apply_mask and self.training:
            z = timestamp_mask(z)
        return self.backbone(z)

    def hierarchical_contrast_loss(self, r1, r2):
        """分层对比损失（论文Algorithm 1）"""
        loss, d = 0.0, 0
        while r1.shape[1] > 1:
            loss += self.dual_contrast_loss(r1, r2)
            r1 = F.max_pool1d(r1.transpose(1,2), 2).transpose(1,2)
            r2 = F.max_pool1d(r2.transpose(1,2), 2).transpose(1,2)
            d += 1
        loss += self.dual_contrast_loss(r1, r2)
        return loss / (d + 1)

    def dual_contrast_loss(self, r1, r2):
        """时间+实例双对比损失（论文公式3）"""
        r1, r2 = F.normalize(r1, dim=-1), F.normalize(r2, dim=-1)
        loss_temp = self.temporal_contrast_loss(r1, r2)
        loss_inst = self.instance_contrast_loss(r1, r2)
        return (loss_temp + loss_inst) / (r1.shape[0] * r1.shape[1])

    def temporal_contrast_loss(self, r1, r2):
        """时间维度对比损失（论文公式1）"""
        batch_size, seq_len = r1.shape[0], r1.shape[1]
        loss = 0.0
        for b in range(batch_size):
            sim = torch.matmul(r1[b], r2[b].T) / self.temperature
            loss += -torch.diag(sim).sum() + torch.log(torch.exp(sim).sum(dim=1)).sum()
        return loss

    def instance_contrast_loss(self, r1, r2):
        """实例维度对比损失（论文公式2）"""
        batch_size, seq_len = r1.shape[0], r1.shape[1]
        loss = 0.0
        for t in range(seq_len):
            sim = torch.matmul(r1[:,t,:], r2[:,t,:].T) / self.temperature
            loss += -torch.diag(sim).sum() + torch.log(torch.exp(sim).sum(dim=1)).sum()
        return loss

    def forward(self, x):
        """训练前向：生成两个视图并计算分层对比损失"""
        x1, x2 = random_crop(x)
        r1, r2 = self.encode(x1), self.encode(x2)
        return self.hierarchical_contrast_loss(r1, r2)

    def get_instance_repr(self, x):
        """提取实例级表征：时间轴最大池化（论文4.1节）"""
        self.eval()
        with torch.no_grad():
            r = self.encode(x, apply_mask=False)
            inst_repr = F.max_pool1d(r.transpose(1,2), kernel_size=r.shape[1]).squeeze(-1)
        self.train()
        return inst_repr.cpu().numpy()

# -------------------------- 4. 数据集加载（适配UCR/UEA） --------------------------
class TimeSeriesClsDataset(Dataset):
    def __init__(self, data, labels, normalize=True):
        self.labels = labels
        # 数据标准化
        if normalize:
            scaler = StandardScaler()
            data = scaler.fit_transform(data.reshape(-1, data.shape[-1])).reshape(data.shape)
        self.data = torch.FloatTensor(data)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def load_ucr_data(file_path):
    """加载UCR单变量数据集（csv/txt），格式：标签,时间序列点1,点2,..."""
    data = np.loadtxt(file_path, delimiter=',')
    labels = data[:, 0].astype(int)
    ts_data = data[:, 1:].reshape(-1, data.shape[1]-1, 1)  # [N, seq_len, 1]
    return ts_data, labels

# -------------------------- 5. 训练与分类主函数 --------------------------
def train_ts2vec_cls(ts2vec, train_loader, val_loader, epochs=50, lr=1e-3, device='cuda'):
    """TS2Vec无监督预训练"""
    ts2vec = ts2vec.to(device)
    optimizer = torch.optim.Adam(ts2vec.parameters(), lr=lr, weight_decay=1e-5)
    for epoch in range(epochs):
        ts2vec.train()
        total_loss = 0.0
        for batch_x, _ in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            loss = ts2vec(batch_x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_x.shape[0]
        avg_loss = total_loss / len(train_loader.dataset)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Avg Contrast Loss: {avg_loss:.4f}")
    return ts2vec

def extract_all_repr(ts2vec, dataloader, device='cuda'):
    """提取数据集所有样本的实例级表征"""
    ts2vec = ts2vec.to(device)
    all_repr, all_labels = [], []
    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device)
        reprs = ts2vec.get_instance_repr(batch_x)
        all_repr.append(reprs)
        all_labels.append(batch_y.numpy())
    return np.concatenate(all_repr, axis=0), np.concatenate(all_labels, axis=0)

def svm_classify(train_repr, train_labels, test_repr, test_labels):
    """SVM分类（RBF核，论文指定评估方式）"""
    svm = SVC(kernel='rbf', gamma='auto', random_state=42)
    svm.fit(train_repr, train_labels)
    y_pred = svm.predict(test_repr)
    acc = accuracy_score(test_labels, y_pred)
    return acc, y_pred

# -------------------------- 6. 运行示例（UCR数据集） --------------------------
if __name__ == "__main__":
    # 超参数（严格遵循论文）
    INPUT_DIM = 1  # 单变量=1，多变量设为特征数
    HIDDEN_DIM = 320  # 表征维度论文固定320
    BATCH_SIZE = 32
    EPOCHS = 50
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 加载数据（替换为你的UCR数据集路径）
    # 示例：FordA数据集（UCR经典数据集）
    train_data, train_labels = load_ucr_data("FordA_TRAIN.txt")
    test_data, test_labels = load_ucr_data("FordA_TEST.txt")

    # 2. 构建数据集和数据加载器
    train_dataset = TimeSeriesClsDataset(train_data, train_labels)
    test_dataset = TimeSeriesClsDataset(test_data, test_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3. 初始化TS2Vec模型
    ts2vec = TS2Vec(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM)

    # 4. 无监督预训练TS2Vec
    ts2vec = train_ts2vec_cls(ts2vec, train_loader, test_loader, EPOCHS, device=DEVICE)

    # 5. 提取训练/测试集的实例级表征
    train_repr, train_labels = extract_all_repr(ts2vec, train_loader, DEVICE)
    test_repr, test_labels = extract_all_repr(ts2vec, test_loader, DEVICE)

    # 6. SVM分类并评估
    acc, y_pred = svm_classify(train_repr, train_labels, test_repr, test_labels)
    print(f"\nTime Series Classification Accuracy: {acc * 100:.2f}%")