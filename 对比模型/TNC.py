import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from statsmodels.tsa.stattools import adfuller
import random


# -------------------------- 1. 时序邻域生成（论文2节） --------------------------
def adf_stationarity_test(series):
    """ADF检验判断序列平稳性，用于自动确定邻域范围"""
    result = adfuller(series)
    p_value = result[1]
    return p_value  # p_value < 0.01 则序列平稳


def generate_temporal_neighborhoods(data, window_size=50, eta_init=1.0, max_eta=3.0):
    """
    为每个时间窗口生成时序邻域（正样本）和非邻域（无标签样本）
    data: [seq_len, input_dim] 单变量/多变量时间序列
    window_size: 窗口长度δ
    eta_init: 初始邻域范围参数
    max_eta: 最大邻域范围（避免跨多个状态）
    return: 邻域对列表 [(W_t, W_l) for W_l in N_t] + 非邻域对列表 [(W_t, W_k) for W_k in \bar{N}_t]
    """
    seq_len, input_dim = data.shape
    num_windows = seq_len - window_size + 1
    neighborhoods = []  # 正样本对 (W_t, W_l)
    non_neighborhoods = []  # 无标签样本对 (W_t, W_k)

    for t in range(num_windows):
        # 1. 提取中心窗口 W_t
        W_t = data[t:t + window_size, :]

        # 2. 自动确定邻域范围η（基于ADF检验）
        eta = eta_init
        while eta <= max_eta:
            # 邻域窗口范围：[t - int(eta*window_size/2), t + int(eta*window_size/2)]
            start = max(0, t - int(eta * window_size / 2))
            end = min(num_windows - 1, t + int(eta * window_size / 2))
            # 采样邻域窗口的中心位置（高斯分布）
            mu = t
            sigma = eta * window_size / 6  # 6σ覆盖99.7%分布
            l = int(np.random.normal(mu, sigma))
            l = max(start, min(end, l))
            # 检验邻域内序列是否平稳（取第一维特征）
            window_series = data[l:l + window_size, 0]
            p_value = adf_stationarity_test(window_series)
            if p_value < 0.01:  # 平稳则保留当前η
                break
            eta += 0.5

        # 3. 生成邻域样本 N_t（正样本）
        start_n = max(0, t - int(eta * window_size / 2))
        end_n = min(num_windows - 1, t + int(eta * window_size / 2))
        N_t = [l for l in range(start_n, end_n + 1) if l != t]  # 排除自身
        if len(N_t) > 0:
            l = random.choice(N_t)
            W_l = data[l:l + window_size, :]
            neighborhoods.append((W_t, W_l))

        # 4. 生成非邻域样本 \bar{N}_t（无标签样本）
        start_non = max(0, t - int(4 * eta * window_size))
        end_non = min(num_windows - 1, t + int(4 * eta * window_size))
        # 非邻域 = 全体窗口 - 邻域
        all_windows = set(range(num_windows))
        non_N_t = list(all_windows - set(range(start_n, end_n + 1)))
        if len(non_N_t) > 0:
            k = random.choice(non_N_t)
            W_k = data[k:k + window_size, :]
            non_neighborhoods.append((W_t, W_k))

    return neighborhoods, non_neighborhoods


# -------------------------- 2. 编码器与判别器（论文2节） --------------------------
class TimeSeriesEncoder(nn.Module):
    """时间序列编码器（支持RNN/CNN，论文实验用RNN/CNN）"""

    def __init__(self, input_dim, window_size, hidden_dim=64, encoder_type='rnn'):
        super().__init__()
        self.input_dim = input_dim
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        self.encoder_type = encoder_type

        if encoder_type == 'rnn':
            # RNN编码器（适配低频率时间序列）
            self.rnn = nn.GRU(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                bidirectional=True,
                batch_first=True
            )
            self.proj = nn.Linear(hidden_dim * 2, hidden_dim)
        elif encoder_type == 'cnn':
            # CNN编码器（适配高频率时间序列如ECG）
            self.conv_layers = nn.Sequential(
                nn.Conv1d(input_dim, 32, kernel_size=5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
                nn.ReLU()
            )
            # 计算CNN输出长度
            cnn_out_len = window_size // (2 ** 3)  # 3层stride=2的卷积
            self.proj = nn.Linear(128 * cnn_out_len, hidden_dim)

    def forward(self, x):
        """
        x: [batch_size, window_size, input_dim]
        return: 编码表示 [batch_size, hidden_dim]
        """
        if self.encoder_type == 'rnn':
            out, _ = self.rnn(x)  # [batch, window_size, 2*hidden_dim]
            out = out.mean(dim=1)  # 时间维度平均池化
        else:  # cnn
            x = x.transpose(1, 2)  # [batch, input_dim, window_size]
            out = self.conv_layers(x)  # [batch, 128, cnn_out_len]
            out = out.flatten(start_dim=1)  # [batch, 128*cnn_out_len]

        out = self.proj(out)  # [batch, hidden_dim]
        return F.normalize(out, p=2, dim=-1)  # L2归一化


class Discriminator(nn.Module):
    """判别器：预测两个编码是否来自同一时序邻域"""

    def __init__(self, hidden_dim=64, num_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        # 多头部判别器
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
                nn.Sigmoid()
            ) for _ in range(num_heads)
        ])

    def forward(self, z1, z2):
        """
        z1, z2: [batch_size, hidden_dim]（两个窗口的编码）
        return: 判别概率 [batch_size, 1]
        """
        combined = torch.cat([z1, z2], dim=-1)  # [batch, 2*hidden_dim]
        head_outputs = [head(combined) for head in self.heads]
        out = torch.mean(torch.stack(head_outputs, dim=0), dim=0)  # 多头部平均
        return out


# -------------------------- 3. TNC无监督预训练（论文2节） --------------------------
class TNC_Pretrainer:
    def __init__(self, input_dim, window_size, hidden_dim=64, encoder_type='rnn', w=0.1):
        self.encoder = TimeSeriesEncoder(input_dim, window_size, hidden_dim, encoder_type)
        self.discriminator = Discriminator(hidden_dim)
        self.w = w  # PU学习权重（非邻域样本中潜在正样本的概率）
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.encoder.to(self.device)
        self.discriminator.to(self.device)

    def tnc_loss(self, pos_preds, non_pos_preds):
        """
        去偏对比损失（论文公式1）
        pos_preds: 邻域样本对的判别概率 [batch_size, 1]
        non_pos_preds: 非邻域样本对的判别概率 [batch_size, 1]
        return: 总损失
        """
        # 正样本损失：log(D(Z_t, Z_l))
        pos_loss = -torch.log(pos_preds + 1e-8).mean()
        # 无标签样本损失：(1-w)*log(1-D(Z_t, Z_k)) + w*log(D(Z_t, Z_k))
        non_pos_loss = - ((1 - self.w) * torch.log(1 - non_pos_preds + 1e-8) +
                          self.w * torch.log(non_pos_preds + 1e-8)).mean()
        return pos_loss + non_pos_loss

    def pretrain(self, data, window_size=50, epochs=50, batch_size=32, lr=1e-3):
        """
        无监督预训练
        data: [num_samples, seq_len, input_dim] 多样本时间序列
        """
        # 生成所有训练样本对（邻域+非邻域）
        all_pos_pairs = []
        all_non_pos_pairs = []
        for sample in data:
            pos_pairs, non_pos_pairs = generate_temporal_neighborhoods(sample, window_size)
            all_pos_pairs.extend(pos_pairs)
            all_non_pos_pairs.extend(non_pos_pairs)

        # 构建数据集
        class TNCDataset(Dataset):
            def __init__(self, pos_pairs, non_pos_pairs):
                self.pos_pairs = pos_pairs
                self.non_pos_pairs = non_pos_pairs

            def __len__(self):
                return len(self.pos_pairs) + len(self.non_pos_pairs)

            def __getitem__(self, idx):
                if idx < len(self.pos_pairs):
                    w1, w2 = self.pos_pairs[idx]
                    label = 1.0  # 邻域样本对（正样本）
                else:
                    w1, w2 = self.non_pos_pairs[idx - len(self.pos_pairs)]
                    label = 0.0  # 非邻域样本对（无标签样本）
                return torch.FloatTensor(w1), torch.FloatTensor(w2), torch.FloatTensor([label])

        dataset = TNCDataset(all_pos_pairs, all_non_pos_pairs)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # 优化器
        optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.discriminator.parameters()),
            lr=lr, weight_decay=1e-5
        )

        # 预训练循环
        self.encoder.train()
        self.discriminator.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for batch_w1, batch_w2, batch_label in dataloader:
                batch_w1 = batch_w1.to(self.device)
                batch_w2 = batch_w2.to(self.device)

                # 编码
                z1 = self.encoder(batch_w1)
                z2 = self.encoder(batch_w2)

                # 判别
                preds = self.discriminator(z1, z2)

                # 分离正样本和无标签样本的预测
                pos_mask = (batch_label == 1.0).squeeze().to(self.device)
                non_pos_mask = (batch_label == 0.0).squeeze().to(self.device)

                pos_preds = preds[pos_mask] if pos_mask.sum() > 0 else torch.tensor([0.0], device=self.device)
                non_pos_preds = preds[non_pos_mask] if non_pos_mask.sum() > 0 else torch.tensor([0.0],
                                                                                                device=self.device)

                # 计算损失
                loss = self.tnc_loss(pos_preds, non_pos_preds)

                # 优化
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * batch_w1.shape[0]

            avg_loss = total_loss / len(dataset)
            if (epoch + 1) % 10 == 0:
                print(f"Pretrain Epoch [{epoch + 1}/{epochs}] | Avg Loss: {avg_loss:.4f}")

        return self.encoder


# -------------------------- 4. 数据集加载与分类流程 --------------------------
class TimeSeriesClsDataset(Dataset):
    def __init__(self, data, labels, window_size=50, stride=10, normalize=True):
        """
        构建时间序列分类数据集（滑动窗口采样）
        data: [num_samples, seq_len, input_dim]
        labels: [num_samples] 每个样本的类别标签
        window_size: 窗口长度
        stride: 滑动步长
        """
        self.window_size = window_size
        self.stride = stride
        self.windows = []
        self.window_labels = []

        # 数据标准化
        if normalize:
            scaler = StandardScaler()
            num_samples, seq_len, input_dim = data.shape
            data = data.reshape(-1, input_dim)
            data = scaler.fit_transform(data)
            data = data.reshape(num_samples, seq_len, input_dim)

        # 滑动窗口采样
        for i, (sample, label) in enumerate(zip(data, labels)):
            seq_len = sample.shape[0]
            num_windows = (seq_len - window_size) // stride + 1
            for j in range(num_windows):
                start = j * stride
                window = sample[start:start + window_size, :]
                self.windows.append(window)
                self.window_labels.append(label)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.windows[idx]), torch.LongTensor([self.window_labels[idx]])


def load_ucr_data(file_path, window_size=50, stride=10):
    """加载UCR单变量数据集并生成窗口样本"""
    data = np.loadtxt(file_path, delimiter=',')
    labels = data[:, 0].astype(int)
    # 标签归一化（0开始连续整数）
    unique_labels = np.unique(labels)
    label_map = {l: i for i, l in enumerate(unique_labels)}
    labels = np.array([label_map[l] for l in labels])
    # 重塑为[num_samples, seq_len, 1]
    seq_len = data.shape[1] - 1
    data = data[:, 1:].reshape(-1, seq_len, 1)
    # 构建窗口数据集
    dataset = TimeSeriesClsDataset(data, labels, window_size, stride)
    return dataset


def extract_representations(encoder, dataloader, device='cuda'):
    """用预训练编码器提取特征表示"""
    encoder.eval()
    representations = []
    labels = []
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device)
            z = encoder(batch_x)  # [batch, hidden_dim]
            representations.extend(z.cpu().numpy())
            labels.extend(batch_y.numpy().squeeze())
    return np.array(representations), np.array(labels)


# -------------------------- 5. 运行示例（UCR数据集） --------------------------
if __name__ == "__main__":
    # 超参数（遵循论文实验设置）
    WINDOW_SIZE = 50  # 窗口长度δ
    INPUT_DIM = 1  # 单变量=1，多变量设为特征数
    HIDDEN_DIM = 64  # 编码维度
    ENCODER_TYPE = 'rnn'  # 'rnn'（低频率）/'cnn'（高频率如ECG）
    W = 0.1  # PU学习权重（论文实验设为0.1）
    PRETRAIN_EPOCHS = 50  # 预训练轮数
    BATCH_SIZE = 32
    LR = 1e-3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 加载数据集（UCR FordA）
    print("Loading dataset...")
    train_dataset = load_ucr_data("FordA_TRAIN.txt", WINDOW_SIZE, stride=10)
    test_dataset = load_ucr_data("FordA_TEST.txt", WINDOW_SIZE, stride=10)

    # 构建数据加载器（预训练用全量数据，分类用分批加载）
    pretrain_data = [train_dataset.windows[i].numpy() for i in
                     range(len(train_dataset))]  # [num_windows, window_size, input_dim]
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 2. TNC无监督预训练
    print("\nStarting TNC pretraining...")
    tnc_pretrainer = TNC_Pretrainer(
        input_dim=INPUT_DIM,
        window_size=WINDOW_SIZE,
        hidden_dim=HIDDEN_DIM,
        encoder_type=ENCODER_TYPE,
        w=W
    )
    pretrained_encoder = tnc_pretrainer.pretrain(
        data=pretrain_data,
        window_size=WINDOW_SIZE,
        epochs=PRETRAIN_EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LR
    )

    # 3. 提取训练集和测试集的特征表示
    print("\nExtracting representations...")
    train_repr, train_labels = extract_representations(pretrained_encoder, train_loader, DEVICE)
    test_repr, test_labels = extract_representations(pretrained_encoder, test_loader, DEVICE)

    # 4. 训练线性分类器（论文用逻辑回归）
    print("\nTraining linear classifier...")
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(train_repr, train_labels)

    # 5. 评估分类性能
    train_pred = classifier.predict(train_repr)
    test_pred = classifier.predict(test_repr)

    train_acc = accuracy_score(train_labels, train_pred)
    test_acc = accuracy_score(test_labels, test_pred)

    # 计算AUPRC（适配不平衡数据集）
    train_auprc = average_precision_score(train_labels, classifier.predict_proba(train_repr)[:, 1], average='macro')
    test_auprc = average_precision_score(test_labels, classifier.predict_proba(test_repr)[:, 1], average='macro')

    print(f"\nTrain Accuracy: {train_acc * 100:.2f}% | Train AUPRC: {train_auprc:.4f}")
    print(f"Test Accuracy: {test_acc * 100:.2f}% | Test AUPRC: {test_auprc:.4f}")