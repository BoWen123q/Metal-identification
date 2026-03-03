import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import RidgeClassifierCV, LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# -------------------------- 1. 随机卷积核生成（论文3.1节） --------------------------
def generate_random_kernels(input_dim, num_kernels=10000):
    """
    生成大量随机卷积核，所有参数随机化
    input_dim: 输入特征维度（单变量=1，多变量=特征数）
    num_kernels: 随机核数量（论文默认10000）
    return: kernels列表，每个元素为(dilation, padding, weight, bias, length)
    """
    kernels = []
    for _ in range(num_kernels):
        # 1. 核长度：随机选择7/9/11（等概率）
        length = np.random.choice([7, 9, 11])

        # 2. 权重：正态分布采样后均值中心化
        weight = np.random.normal(0, 1, (input_dim, length))
        weight = weight - np.mean(weight, axis=1, keepdims=True)  # 按特征维度中心化
        weight = torch.FloatTensor(weight).unsqueeze(0)  # [1, input_dim, length]

        # 3. 偏置：均匀分布U(-1,1)
        bias = np.random.uniform(-1, 1)
        bias = torch.FloatTensor([bias])

        # 4. 膨胀率：指数采样d= floor(2^x)，x~U(0, A)，A=log2((l_input-1)/(length-1))
        # 这里简化为动态计算（适配任意序列长度）
        max_dilation = 1
        kernels.append((max_dilation, 0, weight, bias, length))  # 后续动态调整膨胀率和填充

    return kernels


# -------------------------- 2. ROCKET特征变换（论文3.2节） --------------------------
def rocket_transform(x, kernels, device='cuda'):
    """
    对时间序列进行随机卷积变换，提取max和ppv特征
    x: 输入张量 [batch_size, seq_len, input_dim]
    kernels: 随机核列表
    return: 变换后的特征 [batch_size, 2*num_kernels]
    """
    batch_size, seq_len, input_dim = x.shape
    num_kernels = len(kernels)
    features = torch.zeros(batch_size, 2 * num_kernels, device=device)

    x = x.permute(0, 2, 1)  # [batch_size, input_dim, seq_len]（适配Conv1d输入格式）

    for i, (dilation, _, weight, bias, length) in enumerate(kernels):
        # 动态调整膨胀率（确保有效长度不超过序列长度）
        max_possible_dilation = (seq_len - 1) // (length - 1) if length > 1 else 1
        dilation = np.random.randint(1, max_possible_dilation + 1)

        # 动态调整填充：50%概率使用填充（使核中心对齐所有时间点）
        if np.random.random() > 0.5:
            padding = ((length - 1) * dilation) // 2
        else:
            padding = 0

        # 1D卷积（stride=1）
        weight = weight.to(device)
        bias = bias.to(device)
        conv_out = F.conv1d(
            x, weight, bias=bias, dilation=dilation, padding=padding
        )  # [batch_size, 1, out_len]

        # 提取两个特征：max（全局最大池化）和ppv（正样本比例）
        conv_out = conv_out.squeeze(1)  # [batch_size, out_len]
        max_val = torch.max(conv_out, dim=1)[0]  # [batch_size]
        ppv = torch.mean((conv_out > 0).float(), dim=1)  # [batch_size]

        # 存入特征矩阵
        features[:, 2 * i] = max_val
        features[:, 2 * i + 1] = ppv

    return features.cpu().numpy()


# -------------------------- 3. ROCKET分类模型（论文3.3节） --------------------------
class ROCKETClassifier:
    def __init__(self, input_dim, num_kernels=10000, device='cuda'):
        self.input_dim = input_dim
        self.num_kernels = num_kernels
        self.device = device
        # 生成随机核
        self.kernels = generate_random_kernels(input_dim, num_kernels)
        # 分类器（小数据集用RidgeCV，大数据集用LogisticRegression）
        self.classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10), scoring='accuracy')

    def fit(self, train_loader):
        """训练：先变换特征，再训练线性分类器"""
        # 批量变换训练集特征
        train_features = []
        train_labels = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_features = rocket_transform(batch_x, self.kernels, self.device)
            train_features.append(batch_features)
            train_labels.append(batch_y.numpy())

        train_features = np.concatenate(train_features, axis=0)
        train_labels = np.concatenate(train_labels, axis=0)

        # 训练分类器
        self.classifier.fit(train_features, train_labels)
        return self

    def predict(self, test_loader):
        """预测：变换测试集特征，用训练好的分类器预测"""
        test_features = []
        test_labels = []
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(self.device)
            batch_features = rocket_transform(batch_x, self.kernels, self.device)
            test_features.append(batch_features)
            test_labels.append(batch_y.numpy())

        test_features = np.concatenate(test_features, axis=0)
        test_labels = np.concatenate(test_labels, axis=0)

        # 预测并计算准确率
        y_pred = self.classifier.predict(test_features)
        acc = accuracy_score(test_labels, y_pred)
        return acc, y_pred


# -------------------------- 4. 数据集加载（适配UCR数据集） --------------------------
class UCRDataset(Dataset):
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


def load_ucr_data(file_path):
    """
    加载UCR单变量数据集（格式：标签,时间序列点1,点2,...）
    return: data [num_samples, seq_len, 1], labels [num_samples]
    """
    data = np.loadtxt(file_path, delimiter=',')
    labels = data[:, 0].astype(int)
    # 统一标签为0开始的连续整数
    unique_labels = np.unique(labels)
    label_map = {l: i for i, l in enumerate(unique_labels)}
    labels = np.array([label_map[l] for l in labels])
    # reshape为[num_samples, seq_len, 1]
    seq_len = data.shape[1] - 1
    data = data[:, 1:].reshape(-1, seq_len, 1)
    return data, labels


# -------------------------- 5. 运行示例（UCR数据集） --------------------------
if __name__ == "__main__":
    # 超参数（严格遵循论文默认设置）
    INPUT_DIM = 1  # 单变量=1，多变量设为特征数
    NUM_KERNELS = 10000  # 论文默认10000个随机核
    BATCH_SIZE = 64  # 批量处理（不影响精度，仅提升速度）
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 加载UCR数据集（替换为你的数据集路径）
    # 示例：FordA数据集（UCR经典数据集）
    train_data, train_labels = load_ucr_data("FordA_TRAIN.txt")
    test_data, test_labels = load_ucr_data("FordA_TEST.txt")

    # 2. 构建数据集和数据加载器
    train_dataset = UCRDataset(train_data, train_labels)
    test_dataset = UCRDataset(test_data, test_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)  # 无需shuffle（随机核已保证随机性）
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3. 初始化ROCKET分类器
    rocket = ROCKETClassifier(
        input_dim=INPUT_DIM,
        num_kernels=NUM_KERNELS,
        device=DEVICE
    )

    # 4. 训练（特征变换+分类器训练）
    print("Start training ROCKET...")
    rocket.fit(train_loader)

    # 5. 测试并评估
    test_acc, y_pred = rocket.predict(test_loader)
    print(f"\nTest Accuracy: {test_acc * 100:.2f}%")