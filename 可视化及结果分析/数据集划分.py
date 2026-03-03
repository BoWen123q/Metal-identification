import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# 定义基础路径
base_dir = r'C:\Users\25228\Desktop\data_raw'

# 参数设置
labels = [0, 1, 2, 3, 4, 5]  # 标签列表
file_pattern = os.path.join(base_dir, 'output{}.csv')  # 文件路径模式，{}将被标签替换
train_dir = os.path.join(base_dir, 'train')  # 训练集文件夹路径
test_dir = os.path.join(base_dir, 'test')  # 测试集文件夹路径
train_size = 800  # 每个标签的训练集大小
test_size = 200  # 每个标签的测试集大小
random_state = 42  # 随机种子

# 创建 train 和 test 文件夹
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# 创建每个标签的子文件夹
for label in labels:
    os.makedirs(os.path.join(train_dir, str(label)), exist_ok=True)
    os.makedirs(os.path.join(test_dir, str(label)), exist_ok=True)

# 设置随机种子以确保可重复性
np.random.seed(random_state)


# 保存数据到文件夹的函数
def save_to_folder(data, folder, label):
    for i, row in data.iterrows():
        file_path = os.path.join(folder, str(label), f'sample_{i}.csv')
        row.to_frame().T.to_csv(file_path, index=False, header=False)


# 处理每个标签的数据
for label in labels:
    # 读取CSV文件
    file_path = file_pattern.format(label)
    df = pd.read_csv(file_path, header=None)

    # 划分训练集和测试集
    train_data, test_data = train_test_split(df, train_size=train_size, test_size=test_size, random_state=random_state)

    # 保存训练集和测试集
    save_to_folder(train_data, train_dir, label)
    save_to_folder(test_data, test_dir, label)

print("数据已成功划分并保存到对应的文件夹中！")
