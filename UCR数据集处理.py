import os
import numpy as np
import pandas as pd

# ===================== 配置区（按需修改） =====================
TIME_LENGTH = 1024          # 目标序列长度
LABEL_COL = 0              # label 所在列：0 表示第一列；-1 表示最后一列
TRAIN_FILE = "TRAIN.tsv"
TEST_FILE = "TEST.tsv"
# =============================================================


def read_tsv(path: str) -> pd.DataFrame:
    """读取 TSV（无表头）"""
    return pd.read_csv(path, sep="\t", header=None)


def load_xy_from_tsv(path: str, label_col: int, time_length: int):
    """
    从 TSV 中读取 X/Y，并将 X padding/truncation 到固定长度。
    返回：
      X: float32 (N, time_length)
      y_raw: 原始标签（保持原样，可能是不连续/非0起）
    """
    df = read_tsv(path)

    # 取标签
    y_raw = df.iloc[:, label_col].to_numpy()

    # 取特征（去掉标签列）
    x = df.drop(df.columns[label_col], axis=1).to_numpy(dtype=np.float32)

    n_samples, n_features = x.shape

    # padding / truncation -> 固定长度
    X = np.zeros((n_samples, time_length), dtype=np.float32)
    if n_features >= time_length:
        X[:] = x[:, :time_length]
    else:
        X[:, :n_features] = x

    return X, y_raw


def make_label_mapping(train_y_raw):
    """
    用训练集标签生成映射：原始label -> 连续0..C-1
    返回：
      label2id: dict
      uniq_labels: list（按排序后的唯一标签）
    """
    uniq_labels = np.unique(train_y_raw)
    uniq_labels = sorted(uniq_labels.tolist())
    label2id = {lab: i for i, lab in enumerate(uniq_labels)}
    return label2id, uniq_labels


def remap_labels(y_raw, label2id):
    """
    将原始标签 remap 为 0..C-1。
    如果遇到训练集没见过的标签，返回 -1 并在外面报错。
    """
    y = np.array([label2id.get(lab, -1) for lab in y_raw], dtype=np.int64)
    return y


def save_label_mapping_txt(path: str, uniq_labels, label2id):
    """保存 label_mapping.txt：原始label,new_id"""
    with open(path, "w", encoding="utf-8") as f:
        for lab in uniq_labels:
            f.write(f"{lab},{label2id[lab]}\n")


def convert_one_dataset(dataset_dir: str, output_base_dir: str):
    """
    转换单个数据集目录：
      dataset_dir/TRAIN.tsv
      dataset_dir/TEST.tsv
    输出到：
      output_base_dir/dataset_name/train_data.npz
      output_base_dir/dataset_name/test_data.npz
      output_base_dir/dataset_name/label_mapping.txt
    """
    train_path = os.path.join(dataset_dir, TRAIN_FILE)
    test_path = os.path.join(dataset_dir, TEST_FILE)

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"找不到: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"找不到: {test_path}")

    # 读取并对齐长度
    X_train, y_train_raw = load_xy_from_tsv(train_path, LABEL_COL, TIME_LENGTH)
    X_test, y_test_raw = load_xy_from_tsv(test_path, LABEL_COL, TIME_LENGTH)

    # 生成映射（只用训练集标签定义类别）
    label2id, uniq_labels = make_label_mapping(y_train_raw)

    # remap
    y_train = remap_labels(y_train_raw, label2id)
    y_test = remap_labels(y_test_raw, label2id)

    # 检查 test 是否含训练集中没有的标签
    if (y_test < 0).any():
        bad = np.unique(y_test_raw[y_test < 0])
        raise ValueError(f"TEST 中存在 TRAIN 未出现的标签: {bad}")

    # 输出目录
    dataset_name = os.path.basename(os.path.normpath(dataset_dir))
    out_dir = os.path.join(output_base_dir, dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    # 保存 npz（keys 必须是 original / labels）
    np.savez_compressed(
        os.path.join(out_dir, "train_data.npz"),
        original=X_train,
        labels=y_train
    )
    np.savez_compressed(
        os.path.join(out_dir, "test_data.npz"),
        original=X_test,
        labels=y_test
    )

    # 保存 mapping
    save_label_mapping_txt(
        os.path.join(out_dir, "label_mapping.txt"),
        uniq_labels,
        label2id
    )

    # 打印确认（很重要）
    print("=" * 60)
    print(f"[OK] Dataset: {dataset_name}")
    print(f"Train original shape: {X_train.shape}, labels range: [{y_train.min()}, {y_train.max()}], classes={len(uniq_labels)}")
    print(f"Test  original shape: {X_test.shape},  labels range: [{y_test.min()}, {y_test.max()}]")
    print(f"Saved to: {out_dir}")


def batch_convert(base_dir: str, output_base_dir: str):
    """遍历 base_dir 下每个子文件夹（每个子文件夹一个数据集）"""
    for name in os.listdir(base_dir):
        full_dir = os.path.join(base_dir, name)
        if os.path.isdir(full_dir):
            convert_one_dataset(full_dir, output_base_dir)


if __name__ == "__main__":
    # 你的路径（按需修改）
    base_dir = r"C:\Users\admin\Desktop\数据集补充\数据集补充"
    output_base_dir = r"C:\Users\admin\Desktop\数据集补充\新"

    batch_convert(base_dir, output_base_dir)
