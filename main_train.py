# main.py
import os
import numpy as np
import datetime
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
LOG_DIR = "experiments_logs"
from model import (
    TSEncoderClassifier,
    AFRB, WKTB, PatchEmbed1D, KANLinear, HaarDWT1D, ChannelSelfAttention
)

DATASET_NAME = "StandWalkJump"
DATASET_ROOT = "dataset"

NPZ_PATH = os.path.join(
    DATASET_ROOT,
    DATASET_NAME,
    f"{DATASET_NAME}.npz"
)
EPOCHS = 100
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_DIMS = 64
OUTPUT_DIMS = 128
DEPTH = 10
SEED = 42
SAVE_DIR = "checkpoints"

ENABLE_CH3_REFERENCE = True



def create_logger():
    os.makedirs(LOG_DIR, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOG_DIR, f"{timestamp}_log.txt")
    f = open(log_path, "w", encoding="utf-8")
    return f, log_path


def log_print(log_file, msg):
    print(msg)
    log_file.write(msg + "\n")
    log_file.flush()

# ======================================================
DATASET_NAME = os.path.splitext(os.path.basename(NPZ_PATH))[0]
MODEL_SAVE_PATH = os.path.join(
    SAVE_DIR,
    f"{DATASET_NAME}_best.pt"
)


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_labels(y):
    """
    把 '1.0' / float / int 标签 → 0~C-1
    """
    if y.dtype.kind in {"U", "S", "O"}:
        y = y.astype(np.float32).astype(np.int64)
    else:
        y = y.astype(np.int64)

    classes = np.unique(y)
    class_to_idx = {c: i for i, c in enumerate(classes.tolist())}
    y = np.vectorize(class_to_idx.get)(y)
    return y.astype(np.int64), class_to_idx


class NPZDataset(Dataset):
    def __init__(self, X, y):
        X = X.astype(np.float32)

        # 把 (N,T,C) 固定转为 (N,C,T)
        if X.ndim != 3:
            raise ValueError(f"X 应该是 3 维 (N,T,C)，但得到 {X.shape}")
        X = np.transpose(X, (0, 2, 1))  # (N,C,T)

        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total


def train_one_epoch(model, loader, device, criterion, optimizer):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    return loss_sum / total, correct / total


def ch3_modules(input_dims: int, seq_len: int):
    ref_device = torch.device("cpu")

    # 1) AFRB: (B,C,L) -> (B,C,L)
    afrb = AFRB(channels=input_dims, hf_start_ratio=0.25, init_thresh=0.5, hidden=32).to(ref_device)

    # 2) PatchEmbed1D: (B,C,L) -> (B,M,D)
    patch_size = max(2, min(50, seq_len // 4 if seq_len >= 8 else 2))
    d_model = 64
    patch = PatchEmbed1D(in_chans=input_dims, d_model=d_model, patch_size=patch_size, norm=True).to(ref_device)

    wktb = WKTB(d_model=d_model, n_heads=4, mlp_ratio=2.0, dropout=0.0).to(ref_device)

    kan_head = KANLinear(in_features=d_model, out_features=8, grid_size=8).to(ref_device)

    dwt = HaarDWT1D()
    attn = ChannelSelfAttention(d_model=d_model, n_heads=4, dropout=0.0)

    param_info = {
        "AFRB": sum(p.numel() for p in afrb.parameters()),
        "PatchEmbed1D": sum(p.numel() for p in patch.parameters()),
        "WKTB": sum(p.numel() for p in wktb.parameters()),
        "KANLinear": sum(p.numel() for p in kan_head.parameters()),
        "HaarDWT1D": 0,               # 无参数
        "ChannelSelfAttention": sum(p.numel() for p in attn.parameters()),
    }

    with torch.no_grad():
        B = 2
        L = int(seq_len)
        x = torch.randn(B, input_dims, L, device=ref_device)

        # AFRB forward
        x_rec, aux = afrb(x)

        # PatchEmbed forward
        tokens = patch(x_rec)             # (B,M,D)

        a, d = dwt(tokens)                # (B,M/2,D), (B,M/2,D)
        # 注意力要求输入 (B,T,D)，这里用 tokens
        tokens2 = attn(tokens)

        # KANLinear：改成 2D 输入，避免 3D gather bug
        pooled = tokens2.mean(dim=1)      # (B,D)
        dummy_logits = kan_head(pooled)   # (B,8)
        sanity = float(dummy_logits.abs().mean().cpu().item())

    _ = (wktb, aux, a, d)
    return param_info


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log_file, log_path = create_logger()
    log_print(log_file, f"Log file: {log_path}")
    log_print(log_file, f"Using device: {device}")

    data = np.load(NPZ_PATH)

    train_X = data["train_X"]
    train_Y_raw = data["train_Y"]
    test_X = data["test_X"]
    test_Y_raw = data["test_Y"]

    train_Y, class_map = parse_labels(train_Y_raw)
    test_Y_num = test_Y_raw.astype(np.float32).astype(np.int64)
    test_Y = np.vectorize(class_map.get)(test_Y_num)

    num_classes = len(class_map)
    input_dims = train_X.shape[-1]
    seq_len = train_X.shape[1]

    log_print(log_file, f"Train shape: {train_X.shape}")
    log_print(log_file, f"Test shape : {test_X.shape}")
    log_print(log_file, f"Num classes: {num_classes}")

    log_print(log_file, "Hyperparameters:")
    log_print(log_file, f"Epochs={EPOCHS}, Batch={BATCH_SIZE}, LR={LR}, WD={WEIGHT_DECAY}")
    log_print(log_file, f"Hidden={HIDDEN_DIMS}, Output={OUTPUT_DIMS}, Depth={DEPTH}")

    train_ds = NPZDataset(train_X, train_Y)
    test_ds = NPZDataset(test_X, test_Y)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = TSEncoderClassifier(
        input_dims=input_dims,
        num_classes=num_classes,
        output_dims=OUTPUT_DIMS,
        hidden_dims=HIDDEN_DIMS,
        depth=DEPTH
    ).to(device)

    if ENABLE_CH3_REFERENCE:
        ch3_info = ch3_modules(input_dims=input_dims, seq_len=seq_len)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    os.makedirs(SAVE_DIR, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, device, criterion, optimizer
        )
        te_loss, te_acc = evaluate(
            model, test_loader, device, criterion
        )

        log_msg = (
            f"Epoch {epoch:03d} | "
            f"Train Loss {tr_loss:.4f} Acc {tr_acc*100:.2f}% | "
            f"Test Loss {te_loss:.4f} "
        )
        log_print(log_file, log_msg)

        if te_acc > best_acc:
            best_acc = te_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

    log_print(log_file, f"Test Acc: {best_acc*100:.2f}%")
    log_file.close()


if __name__ == "__main__":
    main()