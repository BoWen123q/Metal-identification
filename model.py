import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Dict, Tuple

def _as_complex(x: torch.Tensor) -> torch.Tensor:
    """x: (..., 2) -> complex"""
    return torch.view_as_complex(x.contiguous())

def _as_real(xc: torch.Tensor) -> torch.Tensor:
    """complex -> (..., 2) real/imag"""
    return torch.view_as_real(xc)

def _make_sinusoid_pos_embed(n: int, d: int, device=None) -> torch.Tensor:
    """(1, n, d)"""
    pe = torch.zeros(n, d, device=device)
    position = torch.arange(0, n, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d, 2, device=device).float() * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)

class PatchEmbed1D(nn.Module):
    """
    将输入时间序列 S ∈ R^{B,C,L} 切成 M 个 patch，并映射到 d_model
    （你文中“输入映射层将原始时间序列划分为切片并完成维度适配” :contentReference[oaicite:2]{index=2}）
    """
    def __init__(self, in_chans: int, d_model: int, patch_size: int, norm: bool = True):
        super().__init__()
        self.in_chans = in_chans
        self.d_model = d_model
        self.patch_size = patch_size
        # Conv1d 做 patchify：kernel = stride = patch_size
        self.proj = nn.Conv1d(in_chans, d_model, kernel_size=patch_size, stride=patch_size, bias=True)
        self.norm = nn.LayerNorm(d_model) if norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, L)
        return tokens: (B, M, d_model)
        """
        t = self.proj(x)              # (B, d_model, M)
        t = t.transpose(1, 2)         # (B, M, d_model)
        t = self.norm(t)
        return t

class AFRB(nn.Module):
    """
    AFRB：FFT -> 自适应阈值掩码高频 -> 频域重构 -> iFFT 回时域
    """
    def __init__(
        self,
        channels: int,
        # 频率分界：只在 >= hf_start 的频点上做“高频掩蔽与重构”
        hf_start_ratio: float = 0.25,
        # 阈值强度（可学习）
        init_thresh: float = 0.5,
        # 频域重构网络宽度
        hidden: int = 64,
    ):
        super().__init__()
        self.channels = channels
        self.hf_start_ratio = hf_start_ratio

        # 每个通道一个可学习阈值系数（你论文说“可学习阈值”，这里做成 per-channel）
        self.thresh = nn.Parameter(torch.full((channels,), float(init_thresh)))

        # 频域重构器：输入(实部/虚部)2C -> 输出(实部/虚部)2C
        # 用 1x1 Conv 在“频点维度”上逐点变换：更贴近“频谱重构”
        self.recon = nn.Sequential(
            nn.Conv1d(2 * channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, 2 * channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        x: (B, C, L)
        return:
          x_rec: (B, C, L)  重构后的时域序列（可与原序列 residual 融合）
          aux: dict 包含 mask 与频域重构损失所需的中间量
        """
        B, C, L = x.shape
        # rFFT: (B, C, F) where F = L//2+1
        X = torch.fft.rfft(x, dim=-1)                      # complex
        Fbins = X.shape[-1]

        # magnitude: (B,C,F)
        mag = torch.abs(X)

        # 高频起点
        hf_start = int(self.hf_start_ratio * Fbins)
        hf_start = max(1, min(hf_start, Fbins - 1))

        # 自适应阈值：thr_c * mean(mag_hf)
        mag_hf = mag[:, :, hf_start:]
        mean_hf = mag_hf.mean(dim=-1, keepdim=True)        # (B,C,1)
        thr = self.thresh.view(1, C, 1) * mean_hf          # (B,C,1)

        # mask：只在高频段中，mag > thr 的频点置为 1（被掩蔽/需要重构）
        mask_hf = (mag_hf > thr).to(x.dtype)               # (B,C,F-hf_start)
        mask = torch.zeros_like(mag, dtype=x.dtype)        # (B,C,F)
        mask[:, :, hf_start:] = mask_hf

        # 观测频谱：把 mask=1 的频点“抹掉”
        X_obs = X * (1.0 - mask)

        # 频域重构：对 X_obs 做一个逐频点的小网络预测 X_hat
        X_obs_ri = _as_real(X_obs)                         # (B,C,F,2)
        X_obs_ri = X_obs_ri.permute(0, 1, 3, 2).reshape(B, 2*C, Fbins)  # (B,2C,F)
        X_hat_ri = self.recon(X_obs_ri)                    # (B,2C,F)
        X_hat_ri = X_hat_ri.reshape(B, C, 2, Fbins).permute(0, 1, 3, 2).contiguous()  # (B,C,F,2)
        X_hat = _as_complex(X_hat_ri)                      # (B,C,F) complex

        # 只用重构值去填被 mask 的点，其余点仍用观测值
        X_rec = X_obs + X_hat * mask

        # iFFT 回时域
        x_rec = torch.fft.irfft(X_rec, n=L, dim=-1)        # (B,C,L)

        aux = {
            "X": X.detach(),          # 原始频谱（用于计算重构损失）
            "X_rec": X_rec,           # 重构频谱
            "mask": mask,             # 哪些频点被掩蔽
            "hf_start": torch.tensor(hf_start, device=x.device),
        }
        return x_rec, aux

def freq_recon_loss(X: torch.Tensor, X_rec: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    频域重构损失：只在 mask=1 的频点上算 (MSE of real/imag)
    """
    # (B,C,F,2)
    X_ri = _as_real(X)
    Xr_ri = _as_real(X_rec)
    mask2 = mask.unsqueeze(-1)  # broadcast to (...,2)

    num = mask2.sum().clamp_min(1.0)
    return ((Xr_ri - X_ri) ** 2 * mask2).sum() / (num + eps)


class HaarDWT1D(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        if T % 2 == 1:
            x = x[:, :-1, :]  # drop last
            T = T - 1
        x0 = x[:, 0::2, :]
        x1 = x[:, 1::2, :]
        # Haar filters
        a = (x0 + x1) / math.sqrt(2.0)
        d = (x0 - x1) / math.sqrt(2.0)
        return a, d



class KANLinear(nn.Module):
    """
    论文里“KAN 分类层/编码器融合 KAN” :contentReference[oaicite:4]{index=4}
    这里给一个“可训练的分段线性样条(1D)基函数 + 线性混合”的轻量 KAN 近似实现。

    注意：真正 KAN 的实现更复杂（B-spline/网格/正则等），
    但这个版本足够作为“可运行复现骨架”，并且接口清晰，后续你可替换成更严格的 KAN。
    """
    def __init__(self, in_features: int, out_features: int, grid_size: int = 16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size

        # 线性主干
        self.linear = nn.Linear(in_features, out_features, bias=True)

        # 样条：对每个输入维度做 (grid_size) 个控制点，然后线性组合到 out
        # coeff: (out, in, grid)
        self.coeff = nn.Parameter(torch.zeros(out_features, in_features, grid_size))
        # 网格范围默认 [-1, 1]，输入会 tanh 到这个范围
        grid = torch.linspace(-1.0, 1.0, grid_size)
        self.register_buffer("grid", grid)

        nn.init.normal_(self.coeff, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (..., in_features)
        """
        y = self.linear(x)

        # spline part
        x_ = torch.tanh(x)  # clamp into [-1,1]
        # 找到每个值落在哪两个 grid 点之间，做线性插值
        # idx in [0, grid_size-2]
        g = self.grid
        # ( ..., in )
        idx = torch.bucketize(x_.detach(), g) - 1
        idx = idx.clamp(0, self.grid_size - 2)

        g0 = g[idx]
        g1 = g[idx + 1]
        w = (x_ - g0) / (g1 - g0 + 1e-8)  # (..., in)

        # 取 coeff[..., idx] 和 coeff[..., idx+1]
        # 我们用 gather 实现：先把 coeff 变成 (in, out, grid) 便于对 in 维 gather
        coeff = self.coeff.permute(1, 0, 2)  # (in, out, grid)
        # idx: (..., in) -> (..., in, 1) -> expand (..., in, out)
        idx_e = idx.unsqueeze(-1).unsqueeze(-1)  # (..., in, 1, 1)
        idx_e = idx_e.expand(*idx.shape, self.out_features, 1)  # (..., in, out, 1)
        idx1_e = (idx + 1).unsqueeze(-1).unsqueeze(-1).expand(*idx.shape, self.out_features, 1)

        # gather along grid dim
        c0 = torch.gather(coeff.unsqueeze(0).expand(idx.shape[0], -1, -1, -1),  # (B,in,out,grid)
                          dim=3, index=idx_e).squeeze(-1)  # (B,in,out)
        c1 = torch.gather(coeff.unsqueeze(0).expand(idx.shape[0], -1, -1, -1),
                          dim=3, index=idx1_e).squeeze(-1)

        # w: (B,in) -> (B,in,1)
        w_ = w.unsqueeze(-1)
        spline_val = (1 - w_) * c0 + w_ * c1  # (B,in,out)
        # sum over in
        spline_val = spline_val.sum(dim=1)    # (B,out)

        return y + spline_val


class ChannelSelfAttention(nn.Module):
    """
    通道级自注意力：把 (B,T,D) reshape 成 (B,T,H,dh)，在“通道组/头”维做 attention 的一种近似。
    """
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,T,D)
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.dh).permute(2, 0, 3, 1, 4)  # (3,B,H,T,dh)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B,H,T,dh)

        # attention over "T" (token) ——严格来说这是 token attention；
        # 若你论文中通道 attention 的数学定义不同，你可在这里改成对“channel维/patch内通道”做注意力。
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)  # (B,H,T,T)
        att = F.softmax(att, dim=-1)
        att = self.drop(att)
        y = att @ v  # (B,H,T,dh)
        y = y.transpose(1, 2).reshape(B, T, D)
        return self.proj(y)


class WKTB(nn.Module):
    """
    Wav-KAN Transformer 编码器块：Wavelet + KAN FFN + Attention
    """
    def __init__(self, d_model: int, n_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = ChannelSelfAttention(d_model, n_heads=n_heads, dropout=dropout)

        self.dwt = HaarDWT1D()
        self.wave_proj = nn.Linear(2 * d_model, d_model)  # concat(approx,detail) -> d_model

        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        # 用 KANLinear 替代标准 FFN（一个简化做法：KAN -> GELU -> Linear）
        self.kan1 = KANLinear(d_model, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,T,D)
        # Attention
        x = x + self.drop(self.attn(self.norm1(x)))

        # Wavelet feature augmentation (multi-scale)
        a, d = self.dwt(x)  # (B,T/2,D) each
        # upsample back to T (nearest) so we can fuse token-wise
        a_up = F.interpolate(a.transpose(1, 2), size=x.shape[1], mode="nearest").transpose(1, 2)
        d_up = F.interpolate(d.transpose(1, 2), size=x.shape[1], mode="nearest").transpose(1, 2)
        x_w = self.wave_proj(torch.cat([a_up, d_up], dim=-1))

        # KAN-FFN
        h = self.norm2(x + x_w)
        h = self.kan1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return x + h

class SamePadConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, groups=1):
        super().__init__()
        self.receptive_field = (kernel_size - 1) * dilation + 1
        padding = self.receptive_field // 2
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups
        )
        self.remove = 1 if self.receptive_field % 2 == 0 else 0

    def forward(self, x):
        out = self.conv(x)
        if self.remove > 0:
            out = out[:, :, : -self.remove]
        return out

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, final=False):
        super().__init__()
        self.conv1 = SamePadConv(in_channels, out_channels, kernel_size, dilation=dilation)
        self.conv2 = SamePadConv(out_channels, out_channels, kernel_size, dilation=dilation)
        self.projector = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels or final else None

    def forward(self, x):
        residual = x if self.projector is None else self.projector(x)
        x = F.gelu(x)
        x = self.conv1(x)
        x = F.gelu(x)
        x = self.conv2(x)
        return x + residual

class DilatedConvEncoder(nn.Module):
    def __init__(self, in_channels, channels, kernel_size):
        super().__init__()
        self.net = nn.Sequential(*[
            ConvBlock(
                channels[i - 1] if i > 0 else in_channels,
                channels[i],
                kernel_size=kernel_size,
                dilation=2 ** i,
                final=(i == len(channels) - 1)
            )
            for i in range(len(channels))
        ])

    def forward(self, x):
        return self.net(x)

class DilatedConvEncoder_all_repr(nn.Module):
    def __init__(self, in_channels, channels, kernel_size):
        super().__init__()
        self.net = nn.ModuleList([
            ConvBlock(
                channels[i - 1] if i > 0 else in_channels,
                channels[i],
                kernel_size=kernel_size,
                dilation=2 ** i,
                final=(i == len(channels) - 1)
            )
            for i in range(len(channels))
        ])

    def forward(self, x):
        out = []
        out.append(x)
        for n in self.net:
            x = n(x)
            out.append(x)
        return x, out

def generate_continuous_mask(B, T, n=5, l=0.1):
    res = torch.full((B, T), True, dtype=torch.bool)
    if isinstance(n, float):
        n = int(n * T)
    n = max(min(n, T // 2), 1)

    if isinstance(l, float):
        l = int(l * T)
    l = max(l, 1)

    for i in range(B):
        for _ in range(n):
            t = np.random.randint(T - l + 1)
            res[i, t:t + l] = False
    return res

def generate_binomial_mask(B, T, p=0.5):
    return torch.from_numpy(np.random.binomial(1, p, size=(B, T))).to(torch.bool)

class TSEncoder(nn.Module):
    def __init__(self, input_dims, output_dims, hidden_dims=64, depth=10, mask_mode='binomial'):
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.hidden_dims = hidden_dims
        self.mask_mode = mask_mode
        self.input_fc = nn.Linear(input_dims, hidden_dims)
        self.feature_extractor = DilatedConvEncoder(
            hidden_dims,
            [hidden_dims] * depth + [output_dims],
            kernel_size=3
        )
        self.repr_dropout = nn.Dropout(p=0.1)

    def forward(self, x, mask=None):  # x: B x T x input_dims
        nan_mask = ~x.isnan().any(axis=-1)
        x[~nan_mask] = 0
        x = self.input_fc(x)  # B x T x Ch

        # generate & apply mask
        if mask is None:
            if self.training:
                mask = self.mask_mode
            else:
                mask = 'all_true'

        if mask == 'binomial':
            mask = generate_binomial_mask(x.size(0), x.size(1)).to(x.device)
        elif mask == 'continuous':
            mask = generate_continuous_mask(x.size(0), x.size(1)).to(x.device)
        elif mask == 'all_true':
            mask = x.new_full((x.size(0), x.size(1)), True, dtype=torch.bool)
        elif mask == 'all_false':
            mask = x.new_full((x.size(0), x.size(1)), False, dtype=torch.bool)
        elif mask == 'mask_last':
            mask = x.new_full((x.size(0), x.size(1)), True, dtype=torch.bool)
            mask[:, -1] = False

        mask &= nan_mask
        x[~mask] = 0

        # conv encoder
        x = x.transpose(1, 2)  # B x Ch x T
        x = self.repr_dropout(self.feature_extractor(x))  # B x Co x T
        x = x.transpose(1, 2)  # B x T x Co

        return x

class TSEncoder_all_repr(nn.Module):
    def __init__(self, input_dims, output_dims, hidden_dims=64, depth=10, mask_mode='binomial'):
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.hidden_dims = hidden_dims
        self.mask_mode = mask_mode
        self.input_fc = nn.Linear(input_dims, hidden_dims)
        self.feature_extractor = DilatedConvEncoder_all_repr(
            hidden_dims,
            [hidden_dims] * depth + [output_dims],
            kernel_size=3
        )
        self.repr_dropout = nn.Dropout(p=0.1)

    def forward(self, x, mask=None):  # x: B x T x input_dims
        nan_mask = ~x.isnan().any(axis=-1)
        x[~nan_mask] = 0
        x = self.input_fc(x)  # B x T x Ch

        # generate & apply mask
        if mask is None:
            if self.training:
                mask = self.mask_mode
            else:
                mask = 'all_true'

        if mask == 'binomial':
            mask = generate_binomial_mask(x.size(0), x.size(1)).to(x.device)
        elif mask == 'continuous':
            mask = generate_continuous_mask(x.size(0), x.size(1)).to(x.device)
        elif mask == 'all_true':
            mask = x.new_full((x.size(0), x.size(1)), True, dtype=torch.bool)
        elif mask == 'all_false':
            mask = x.new_full((x.size(0), x.size(1)), False, dtype=torch.bool)
        elif mask == 'mask_last':
            mask = x.new_full((x.size(0), x.size(1)), True, dtype=torch.bool)
            mask[:, -1] = False

        mask &= nan_mask
        x[~mask] = 0

        # conv encoder
        x = x.transpose(1, 2)  # B x Ch x T
        x, outs = self.feature_extractor(x)
        # print(x.shape)
        # for o in outs:
        #    print(o.shape)
        # print('haha')
        # fadsfads
        x = self.repr_dropout(x)  # B x Co x T
        x = x.transpose(1, 2)  # B x T x Co

        return x, outs

class TSEncoderClassifier(nn.Module):
    def __init__(self, input_dims, num_classes, output_dims=128, hidden_dims=64, depth=10):
        super().__init__()
        self.encoder = TSEncoder(input_dims, output_dims, hidden_dims, depth)
        self.classifier = nn.Linear(output_dims, num_classes)

    def forward(self, x, mask=None):
        # x: [B, C, T]
        x = x.transpose(1, 2)  # -> [B, T, C]
        x = self.encoder(x, mask)  # -> [B, T, output_dims]
        x = x.mean(dim=1)  # 时间维度平均池化 -> [B, output_dims]
        logits = self.classifier(x)  # -> [B, num_classes]
        return logits, x  # 返回 logits 和表征用于保存
