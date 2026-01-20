# rope_attention.py
import math
import torch
import torch.nn as nn
from typing import Optional


def build_temporal_positions(
    audio_len: int,
    video_len: int,
    eta_a: float,
    eta_v: float,
    use_frame_rate: bool = False,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
):
    """
    Build τ(n) for concatenated sequence: [CLS] + audio + video (default order).
    - τ_video(n) = n
    - τ_audio(n) = n * (η_v / η_a)

    Returns:
        tau_idx : (T,) float tensor
    """
    if use_frame_rate:
        scale = float(eta_v) / float(eta_a)  # τ scaling for audio
    elif video_len > 0 and audio_len > 0:
        scale = video_len / audio_len
    else:
        scale = 1.0
    # local positions start at 0 within each modality
    tau_a = torch.arange(audio_len, device=device, dtype=dtype) * scale
    tau_v = torch.arange(video_len, device=device, dtype=dtype)
    return tau_a, tau_v

class RotaryEmbedding(nn.Module):
    """
    RoPE: precompute cos/sin for given head_dim and seq_len on the fly.
    base=10000.0 is standard.
    """
    def __init__(self, head_dim, base=10000.0):
        super().__init__()
        self.head_dim = int(head_dim)
        inv_freq = 1.0 / (base ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def get_cos_sin(self, tau_idx, device, dtype):
        # tau_idx: (T,) float
        freqs = torch.einsum("i,j->ij", tau_idx.to(dtype), self.inv_freq.to(dtype)).to(device)  # (T, Hd/2)
        emb = torch.cat([freqs, freqs], dim=-1)            # (T, Hd)
        cos = emb.cos().to(dtype=dtype)
        sin = emb.sin().to(dtype=dtype)
        return cos, sin


def _rotate_half(x):
    # split last dim into [even, odd] and rotate: (x_even, x_odd) -> (-x_odd, x_even)
    x_even = x[..., ::2]
    x_odd  = x[..., 1::2]
    x_rot = torch.stack((-x_odd, x_even), dim=-1)  # (..., d/2, 2)
    return x_rot.flatten(-2)                        # (..., d)

def apply_rope(x, cos, sin):
    """
    x: (B, nH, T, Hd)
    cos/sin: (T, Hd) -> broadcast to (B, nH, T, Hd)
    """
    # match shapes
    while cos.dim() < x.dim():
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    # (1, 1, T, Hd)
    return (x * cos) + (_rotate_half(x) * sin)


class RoPEMultiheadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1, rope_base=10000.0):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rope = RotaryEmbedding(self.head_dim, base=rope_base)

    def forward(self, x, tau_idx=None, key_padding_mask=None, return_attn=False):
        """
        x: (B, T, D)
        tau_idx: (T,) float tensor for RoPE, if None, uses default range
        key_padding_mask: (B, T) with True for PAD (masked positions)
        return_attn: if True, returns attention weights as well
        """
        B, T, D = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        def split_heads(t):
            return t.view(B, T, self.nhead, self.head_dim).transpose(1, 2)  # (B, nH, T, Hd)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        if tau_idx is None:
            tau_idx = torch.arange(T, device=x.device, dtype=torch.float32)
        cos, sin = self.rope.get_cos_sin(tau_idx, device=x.device, dtype=x.dtype)  # (T, Hd)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, nH, T, T)

        if key_padding_mask is not None:
            # True means PAD -> -inf
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B,1,1,Tk)
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)  # (B, nH, T, T)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, v)  # (B, nH, T, Hd)
        context = context.transpose(1, 2).contiguous().view(B, T, D)
        out = self.out_proj(context)
        if return_attn:
            return out, attn_weights
        return out


# ---------- RoPE Transformer Encoder (Pre-LN) ----------
class RoPETransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RoPEMultiheadAttention(d_model, nhead, dropout=dropout)

        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        tau_idx: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False
    ):
        # Pre-normalization
        if return_attn:
            attn_out, attn_weights = self.attn(self.norm1(x), tau_idx, key_padding_mask, return_attn=True)
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
            return x, attn_weights
        else:
            x = x + self.attn(self.norm1(x), tau_idx, key_padding_mask, return_attn=False)
            x = x + self.mlp(self.norm2(x))
            return x

class RoPETransformerEncoder(nn.Module):
    def __init__(self, d_model, nhead, num_layers=1, dim_feedforward=None, dropout=0.1):
        super().__init__()
        dim_feedforward = dim_feedforward or (4 * d_model)
        self.layers = nn.ModuleList([
            RoPETransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout=dropout)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        tau_idx: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False
    ):
        if return_attn:
            attn_maps = []
            for layer in self.layers:
                x, attn = layer(x, tau_idx, src_key_padding_mask, return_attn=True)  # attn: (B, H, T, T)
                attn_maps.append(attn)
            return x, attn_maps
        else:
            for layer in self.layers:
                x = layer(x, tau_idx, src_key_padding_mask, return_attn=False)
            return x, None
        
class RoPECrossAttention(nn.Module):
    """
    temporal-aligned RoPE cross-attention + Residual + FFN + LayerNorm
    입력 mask는 (B,T)에서 True=valid, False=pad 가정.
    """
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.1,
        rope_base: float = 10000.0,
        dim_feedforward=None,
    ):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        self.rope = RotaryEmbedding(self.head_dim, base=rope_base)

        dim_ff = dim_feedforward or (4 * d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def _split(self, t, B, T):
        # (B,T,D) -> (B,nH,T,Hd)
        return t.view(B, T, self.nhead, self.head_dim).transpose(1, 2)

    def _merge(self, t):
        # (B,nH,T,Hd) -> (B,T,D)
        B, nH, T, Hd = t.shape
        return t.transpose(1, 2).contiguous().view(B, T, nH * Hd)

    def forward(
        self,
        x_q: torch.Tensor,                 # (B,Tq,D)
        x_kv: torch.Tensor,                # (B,Tk,D)
        tau_q: Optional[torch.Tensor] = None,   # (Tq,) or (B,Tq)
        tau_k: Optional[torch.Tensor] = None,   # (Tk,)  or (B,Tk)
        q_mask: Optional[torch.Tensor] = None,  # (B,Tq) True=valid
        kv_mask: Optional[torch.Tensor] = None  # (B,Tk) True=valid
    ):
        B, Tq, D = x_q.shape
        Tk = x_kv.size(1)

        q = self.q_proj(x_q)
        k = self.k_proj(x_kv)
        v = self.v_proj(x_kv)

        q = self._split(q, B, Tq)
        k = self._split(k, B, Tk)
        v = self._split(v, B, Tk)

        if tau_q is None:
            tau_q = torch.arange(Tq, device=x_q.device, dtype=torch.float32)
        if tau_k is None:
            tau_k = torch.arange(Tk, device=x_q.device, dtype=torch.float32)

        cos_q, sin_q = self.rope.get_cos_sin(tau_q, device=x_q.device, dtype=q.dtype)
        cos_k, sin_k = self.rope.get_cos_sin(tau_k, device=x_q.device, dtype=k.dtype)

        q = apply_rope(q, cos_q, sin_q)   # (B,nH,Tq,Hd)
        k = apply_rope(k, cos_k, sin_k)   # (B,nH,Tk,Hd)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B,nH,Tq,Tk)

        if kv_mask is not None:
            # True=valid → PAD = ~kv_mask
            pad = (~kv_mask).unsqueeze(1).unsqueeze(2)  # (B,1,1,Tk)
            attn_scores = attn_scores.masked_fill(pad, -1e4)

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, v)  # (B,nH,Tq,Hd)
        attn_out = self.out_proj(self._merge(context))  # (B,Tq,D)

        # Residual + Norm1
        x = self.norm1(x_q + attn_out)
        x_ff = self.ff(x)
        x = self.norm2(x + x_ff)

        return x
    