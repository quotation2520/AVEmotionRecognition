import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

def mp_infonce(     
    zA: torch.Tensor,          # (B, Ta, D)
    zB: torch.Tensor,          # (B, Tv, D)
    tA: torch.Tensor,          # (B, Ta)
    tB: torch.Tensor,          # (B, Tv)
    maskA: Optional[torch.Tensor] = None,  # (B, Ta)  True=valid
    maskB: Optional[torch.Tensor] = None,  # (B, Tv)  True=valid
    tau: float = 0.07,
    sigma: float = 0.05,
    bidir: bool = True,
):
    """
    Implementation of CTM Loss.
    MP-InfoNCE with time-weighted multi-positive targets.
    Robust to variable lengths & fully-masked rows/cols (no-positives).
    """
    # 1) Normalize & calculate similarity
    zA = F.normalize(zA, dim=-1)
    zB = F.normalize(zB, dim=-1)
    S = torch.einsum('bnd,bmd->bnm', zA, zB)  # (B, Ta, Tv)

    # 2) Time-based gaussian weights
    TA = tA.unsqueeze(-1)                     # (B, Ta, 1)
    TB = tB.unsqueeze(-2)                     # (B, 1,  Tv)
    dt = (TA - TB).abs()                      # (B, Ta, Tv)
    W = torch.exp(-(dt**2) / (2 * (sigma ** 2)))  # (B, Ta, Tv)

    # 3) Build joint validity mask M for pairs (A_t, B_u)
    if maskA is None:
        validA = torch.ones_like(tA, dtype=torch.bool)
    else:
        validA = maskA.bool()
    if maskB is None:
        validB = torch.ones_like(tB, dtype=torch.bool)
    else:
        validB = maskB.bool()

    M = validA.unsqueeze(-1) & validB.unsqueeze(-2)   # (B, Ta, Tv)

    # 4) Mask invalid pairs
    W = W * M.float()
    S_masked = S.masked_fill(~M, -1e9)  # large negative (avoid -inf/-nan in log_softmax)

    # 5) Row-direction (A -> B)
    #    - Skip rows with no valid positives (sum W == 0)
    row_has_pos = M.any(dim=-1)  # (B, Ta) True if that row has at least one valid col
    W_row_denom = W.sum(dim=-1, keepdim=True)  # (B, Ta, 1)
    # safe normalization: where denom==0, keep zeros
    W_row = torch.where(W_row_denom > 0, W / W_row_denom, torch.zeros_like(W))

    logp_row = F.log_softmax(S_masked / tau, dim=-1)  # (B, Ta, Tv)
    loss_row_each = -(W_row * logp_row).sum(dim=-1)   # (B, Ta)

    # only aggregate rows that have positives AND (optionally) are valid in maskA
    if maskA is not None:
        row_use = (validA & row_has_pos)
    else:
        row_use = row_has_pos

    # avoid division by zero
    row_use_f = row_use.float()
    row_denom = row_use_f.sum().clamp_min(1.0)
    loss_row = (loss_row_each * row_use_f).sum() / row_denom

    if not bidir:
        return loss_row

    # 6) Column-direction (B -> A)
    #    - Symmetric handling; skip cols with no valid positives
    M_T = M.transpose(1, 2)              # (B, Tv, Ta)
    W_T = W.transpose(1, 2)              # (B, Tv, Ta)
    S_T = S_masked.transpose(1, 2)       # (B, Tv, Ta)

    col_has_pos = M_T.any(dim=-1)        # (B, Tv)
    W_col_denom = W_T.sum(dim=-1, keepdim=True)  # (B, Tv, 1)
    W_col = torch.where(W_col_denom > 0, W_T / W_col_denom, torch.zeros_like(W_T))

    logp_col = F.log_softmax(S_T / tau, dim=-1)      # (B, Tv, Ta)
    loss_col_each = -(W_col * logp_col).sum(dim=-1)  # (B, Tv)

    if maskB is not None:
        col_use = (validB & col_has_pos)
    else:
        col_use = col_has_pos

    col_use_f = col_use.float()
    col_denom = col_use_f.sum().clamp_min(1.0)
    loss_col = (loss_col_each * col_use_f).sum() / col_denom

    return 0.5 * (loss_row + loss_col)
