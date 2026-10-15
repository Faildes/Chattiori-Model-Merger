"""Lora tensor services."""
from __future__ import annotations

from .lora_sd import convert_diffusers_name_to_compvis
import torch
import torch.nn.functional as F


@torch.inference_mode()
def apply_lora_to_weight_inplace(W: torch.Tensor, up: torch.Tensor, down: torch.Tensor, scale: float, ratio: float):
    if W.ndim == 2:
        # W += ratio * (up @ down) * scale
        if not W.is_contiguous():
            W = W.contiguous()
        alpha = float(ratio) * float(scale)
        W.addmm_(up, down, beta=1.0, alpha=alpha)
        return W

    if down.size()[2:4] == (1, 1):
        u = up.squeeze(3).squeeze(2)
        d = down.squeeze(3).squeeze(2)
        delta = (u @ d).unsqueeze(2).unsqueeze(3)
        W.add_(delta, alpha=float(ratio) * float(scale))
        return W

    conved = F.conv2d(down.permute(1, 0, 2, 3), up).permute(1, 0, 2, 3)
    W.add_(conved, alpha=float(ratio) * float(scale))
    return W


@torch.inference_mode()
def merge_weights_inplace(
    lora: dict,
    isv2: bool,
    isxl: bool,
    blocks: list[list[str]],
    p: float,
    lam: float,
    scale: float,
    strengths: list[float],
    *,
    spectral_it: int = 2,
):
    def _pick_strength(full: str, msd: str):
        s0 = strengths[0] if strengths else 1.0
        for i, b in enumerate(blocks):
            for alias in b:
                if (alias in full) or (alias in msd):
                    return strengths[i] if i < len(strengths) else s0
        return s0

    def _apply_dare_inplace(t: torch.Tensor):
        if p <= 0:
            return t
        # DARE drops probability p and keeps probability 1-p. The previous
        # comparison (< p) retained only p, suppressing most LoRA updates.
        keep = (torch.rand_like(t) >= p).to(t.dtype)
        return (keep * t) / (1.0 - p)

    for k, v in list(lora.items()):
        if "alpha" in k:
            continue
        full = convert_diffusers_name_to_compvis(k, isv2)
        msd  = full.split(".", 1)[0]
        if isxl:
            msd = msd.replace("lora_unet", "diffusion_model").replace("lora_te1_text_model", "0_transformer_text_model")

        strength = _pick_strength(full, msd)
        lora[k] = (strength * lam) * _apply_dare_inplace(v)

    if scale > 0:
        def _l2(x, eps=1e-12): return x / (x.norm() + eps)

        def spectral_norm_fast(W: torch.Tensor, it=spectral_it):
            u = torch.randn(1, W.size(0), device=W.device, dtype=torch.float32)
            w = W.to(u.device, dtype=torch.float32)
            for _ in range(max(1, it)):
                v = _l2(u @ w.view(u.shape[-1], -1))
                u = _l2(v @ w.view(u.shape[-1], -1).t())
            return (u @ w.view(u.shape[-1], -1) @ v.t()).sum().item()

        lips = []
        for kk, tt in lora.items():
            if "alpha" in kk:
                continue
            lips.append(spectral_norm_fast(tt))
        if lips:
            s = max(lips)
            if s > 0:
                fac = float(scale) / float(s)
                for kk, tt in lora.items():
                    if "alpha" not in kk:
                        lora[kk] = tt * fac

    return lora


@torch.inference_mode()
def _preprocess_up_down(
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    rank_cap: int = 0,
    clamp_q: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    # to 2d
    up2d, down2d, is_conv, shape_info = _to_2d_up_down(up, down)

    # rank cap
    if rank_cap and rank_cap > 0 and int(up2d.shape[1]) > int(rank_cap):
        up2d, down2d = _compress_uv_rankcap_dimstyle(up2d, down2d, int(rank_cap))

    # clamp
    if clamp_q and clamp_q > 0.0:
        up2d, down2d = _clamp_uv_quantile_inplace(up2d, down2d, float(clamp_q))

    # reshape back compatible with apply_lora_to_weight_inplace
    if is_conv:
        in_ch, kh, kw = shape_info
        r = int(down2d.shape[0])
        down_new = down2d.reshape(r, int(in_ch), int(kh), int(kw))
        up_new   = up2d.reshape(int(up2d.shape[0]), r, 1, 1)
    else:
        down_new = down2d
        up_new   = up2d

    return up_new, down_new


def _apply_delta_cap_to_ratio(
    W: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    sc: float,
    ratio: float,
    cap: float,
) -> float:
    """
    Enforce ||ΔW||_F <= cap * ||W||_F (approx upper bound using ||U||_F||V||_F).
    ΔW ≈ (ratio*sc) * (up@down)
    """
    if not cap or cap <= 0.0:
        return ratio

    # compute in float32
    Wn = torch.linalg.norm(W.detach().float()).item()
    if not (Wn > 0.0):
        return ratio

    up2d, down2d, _is_conv, _shape = _to_2d_up_down(up, down)
    Un = torch.linalg.norm(up2d.float()).item()
    Vn = torch.linalg.norm(down2d.float()).item()
    if not (Un > 0.0 and Vn > 0.0):
        return ratio

    # upper bound of ||up@down||_F <= ||up||_F||down||_F
    denom = abs(float(ratio) * float(sc)) * Un * Vn + 1e-12
    limit = float(cap) * Wn
    if denom <= limit:
        return ratio

    factor = limit / denom
    return float(ratio) * float(factor)


def _estimate_rel_update_bound(
    Wn0: float,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    sc: float,
    ratio: float,
) -> float:
    """
    Estimate rho = ||ΔW||_F / ||W0||_F by upper bound:
      ||ΔW||_F <= |ratio*sc| * ||U||_F * ||V||_F
    where U=up2d, V=down2d
    """
    if not (Wn0 > 0.0):
        return 0.0

    up2d, down2d, _is_conv, _shape = _to_2d_up_down(up, down)
    Un = torch.linalg.norm(up2d.float()).item()
    Vn = torch.linalg.norm(down2d.float()).item()
    if not (Un > 0.0 and Vn > 0.0):
        return 0.0

    num = abs(float(ratio) * float(sc)) * float(Un) * float(Vn)
    return float(num) / (float(Wn0) + 1e-12)


def _estimate_rel_delta_bound(
    Wn: float,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    sc: float,
    ratio: float,
) -> float:
    """
    Estimate rho = ||ΔW||_F / ||W||_F using upper bound:
      ||ΔW||_F <= |ratio*sc| * ||U||_F ||V||_F
    """
    if not (Wn > 0.0):
        return float("inf")

    up2d, down2d, _is_conv, _shape = _to_2d_up_down(up, down)
    Un = torch.linalg.norm(up2d.float()).item()
    Vn = torch.linalg.norm(down2d.float()).item()
    if not (Un > 0.0 and Vn > 0.0):
        return 0.0

    denom = abs(float(ratio) * float(sc)) * float(Un) * float(Vn)
    return float(denom) / (float(Wn) + 1e-12)


def _to_2d_up_down(up: torch.Tensor, down: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool, tuple]:
    """
    Returns (up2d [out,r], down2d [r,in_flat], is_conv, shape_info)
      shape_info:
        if conv: (in_ch, kh, kw)
        else:    (in_ch, 1, 1)
    """
    # up: (out, r) or (out, r, 1, 1)
    if up.ndim == 4:
        up2d = up.squeeze(3).squeeze(2)
        is_up_conv = True
    else:
        up2d = up
        is_up_conv = False

    # down: (r, in) or (r, in, kh, kw)
    if down.ndim == 4:
        r, in_ch, kh, kw = down.shape
        down2d = down.reshape(r, in_ch * kh * kw)
        is_down_conv = True
        shape_info = (in_ch, kh, kw)
    else:
        r, in_ch = down.shape
        down2d = down
        is_down_conv = False
        shape_info = (in_ch, 1, 1)

    is_conv = bool(is_up_conv or is_down_conv)
    return up2d, down2d, is_conv, shape_info


CLAMP_QUANTILE_DEFAULT = 0.99


@torch.inference_mode()
def _compress_uv_rankcap_dimstyle(U: torch.Tensor, V: torch.Tensor, r_cap: int) -> tuple[torch.Tensor, torch.Tensor]:
    k = int(U.shape[1])
    if (r_cap <= 0) or (k <= r_cap):
        return U, V

    Uc = U.to(dtype=torch.float32)
    Vc = V.to(dtype=torch.float32)

    # U = Qu Ru,  V^T = Qv Rv  => M = Qu (Ru Rv^T) Qv^T
    Qu, Ru = torch.linalg.qr(Uc, mode="reduced")       # Qu: [out,k], Ru: [k,k]
    Qv, Rv = torch.linalg.qr(Vc.t(), mode="reduced")   # Qv: [in,k],  Rv: [k,k]

    Msmall = Ru @ Rv.t()                               # [k,k]
    P, S, Vh = torch.linalg.svd(Msmall, full_matrices=False)

    r = min(int(r_cap), int(S.numel()))
    if r <= 0:
        return U[:, :0], V[:0, :]

    # up = (Qu P) diag(S)
    up = (Qu @ P[:, :r]) * S[:r]                       # [out,r]

    # down = (Vh Qv^T)
    down = (Vh[:r, :] @ Qv.t())                        # [r,in]

    return up, down


@torch.inference_mode()
def _clamp_uv_quantile_inplace(up: torch.Tensor, down: torch.Tensor, q: float) -> tuple[torch.Tensor, torch.Tensor]:
    if q is None:
        return up, down
    q = float(q)
    if not (0.0 < q < 1.0):
        return up, down

    dist = torch.cat([up.reshape(-1), down.reshape(-1)]).to(dtype=torch.float32)
    if dist.numel() == 0:
        return up, down

    hi = torch.quantile(dist.abs(), q)
    hi = float(hi.item()) if isinstance(hi, torch.Tensor) else float(hi)
    if not (hi > 0.0):
        return up, down

    lo = -hi
    up = up.clamp(lo, hi)
    down = down.clamp(lo, hi)
    return up, down
