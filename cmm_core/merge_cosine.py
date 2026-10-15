"""Stateless merge cosine helpers."""
from __future__ import annotations

from .block_tables import checkpoint_dict_skip_on_merge
from .finetune import _finetune_inplace
from .text_encoder import _is_small_or_norm_or_bias
from merge_modes import _match_mean_std_like_a
from merge_modes import weighted_sum
from tqdm.auto import tqdm
import torch
import torch.nn.functional as F


def _cosine_keys_intersection(base: dict, other: dict, vae_key: str, bake_vae_enabled: bool):
    skip = set(checkpoint_dict_skip_on_merge)
    keys = []
    for k in base.keys():
        if k in skip:
            continue
        if (not bake_vae_enabled) and (vae_key in k):
            continue
        if ("model" not in k and "text_encoders" not in k):
            continue
        if k not in other:
            continue

        a = base[k]
        b = other[k]
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            continue
        if (not a.is_floating_point()) or (not b.is_floating_point()):
            continue
        if a.shape != b.shape:
            continue
        keys.append(k)
    return keys


@torch.inference_mode()
def _cosine_combined_similarity_tensor(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    a32 = a.detach().to(torch.float32)
    b32 = b.detach().to(torch.float32)

    # conv weight: [out, in, kh, kw] -> gate per out channel
    if a32.dim() == 4:
        a2 = a32.view(a32.shape[0], -1)
        b2 = b32.view(b32.shape[0], -1)
        cos = F.cosine_similarity(a2, b2, dim=1, eps=eps)  # [out]
        g = ((cos + 1.0) * 0.5).clamp_(0.0, 1.0).view(-1, 1, 1, 1)
        return g

    # linear: [out, in] -> gate per out channel
    if a32.dim() == 2:
        a2 = a32.view(a32.shape[0], -1)
        b2 = b32.view(b32.shape[0], -1)
        cos = F.cosine_similarity(a2, b2, dim=1, eps=eps)  # [out]
        g = ((cos + 1.0) * 0.5).clamp_(0.0, 1.0).view(-1, 1)
        return g

    # 1D or other: scalar gate
    av = a32.reshape(1, -1)
    bv = b32.reshape(1, -1)
    cos = F.cosine_similarity(av, bv, dim=1, eps=eps).squeeze(0)  # scalar
    g = ((cos + 1.0) * 0.5).clamp_(0.0, 1.0)
    while g.dim() < a.dim():
        g = g.unsqueeze(-1)
    return g


@torch.inference_mode()
def _cosine_blend_tensor(a: torch.Tensor, b: torch.Tensor, strength: float, keep_stats: bool = True):
    g = _cosine_combined_similarity_tensor(a, b)

    mix = (abs(float(strength)) * g).clamp_(0.0, 1.0)

    out32 = torch.lerp(a.to(torch.float32), b.to(torch.float32), mix)

    if keep_stats:
        out32 = _match_mean_std_like_a(out32, a)

    return out32.to(a.dtype)


@torch.inference_mode()
def _cosine_merge_pair_inplace(
    base: dict,
    other: dict,
    strength_getter,
    vae_key: str,
    bake_vae_enabled: bool,
    sample_per_key: int = 32,
    fine=None,
    arch=None,
):
    keys = _cosine_keys_intersection(base, other, vae_key=vae_key, bake_vae_enabled=bake_vae_enabled)
    if not keys:
        return base

    for k in tqdm(keys, desc="Cosine Stage 1/2 (apply)"):
        cur = float(strength_getter(k))

        if _is_small_or_norm_or_bias(k, base[k]):
            cur_eff = cur * 0.25
            out = weighted_sum(base[k], other[k], cur_eff)
        else:
            out = _cosine_blend_tensor(base[k], other[k], cur, keep_stats=True)

        if fine:
            out = _finetune_inplace(k, out, fine, arch=arch)
        base[k] = out

    skip = set(checkpoint_dict_skip_on_merge)
    for k, v in other.items():
        if k in base:
            continue
        if k in skip:
            continue
        if (not bake_vae_enabled) and (vae_key in k):
            continue
        if ("model" not in k and "text_encoders" not in k):
            continue
        base[k] = v

    return base


def _pick_base_and_others_for_cosine(thetaA, thetaB, thetaC, cosine_sel: int):
    if cosine_sel == 0:
        base_idx, base_sd = 0, thetaA
        others = [(thetaB, "alpha"), (thetaC, "beta")]
    elif cosine_sel == 1:
        base_idx, base_sd = 1, thetaB
        others = [(thetaA, "alpha"), (thetaC, "beta")]
    else:
        base_idx, base_sd = 2, thetaC
        others = [(thetaA, "alpha"), (thetaB, "beta")]
    return base_idx, base_sd, others
