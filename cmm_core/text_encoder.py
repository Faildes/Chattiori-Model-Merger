"""Text encoder services."""
from __future__ import annotations

import torch


def _is_clip_key(key: str, arch: dict) -> bool:
    if arch.get("FLUX", False):
        prefixes = ["text_encoder.", "text_encoder_2.", "conditioner.embedders.", "clip.", "t5."]
    elif arch.get("XL", False):
        prefixes = ["conditioner.embedders.", "text_encoders.", "clip_l.", "clip_g."]
    elif arch.get("ZI", False):
        prefixes = ["qwen3_4b.", "cap_embedder.","text_encoders.qwen3_4b.","model.diffusion_model.cap_embedder."]
    elif arch.get("AM", False):
        prefixes = [
            "text_encoders.qwen3_06b.", "text_encoders.qwen3_06b_base.",
            "cond_stage_model.qwen3_06b.",
            "qwen3_06b.", "qwen3_06b_base.",
        ]
    else:
        prefixes = ["cond_stage_model.", "clip."]
    return any(key.startswith(p) for p in prefixes)


def _tensor_cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a32 = a.detach().float().view(-1); b32 = b.detach().float().view(-1)
    if a32.numel() == 0:
        return torch.tensor(1.0, device=a.device)
    num = torch.dot(a32, b32)
    den = (a32.norm() * b32.norm()).clamp_min(1e-12)
    return (num / den).clamp(-1.0, 1.0)


def _maybe_skip_small_norm_bias_for_clipxor(key: str, tens: torch.Tensor) -> bool:
    if tens.numel() < 128:
        return True
    lk = key.lower()
    if lk.endswith(".bias") or ".bias" in lk:
        return True
    if ("norm" in lk) or (".ln" in lk) or (".bn" in lk):
        return True
    if ("emb" in lk) or ("pos" in lk):
        return True
    if ("text_projection" in lk) or ("logit_scale" in lk):
        return True
    return False


def _is_small_or_norm_or_bias(key, tens):
    n = tens.numel()
    if n < 128:
        return True
    k = key.lower()
    if (k.endswith(".bias") or ".bias" in k or "norm" in k or "ln" in k or "bn" in k):
        return True
    if "emb" in k or "pos" in k:
        return True
    return False


def _collect_clipxor_targets(theta_base: dict, theta_other: dict,
                             arch: dict) -> list[str]:
    targets = []
    for k, A in theta_base.items():
        if not _is_clip_key(k, arch):
            continue
        B = theta_other.get(k)
        if getattr(A, "shape", None) != getattr(B, "shape", None):
            continue
        if _maybe_skip_small_norm_bias_for_clipxor(k, A):
            continue
        targets.append(k)
    return targets


def _clip_roots_for_arch(arch: dict) -> list[str]:
    if arch.get("FLUX", False):
        # Flux: T5 / text encoders
        return [
            "text_encoder.", "text_encoder_2.", "conditioner.embedders.", "clip.", "t5."
        ]
    if arch.get("XL", False):
        # SDXL: CLIP-L / CLIP-G
        return [
            "conditioner.embedders.0.", "conditioner.embedders.1.",
            "text_encoders.encoder_l.", "text_encoders.encoder_g.",
            "clip_l.", "clip_g."
        ]
    if arch.get("ZI", False):
        # Z-Image: Qwen + caption embedder
        return [
            "qwen3_4b.",
            "cap_embedder.",
        ]
    if arch.get("AM", False):
        return [
            "text_encoders.qwen3_06b.", "text_encoders.qwen3_06b_base.",
            "cond_stage_model.qwen3_06b.",
            "qwen3_06b.", "qwen3_06b_base.",
        ]
    # SD1.x / SD2.x (non-XL)
    return ["cond_stage_model.", "clip."]


def _iter_clip_items(sd: dict, arch: dict):
    roots = _clip_roots_for_arch(arch)
    for k, v in sd.items():
        for r in roots:
            if k.startswith(r):
                # canonical suffix after the first root occurrence
                suffix = k[len(r):]
                yield (k, r, suffix, v)
                break


def _collect_clip_pairs_by_suffix(sd_a: dict, sd_b: dict,
                                  arch_a: dict, arch_b: dict):
    # map suffix -> (orig_key, tensor) for A and B separately
    map_a = {}
    for k, _, suf, v in _iter_clip_items(sd_a, arch_a):
        map_a[suf] = (k, v)
    map_b = {}
    for k, _, suf, v in _iter_clip_items(sd_b, arch_b):
        map_b[suf] = (k, v)

    # intersect by suffix and by matching shape
    pairs = []
    for suf, (ka, va) in map_a.items():
        kb_v = map_b.get(suf)
        if kb_v is None:
            continue
        kb, vb = kb_v
        if getattr(va, "shape", None) == getattr(vb, "shape", None):
            pairs.append((suf, ka, kb))  # use A's key for writing back
    return pairs  # list of (suffix, key_in_A, key_in_B)


def _clip_tier_for_xl(key: str) -> str:
    k = key.lower()
    if ("clip_l" in k) or ("text_model" in k and "clip" in k) or ("conditioner.embedders.0" in k):
        return "clip-l"
    if ("clip_g" in k) or ("text2_model" in k and "clip" in k) or ("open_clip" in k)  or ("conditioner.embedders.1" in k):
        return "clip-g"
    return "other"


def _clip_tier_for_flux(key: str) -> str:
    k = key.lower()
    if ("t5" in k) or ("text_encoder" in k) or ("textencoder" in k) or ("conditioner.embedders" in k):
        return "t5"
    if ("clip" in k) and ("text" in k or "emb" in k or "proj" in k):
        return "clip"
    return "other"


def _clip_tier_for_zi(key: str) -> str:
    k = key.lower()
    if ("qwen3_4b" in k):
        return "qwen3_4b"
    if ("cap_embedder" in k):
        return "cap_embedder"
    return "other"


def _norm_stats(t: torch.Tensor, eps: float = 1e-6):
    v = t.detach().float().reshape(-1)
    if v.numel() == 0:
        return v.new_tensor(0.0), v.new_tensor(1.0)

    std, mean = torch.std_mean(v, correction=0)  # PyTorch 2.x
    return mean, std.clamp_min(eps)


def _apply_stat_alignment(out: torch.Tensor, ref: torch.Tensor, strength: float = 0.5):
    m_ref, s_ref = _norm_stats(ref)
    m_out, s_out = _norm_stats(out)
    aligned = (out - m_out) / s_out * s_ref + m_ref
    return out * (1 - strength) + aligned * strength


def _topk_mask(delta: torch.Tensor, k_frac: float) -> torch.Tensor:
    if delta.numel() == 0:
        return torch.zeros_like(delta, dtype=torch.float32)
    k = max(int(delta.numel() * float(k_frac)), 1)
    flat = delta.detach().float().abs().view(-1)
    if k >= flat.numel():
        mask = torch.ones_like(flat)
    else:
        thresh = torch.kthvalue(flat, flat.numel() - k + 1).values
        mask = (flat >= thresh).float()
    return mask.view_as(delta)


def _clipxor_semi_hard_blend(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    hardness: float = 0.7,
    use_cosine_gate: bool = True,
    keep_stats: bool = True
) -> torch.Tensor:
    same_sign = torch.sign(A) == torch.sign(B)
    overlap = torch.where(same_sign, torch.sign(A) * torch.minimum(A.abs(), B.abs()), torch.zeros_like(A))
    U = A + B - overlap
    delta = (U - A)

    if delta.numel() == 0:
        return A

    k_frac = 0.10 + 0.45 * float(hardness)
    alpha  = 0.12 + 0.38 * float(hardness)
    tau    = 0.35 - 0.20 * float(hardness)
    sharp  = 0.12 + 0.08 * (1.0 - float(hardness))
    tr_budget = 0.12 + 0.38 * float(hardness)
    stat_strength = 0.65 - 0.30 * float(hardness)

    m = _topk_mask(delta, k_frac=k_frac)
    delta_sel = (delta.detach().float() * m).to(A.dtype)

    if use_cosine_gate:
        cos = _tensor_cosine(A, U)
        g = torch.sigmoid((cos - tau) / max(sharp, 1e-3)).to(A.dtype)
    else:
        g = A.new_tensor(1.0)

    out = A + (alpha * g) * delta_sel

    a_norm = A.detach().float().norm()
    d_norm = (out - A).detach().float().norm().clamp_min(1e-12)
    budget = tr_budget * a_norm
    if d_norm > budget:
        scale = (budget / d_norm).to(out.dtype)
        out = A + (out - A) * scale

    if keep_stats and stat_strength > 0.0:
        out = _apply_stat_alignment(out, A, strength=float(stat_strength))

    return out
