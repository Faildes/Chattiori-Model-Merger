"""Stateless merge filters helpers."""
from __future__ import annotations

import torch


def _parse_csv_set(s: str):
    return {x.strip() for x in s.split(",") if x.strip()}


def _is_vae_key(key: str, vae_key: str):
    return (vae_key in key) or key.startswith("vae.") or key.startswith("first_stage_model.") or key.startswith("model.vae.") or key.startswith("model.first_stage_model.")


def _is_cfg_attn2_key(key: str):
    k = key.lower()
    # SDXL UNet cross-attn usually includes "attn2" in transformer blocks
    if "attn2" not in k:
        return False
    # avoid norms etc if you want stricter: keep projections only
    return any(p in k for p in (".to_q.", ".to_k.", ".to_v.", ".to_out.", ".proj_in.", ".proj_out.", "to_out.0."))


def _cfg_targets_match(key: str, targets_set: set[str]):
    k = key.lower()
    # normalize: if user says kv -> k,v
    if "all" in targets_set:
        return _is_cfg_attn2_key(key)
    want_q = ("q" in targets_set) or ("qkv" in targets_set)
    want_k = ("k" in targets_set) or ("kv" in targets_set) or ("qkv" in targets_set)
    want_v = ("v" in targets_set) or ("kv" in targets_set) or ("qkv" in targets_set)
    want_o = ("out" in targets_set)

    if "attn2" not in k:
        return False
    if want_q and ".to_q." in k: return True
    if want_k and ".to_k." in k: return True
    if want_v and ".to_v." in k: return True
    if want_o and (".to_out." in k or "to_out.0." in k): return True
    # proj_in/out are sometimes used by implementations; treat as out-ish
    if want_o and (".proj_out." in k): return True
    if want_q and (".proj_in." in k): return True
    return False


@torch.inference_mode()
def apply_cfg_sens_inplace(sd: dict, gain: float, targets: str):
    if abs(float(gain) - 1.0) < 1e-12:
        return sd
    tset = _parse_csv_set(targets.lower())
    # allow shorthand like "kv,out"
    # already handled by _cfg_targets_match
    scaled = 0
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor) or (not v.is_floating_point()):
            continue
        if not _cfg_targets_match(k, tset):
            continue
        sd[k] = v.mul(float(gain))
        scaled += 1
    print(f"[cfg_sens] scaled {scaled} tensors (gain={gain}, targets={targets})")
    return sd


@torch.inference_mode()
def _cap_delta_percentile(delta: torch.Tensor, pct: float):
    pct = float(pct)
    if pct <= 0.0 or pct >= 100.0:
        return delta
    d = delta.detach().float().abs().reshape(-1)
    if d.numel() == 0:
        return delta
    # kthvalue: k-th smallest (1-indexed)
    k = int(d.numel() * (pct / 100.0))
    k = max(1, min(k, d.numel()))
    thr = d.kthvalue(k).values
    return delta.clamp(min=-thr, max=thr)


def _strip_vae_root(k: str):
    for r in ("vae.", "first_stage_model.", "model.vae.", "model.first_stage_model."):
        if k.startswith(r):
            return k[len(r):]
    return k


def _is_checkpoint_vae_key(k: str, vae_key: str) -> bool:
    roots = (
        f"{vae_key}.",
        f"model.{vae_key}.",
    )
    return k == vae_key or any(k.startswith(root) for root in roots)
