"""Historical affine Turbo/DeTurbo heuristic, retained for explicit reproduction."""
from __future__ import annotations

from .components import _component_prefix_map
from .components import _key_belongs_to_component
from .finetune import _finetune_inplace
from .text_encoder import _is_small_or_norm_or_bias
from tqdm.auto import tqdm
import numpy as np
import torch


def _filter_state_dict_by_components(theta: dict, components: set[str], arch: dict):
    pref = _component_prefix_map(arch)
    prefixes = [p for c in components for p in pref.get(c, []) if p]

    total = len(theta)
    if not prefixes:
        return {}, 0, total

    kept = {k: v for k, v in theta.items() if _key_belongs_to_component(k, prefixes)}
    return kept, len(kept), total


def _turbo_force_copy_key(k: str) -> bool:
    kl = k.lower()
    return (
        "alphas_cumprod" in kl or "betas" in kl or "posterior_" in kl or
        "sqrt_" in kl or "log_" in kl or "sigmas" in kl or
        "model_ema." in kl or "num_batches_tracked" in kl
    )


@torch.inference_mode()
def _scalar_ls_scale(tb: torch.Tensor, tc: torch.Tensor, sample: int = 2048) -> float:
    b = tb.detach().to(torch.float32).reshape(-1)
    c = tc.detach().to(torch.float32).reshape(-1)
    n = b.numel()
    if n == 0:
        return 1.0
    if n > sample:
        if sample <= 1:
            idx = torch.zeros((1,), device=b.device, dtype=torch.int64)
        else:
            idx = torch.arange(sample, device=b.device, dtype=torch.int64)
            idx = (idx * (n - 1)) // (sample - 1)
        idx.clamp_(0, n - 1)
        b = b.index_select(0, idx)
        c = c.index_select(0, idx)
    denom = float(torch.dot(c, c).clamp_min(1e-12))
    num   = float(torch.dot(b, c))
    s = num / denom
    if not np.isfinite(s):
        s = 1.0
    return s


def _is_cond_sensitive_key(k: str) -> bool:
    kl = k.lower()
    return (
        "attn2" in kl or "cross_attn" in kl or "crossattn" in kl or
        ".to_q" in kl or ".to_k" in kl or ".to_v" in kl or ".to_out" in kl or
        "q_proj" in kl or "k_proj" in kl or "v_proj" in kl or "out_proj" in kl or
        "encoder_hid_proj" in kl or
        "conditioner." in kl or "cond_stage_model." in kl or "text_encoders" in kl or
        "context_refiner" in kl or "cap_embedder" in kl
    )


@torch.inference_mode()
def turbo_convert_inplace(
    A: dict, B: dict, C: dict, resolver,
    *, deturbo: bool,
    vae_key: str,
    bake_vae_enabled: bool,
    fine=None,
):
    def allow_vae(k: str) -> bool:
        return bake_vae_enabled or (vae_key not in k)

    keys = set(A.keys()) | (set(B.keys()) & set(C.keys()))

    for k in tqdm(keys, desc=("DeTurbo" if deturbo else "Turbo") + " converting..."):
        tb = B.get(k, None)
        tc = C.get(k, None)

        if not (isinstance(tb, torch.Tensor) and isinstance(tc, torch.Tensor)):
            continue
        if tb.shape != tc.shape:
            continue

        if not allow_vae(k):
            continue

        ent = resolver(k)
        if ent is None:
            continue
        _, cur_a, _ = ent
        a = float(cur_a)
        if a == 0.0:
            continue

        ta = A.get(k, None)

        if _turbo_force_copy_key(k) or (not tb.is_floating_point()) or (not tc.is_floating_point()):
            tgt = tc if deturbo else tb
            if isinstance(ta, torch.Tensor) and ta.shape == tgt.shape and ta.is_floating_point() and tgt.is_floating_point():
                out = torch.lerp(ta.to(torch.float32), tgt.to(torch.float32), a).to(ta.dtype)
            else:
                out = tgt
            A[k] = _finetune_inplace(k, out, fine) if fine else out
            continue

        s = _scalar_ls_scale(tb, tc)
        hi = 6.0 if deturbo and _is_cond_sensitive_key(k) else 4.0
        s = float(np.clip(s, 0.25, hi))
        invs = 1.0 / max(s, 1e-6)

        if isinstance(ta, torch.Tensor) and ta.is_floating_point() and ta.shape == tb.shape:
            A32 = ta.detach().to(torch.float32)
        else:
            A32 = (tc.detach().to(torch.float32) if deturbo else tb.detach().to(torch.float32))

        B32 = tb.detach().to(torch.float32)
        C32 = tc.detach().to(torch.float32)

        if deturbo:
            # A' = A*(1-a + a*(1/s)) + a*(C - B/s)
            out32 = A32.mul(1.0 - a + a * invs).add_(C32 - B32 * invs, alpha=a)
        else:
            # A' = A*(1-a + a*s) + a*(B - s*C)
            out32 = A32.mul(1.0 - a + a * s).add_(B32 - C32 * s, alpha=a)
            
        def _soft_match_mean_std(out32: torch.Tensor, ref32: torch.Tensor, strength: float = 0.5, eps: float = 1e-6):
            varO, meanO = torch.var_mean(out32, unbiased=False)
            varR, meanR = torch.var_mean(ref32, unbiased=False)
            stdO = varO.sqrt().clamp_min(eps)
            stdR = varR.sqrt().clamp_min(eps)
            normed = (out32 - meanO) / stdO
            matched = normed * stdR + meanR
            return torch.lerp(out32, matched, float(strength))
        
        if deturbo and _is_cond_sensitive_key(k) and (not _is_small_or_norm_or_bias(k, tb)):
            COND_DAMP = 0.35 
            out32 = C32 + (out32 - C32) * COND_DAMP

            out32 = _soft_match_mean_std(out32, C32, strength=0.5)

        out = out32.to(ta.dtype if isinstance(ta, torch.Tensor) and ta.is_floating_point() else tb.dtype)
        A[k] = _finetune_inplace(k, out, fine) if fine else out

    fill = C if deturbo else B
    for k, v in fill.items():
        if k in A:
            continue
        if not allow_vae(k):
            continue
        A[k] = v

    return A
