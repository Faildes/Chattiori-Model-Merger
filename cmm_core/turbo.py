"""Turbo delta transfer with explicit strengths and immutable reference models."""
from __future__ import annotations

import math
import torch
from tqdm.auto import tqdm

from .components import _component_prefix_map, _key_belongs_to_component
from .finetune import _finetune_inplace

# Keep these import names available to existing Utils consumers.
from .turbo_legacy import _scalar_ls_scale as _scalar_ls_scale
from .turbo_legacy import _is_cond_sensitive_key as _is_cond_sensitive_key
from .turbo_legacy import _turbo_force_copy_key as _turbo_force_copy_key


def _filter_state_dict_by_components(theta: dict, components: set[str], arch: dict):
    prefixes = [p for c in components for p in _component_prefix_map(arch).get(c, []) if p]
    if not prefixes:
        return {}, 0, len(theta)
    kept = {k: v for k, v in theta.items() if _key_belongs_to_component(k, prefixes)}
    return kept, len(kept), len(theta)


def _is_vae_tensor(key: str, vae_key: str) -> bool:
    prefixes = {"first_stage_model", "vae"}
    if vae_key:
        prefixes.add(vae_key.rstrip("."))
    return any(key == prefix or key.startswith(prefix + ".") for prefix in prefixes)


def _is_auxiliary_state(key: str) -> bool:
    """Scheduler buffers and EMA state are not transferable weight deltas."""
    return key.startswith((
        "alphas_cumprod", "betas", "posterior_", "sqrt_", "log_", "sigmas",
        "model_ema.", "model.model_ema.",
    )) or key.endswith("num_batches_tracked")


@torch.inference_mode()
def turbo_convert_inplace(
    A: dict, B: dict, C: dict, resolver,
    *, deturbo: bool,
    vae_key: str,
    bake_vae_enabled: bool,
    fine=None,
    arch: dict | None = None,
    method: str = "delta",
    report: dict | None = None,
):
    """Apply A + alpha*(B-C), or A - alpha*(B-C) for DeTurbo.

    B is the distilled/turbo checkpoint; C must be its actual training base.
    Only existing floating-point targets with three matching tensor shapes
    are updated. References, excluded components, missing keys and integer
    buffers are preserved. No least-squares scaling or statistical matching
    is used in the default method. A zero strength is an exact no-op.

    The explicit legacy method reproduces the earlier affine heuristic;
    it does not have the inverse or component-preservation guarantees above.
    """
    method = str(method).strip().lower()
    if method not in {"delta", "legacy"}:
        raise ValueError(f"Unknown turbo method: {method!r}; expected delta or legacy")
    if method == "legacy":
        from .turbo_legacy import turbo_convert_inplace as legacy_convert
        result = legacy_convert(A, B, C, resolver, deturbo=deturbo, vae_key=vae_key,
                                bake_vae_enabled=bake_vae_enabled, fine=fine)
        if report is not None:
            report.update(method="legacy", inverse_guarantee=False)
        return result

    stats = dict(method="delta", updated=0, zero_strength=0, excluded=0,
                 protected=0, missing_reference=0, shape_mismatch=0,
                 nonfloating_reference=0)
    targets = []
    selected = 0
    # Resolve and validate strengths before mutating A. The plan stores keys and
    # scalars only, without allocating checkpoint-sized tensor copies.
    for key, target in A.items():
        if (not isinstance(target, torch.Tensor) or not target.is_floating_point()
                or _is_auxiliary_state(key)
                or (not bake_vae_enabled and _is_vae_tensor(key, vae_key))):
            stats["protected"] += 1
            continue
        entry = resolver(key)
        if entry is None:
            stats["excluded"] += 1
            continue
        strength = float(entry[1])
        if not math.isfinite(strength):
            raise ValueError(f"Non-finite turbo strength for {key}: {strength}")
        if strength == 0.0:
            stats["zero_strength"] += 1
            continue
        selected += 1
        b, c = B.get(key), C.get(key)
        if not isinstance(b, torch.Tensor) or not isinstance(c, torch.Tensor):
            stats["missing_reference"] += 1
            continue
        if not b.is_floating_point() or not c.is_floating_point():
            stats["nonfloating_reference"] += 1
            continue
        if target.shape != b.shape or target.shape != c.shape:
            stats["shape_mismatch"] += 1
            continue
        targets.append((key, strength))

    if (selected and not targets) or (not targets and not stats["zero_strength"]):
        raise ValueError(f"No compatible floating-point turbo targets; check the model family, "
                         f"base/turbo pair and selected components. Details: {stats}")

    direction = -1.0 if deturbo else 1.0
    for key, strength in tqdm(targets, desc="DeTurbo delta" if deturbo else "Turbo delta"):
        target = A[key]
        dtype = torch.float64 if target.dtype == torch.float64 else torch.float32
        b = B[key].detach().to(device=target.device, dtype=dtype)
        c = C[key].detach().to(device=target.device, dtype=dtype)
        out = torch.add(target.detach().to(dtype=dtype), b - c,
                        alpha=direction * strength)
        if fine:
            out = _finetune_inplace(key, out, fine, arch=arch)
        out = out.to(dtype=target.dtype)
        if not bool(torch.isfinite(out).all()):
            raise FloatingPointError(f"Turbo produced a non-finite tensor: {key}; "
                                     "check source weights, strength and output precision")
        A[key] = out
        stats["updated"] += 1

    if report is not None:
        report.update(stats)
    return A
