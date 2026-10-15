"""Lora plan services."""
from __future__ import annotations

from .architecture import blockfromkey
from .lora_anima import anima_resolve_target_any
from .lora_anima import anima_resolve_targets_compatible
from .lora_krea2 import krea2_resolve_target_any
from .lora_sd import convert_diffusers_name_to_compvis
from .lora_sd import resolve_sdxl_te2_target_any
from .lora_sd import resolve_sdxl_textenc_direct_target_any
from .lora_zimage import zimage_resolve_target
from .ratios import elementals2
import torch


@torch.inference_mode()
def build_apply_plan(main_keys, *, arch: dict, mlv2: bool, keymap: dict, theta_0: dict | None = None, anima_compat: dict | None = None):
    plan = []
    for k in main_keys:
        down_k, up_k, alpha_k = parse_lora_key(k)
        if down_k is None:
            continue

        if arch.get("XL", False):
            tgt, part = resolve_sdxl_textenc_direct_target_any(down_k, keymap)
            if tgt is not None:
                kind = "fused" if part in ("q", "k", "v") else "std"
                plan.append((kind, down_k, up_k, alpha_k, tgt, part))
                continue

            tgt, part = resolve_sdxl_te2_target_any(down_k, keymap)
            if tgt is not None:
                plan.append(("fused", down_k, up_k, alpha_k, tgt, part))
                continue

        if arch.get("ZI", False):
            tgt, part = zimage_resolve_target(down_k)
            if tgt is not None:
                plan.append(("zi", down_k, up_k, alpha_k, tgt, part))
            continue

        if arch.get("K2", False):
            if theta_0 is None:
                continue
            tgt = krea2_resolve_target_any(down_k, theta_0)
            if tgt is None:
                continue
            plan.append(("std", down_k, up_k, alpha_k, tgt, None))
            continue

        if arch.get("AM", False):
            if theta_0 is None:
                continue
            if anima_compat is not None:
                for tgt, factor in anima_resolve_targets_compatible(down_k, theta_0, anima_compat):
                    plan.append(("std", down_k, up_k, alpha_k, tgt, None, factor))
            else:
                tgt = anima_resolve_target_any(down_k, theta_0)
                if tgt is not None:
                    plan.append(("std", down_k, up_k, alpha_k, tgt, None))
            continue

        full = convert_diffusers_name_to_compvis(down_k, mlv2)
        msd  = full.split(".", 1)[0]
        if arch.get("XL", False):
            msd = msd.replace("lora_unet", "diffusion_model").replace("lora_te1_text_model", "0_transformer_text_model")

        wkey = keymap.get(msd)
        if wkey is None:
            continue
        plan.append(("std", down_k, up_k, alpha_k, wkey, None))
    return plan


def _weight_index_for_target_key(target_key: str, blockids: list[str], *, arch: dict) -> int:
    left, right = blockfromkey(target_key, arch=arch)

    if right in blockids:
        return blockids.index(right)
    if left in blockids:
        return blockids.index(left)

    return 0


def _effective_ratio_for_target(
    target_key: str,
    *,
    g: float,
    weights: list[float],
    deep: list[str],
    blockids: list[str],
    arch: dict,
) -> float:
    wi = _weight_index_for_target_key(target_key, blockids, arch=arch)
    base = weights[wi] if (weights and wi < len(weights)) else (weights[0] if weights else 1.0)
    r0 = float(g) * float(base)

    r = elementals2(
        target_key, wi, deep, r0,
        blockids=blockids,
        arch=arch,
    )
    return float(r)


def _build_keymap(sd: dict):
    km = {}
    for k in sd.keys():
        if ("model" not in k) and ("text_encoders" not in k) and ("vae" not in k) and ("first_stage_model" not in k):
            continue

        sk = k.replace(".", "_").replace("_weight", "")

        if "conditioner_embedders_" in sk:
            km[sk.split("conditioner_embedders_", 1)[1]] = k

        elif "wrapped_" in sk:
            km[sk.split("wrapped_", 1)[1]] = k

        elif "text_encoders_" in sk:
            parts = sk.split("text_encoders_", 1)
            if len(parts) == 2:
                km[parts[1]] = k

        elif "model_" in sk:
            km[sk.split("model_", 1)[1]] = k

    return km


def _normalize_blocks(blocks):
    out = []
    for b in blocks or []:
        out.append([b] if isinstance(b, str) else list(b))
    return out


def _find_block_index(full: str, msd: str, blocks_norm: list[list[str]]) -> int:
    for i, aliases in enumerate(blocks_norm):
        for a in aliases:
            if (a in full) or (a in msd):
                return i
    return 0


def _iter_lora_down_keys(sd: dict):
    for k in sd.keys():
        if ("lora_A" in k) or ("lora_down" in k):
            yield k


def _pair_from_down_key(down_k: str):
    if "lora_A" in down_k:
        up_k    = down_k.replace("lora_A", "lora_B")
        alpha_k = down_k.replace("lora_A", "alpha")
        return down_k, up_k, alpha_k
    if "lora_down" in down_k:
        up_k    = down_k.replace("lora_down", "lora_up")
        alpha_k = down_k.replace("lora_down", "alpha")
        return down_k, up_k, alpha_k
    return None, None, None


_conv_cache = {}  # (is_sd2, key) -> full


def convert_diffusers_name_to_compvis_cached(key: str, is_sd2: bool) -> str:
    ck = (bool(is_sd2), key)
    v = _conv_cache.get(ck)
    if v is not None:
        return v
    v = convert_diffusers_name_to_compvis(key, is_sd2)
    if len(_conv_cache) > 200000:
        _conv_cache.clear()
    _conv_cache[ck] = v
    return v


def parse_lora_key(k: str):
    if "lora_A" in k:
        down = k
        up   = k.replace("lora_A", "lora_B")
        alpha = k.replace("lora_A", "alpha")
        return down, up, alpha

    if "lora_down" in k:
        down = k
        up   = k.replace("lora_down", "lora_up")
        alpha = k.replace("lora_down", "alpha")
        return down, up, alpha

    return None, None, None


def _is_text_encoder_lora_key(down_k: str, target_key: str | None = None) -> bool:
    s = down_k
    if target_key:
        s = s + " " + target_key
    s = s.lower()
    # kohya/diffusers/flux-ish
    return (
        "lora_te" in s or
        "text_model" in s or
        "text_encoder" in s or
        "text_encoders" in s or
        "transformer_text_model" in s or
        "conditioner" in s or
        "clip" in s
    )
