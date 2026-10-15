"""Lora krea2 services."""
from __future__ import annotations

import re


def _krea2_strip_lora_suffix(key: str) -> str:
    base = str(key)
    for suffix in (".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight", ".down.weight", ".up.weight"):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if base.startswith(prefix):
            base = base[len(prefix):]
            break
    for prefix in ("lora_transformer_", "lora_unet_"):
        if base.startswith(prefix):
            tail = base[len(prefix):]
            # Common kohya-style Krea2 names. Preserve module tokens that
            # themselves contain underscores.
            m = re.match(r"blocks_(\d+)_(.+)$", tail)
            if m:
                idx, rest = m.groups()
                replacements = {
                    "attn_wq": "attn.wq", "attn_wk": "attn.wk", "attn_wv": "attn.wv",
                    "attn_wo": "attn.wo", "prenorm_scale": "prenorm.scale",
                }
                for src, dst in replacements.items():
                    if rest.startswith(src):
                        rest = dst + rest[len(src):].replace("_", ".")
                        break
                else:
                    rest = rest.replace("_", ".")
                return f"blocks.{idx}.{rest}"
            if tail.startswith("first_"):
                return "first." + tail[len("first_"):].replace("_", ".")
            if tail.startswith("last_"):
                return "last." + tail[len("last_"):].replace("_", ".")
            for root in ("tmlp_", "tproj_", "txtmlp_", "txtfusion_"):
                if tail.startswith(root):
                    return root[:-1] + "." + tail[len(root):].replace("_", ".")
    return base


def krea2_resolve_target_any(down_k: str, theta_0: dict) -> str | None:
    if not theta_0:
        return None
    base = _krea2_strip_lora_suffix(down_k)
    if base.endswith(".weight"):
        base = base[:-7]
    candidates = [
        base + ".weight",
        "model.diffusion_model." + base + ".weight",
        "diffusion_model." + base + ".weight",
        "transformer." + base + ".weight",
    ]
    for key in candidates:
        if key in theta_0:
            return key
    suffix = base + ".weight"
    hits = [k for k in theta_0.keys() if k.endswith(suffix)]
    return hits[0] if len(hits) == 1 else None
