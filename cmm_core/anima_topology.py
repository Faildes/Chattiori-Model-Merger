"""Anima topology definitions."""
from __future__ import annotations

from .block_tables import ANIMA28_TO_40
from .block_tables import ANIMA29_BLOCK_COUNT
from .block_tables import ANIMA29_INSERTED_TO_SOURCE
from .block_tables import ANIMA40_TO_28
from .block_tables import ANIMA_BASE_BLOCK_COUNT
from .block_tables import BLOCKIDAM28
from .block_tables import BLOCKIDAM29
from .block_tables import LBLOCKS_AM28
from .block_tables import LBLOCKS_AM29
from typing import Any
import numpy as np
import re
import torch


_ANIMA_MAIN_BLOCK_RE = re.compile(
    r"^(?P<prefix>(?:model\.diffusion_model\.|diffusion_model\.|net\.)?)blocks\.(?P<index>\d+)\.(?P<suffix>.+)$"
)


_ANIMA29_ZERO_SUFFIXES = {
    "adaln_modulation_self_attn.2.weight",
    "adaln_modulation_cross_attn.2.weight",
    "adaln_modulation_mlp.2.weight",
    "self_attn.output_proj.weight",
    "cross_attn.output_proj.weight",
    "mlp.layer2.weight",
}


def detect_anima_block_count(theta_or_keys) -> int:
    """Return the native Anima main-block count visible in a state dict/key set.

    LLM-adapter blocks are intentionally excluded.  Both supported diffusion
    prefixes (``net.`` and ``model.diffusion_model.``) plus the historical
    unwrapped forms are accepted.
    """
    keys = theta_or_keys.keys() if hasattr(theta_or_keys, "keys") else theta_or_keys
    idxs = set()
    for key in keys:
        m = _ANIMA_MAIN_BLOCK_RE.match(str(key))
        if m:
            idxs.add(int(m.group("index")))
    if not idxs:
        return 0
    # Main blocks are contiguous in both Anima variants.  max+1 also works for
    # partial LoRA packs that include the final/highest block.
    return max(idxs) + 1


def anima_blockids_for_arch(arch: dict) -> list[str]:
    """Return the output-topology block list while keeping Base Model=Anima."""
    return BLOCKIDAM29 if bool(arch.get("AM29", False)) else BLOCKIDAM28


def anima_lblocks_for_arch(arch: dict):
    """Return checkpoint/LoRA key buckets matching the native Anima depth."""
    return LBLOCKS_AM29 if bool(arch.get("AM29", False)) else LBLOCKS_AM28


def _anima_rekey_block(key: str, new_index: int) -> str:
    m = _ANIMA_MAIN_BLOCK_RE.match(key)
    if not m:
        return key
    return f"{m.group('prefix')}blocks.{int(new_index)}.{m.group('suffix')}"


def remap_anima_theta(theta: dict, target_block_count: int) -> tuple[dict, dict]:
    """Map Anima-base <-> Anima-2.9B without changing the family identity.

    28 -> 40 follows the published expansion manifest: original blocks keep
    their order in the non-inserted slots; each inserted block aliases the
    specified neighbouring source block except the six residual-output tensors
    that are materialized as zeros.  Sharing the unchanged tensor objects keeps
    the compatibility conversion memory-light.

    40 -> 28 drops the inserted slots and restores the original 28-block order.
    This direction is necessarily lossy because a 28-block output cannot retain
    the twelve additional trained blocks.
    """
    target_block_count = int(target_block_count)
    source_block_count = detect_anima_block_count(theta)
    if source_block_count == target_block_count or source_block_count not in {ANIMA_BASE_BLOCK_COUNT, ANIMA29_BLOCK_COUNT}:
        return theta, {
            "source_blocks": source_block_count,
            "target_blocks": target_block_count,
            "changed": False,
        }
    if target_block_count not in {ANIMA_BASE_BLOCK_COUNT, ANIMA29_BLOCK_COUNT}:
        return theta, {
            "source_blocks": source_block_count,
            "target_blocks": target_block_count,
            "changed": False,
        }

    non_blocks = {}
    blocks: dict[int, list[tuple[str, str, Any]]] = {}
    for key, value in theta.items():
        m = _ANIMA_MAIN_BLOCK_RE.match(key)
        if not m:
            non_blocks[key] = value
            continue
        idx = int(m.group("index"))
        blocks.setdefault(idx, []).append((key, m.group("suffix"), value))

    out = dict(non_blocks)
    zeroed = 0
    if source_block_count == ANIMA_BASE_BLOCK_COUNT and target_block_count == ANIMA29_BLOCK_COUNT:
        # Existing 28 blocks -> their preserved positions in the 40-block model.
        for old_idx, new_idx in ANIMA28_TO_40.items():
            for key, _suffix, value in blocks.get(old_idx, ()):
                out[_anima_rekey_block(key, new_idx)] = value

        # Inserted blocks are deep-copy equivalents at initialization.  For
        # merge-time reading we can alias unchanged tensors, only allocating the
        # exact residual-output tensors that the manifest zeroed.
        for new_idx, old_src_idx in ANIMA29_INSERTED_TO_SOURCE.items():
            for key, suffix, value in blocks.get(old_src_idx, ()):
                new_key = _anima_rekey_block(key, new_idx)
                if suffix in _ANIMA29_ZERO_SUFFIXES and isinstance(value, torch.Tensor):
                    out[new_key] = torch.zeros_like(value)
                    zeroed += 1
                else:
                    out[new_key] = value
        direction = "28->40"
    else:
        # Recover the original 28-block spine by discarding inserted slots.
        for new_idx, old_idx in ANIMA40_TO_28.items():
            for key, _suffix, value in blocks.get(new_idx, ()):
                out[_anima_rekey_block(key, old_idx)] = value
        direction = "40->28"

    return out, {
        "source_blocks": source_block_count,
        "target_blocks": target_block_count,
        "changed": True,
        "direction": direction,
        "zeroed_tensors": zeroed,
    }


def remap_anima_weights(weights, target_block_count: int):
    """Map legacy/canonical Anima block weights by manifest positions, not interpolation."""
    if weights is None:
        return None
    w = list(weights)
    target_block_count = int(target_block_count)
    target_len = target_block_count + 1  # main blocks + VAE (BASE is scalar alpha)
    if len(w) == target_len:
        return w

    # Legacy Anima: L00..L27 + VAE -> canonical 2.9B L00..L39 + VAE.
    if len(w) == ANIMA_BASE_BLOCK_COUNT + 1 and target_block_count == ANIMA29_BLOCK_COUNT:
        old_layers, vae = w[:-1], w[-1]
        new_layers = [0.0] * ANIMA29_BLOCK_COUNT
        for old_idx, new_idx in ANIMA28_TO_40.items():
            new_layers[new_idx] = old_layers[old_idx]
        for new_idx, old_src_idx in ANIMA29_INSERTED_TO_SOURCE.items():
            new_layers[new_idx] = old_layers[old_src_idx]
        return new_layers + [vae]

    # Canonical/superset Anima: select the original spine for a 28-block output.
    if len(w) == ANIMA29_BLOCK_COUNT + 1 and target_block_count == ANIMA_BASE_BLOCK_COUNT:
        layers40, vae = w[:-1], w[-1]
        layers28 = [layers40[ANIMA28_TO_40[i]] for i in range(ANIMA_BASE_BLOCK_COUNT)]
        return layers28 + [vae]

    # Preserve previous permissive behaviour for unusual presets.
    if not w:
        return [0.0] * target_len
    x0 = np.arange(len(w))
    x1 = np.linspace(0, len(w) - 1, target_len)
    return np.interp(x1, x0, np.asarray(w, dtype=np.float64)).tolist()
