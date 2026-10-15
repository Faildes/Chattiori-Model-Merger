"""Lora budget services."""
from __future__ import annotations

from .lora_plan import _effective_ratio_for_target
from .lora_plan import _weight_index_for_target_key
from .lora_spec import _is_float
from .lora_spec import parse_ratio_spec


def _parse_budget_spec(s: str, nblocks: int):
    """
    returns ("off", None) or ("zones", [vals...]) or ("ratio", (g, weights, deep))
    zones:
      "a:b" or "a:b:c" with floats, applied by block index split
    ratio:
      reuse parse_ratio_spec (e.g. "0.18", "0.18,[...]", "[...]" etc)
    """
    if not s:
        return ("off", None)
    t = s.strip()
    if (":" in t) and ("[" not in t) and ("{" not in t):
        parts = [p.strip() for p in t.split(":")]
        if parts and all(_is_float(p) for p in parts):
            vals = [float(p) for p in parts]
            if len(vals) in (2, 3):
                return ("zones", vals)

    g, weights, deep = parse_ratio_spec(t, nblocks)
    return ("ratio", (float(g), list(weights), list(deep)))


def _budget_for_target(
    target_key: str,
    *,
    spec,
    blockids: list[str],
    arch: dict,
) -> float:
    kind, payload = spec
    if kind == "off" or payload is None:
        return 0.0

    wi = _weight_index_for_target_key(target_key, blockids, arch=arch)
    n = max(1, len(blockids))

    if kind == "zones":
        vals = payload
        if len(vals) == 2:
            cut = n // 2
            return float(vals[0] if wi < cut else vals[1])
        else:
            cut1 = n // 3
            cut2 = (2 * n) // 3
            if wi < cut1:   return float(vals[0])
            if wi < cut2:   return float(vals[1])
            return float(vals[2])

    # ratio-like
    g, weights, deep = payload
    return float(_effective_ratio_for_target(
        target_key,
        g=g, weights=weights, deep=deep,
        blockids=blockids,
        arch=arch,
    ))
