"""Stateless merge validation helpers."""
from __future__ import annotations

import numpy as np


def _require_live_model(model, label: str, option: str):
    if model is None or not getattr(model, "has_tensors", False):
        raise SystemExit(
            f"{option} requires live tensors for {label}. "
            "The selected merge mode may already have consumed that model; "
            "disable the conflicting difference option or choose a compatible mode."
        )
    return model


def _fit_weights_to_len(w, target_len: int):
    if w is None:
        return None
    w = list(w)
    if not w:
        return [0.0] * target_len

    if len(w) != target_len:
        x0 = np.arange(len(w))
        x1 = np.linspace(0, len(w) - 1, target_len)
        w = np.interp(x1, x0, np.asarray(w, dtype=np.float64)).tolist()

    if len(w) > target_len:
        w = w[:target_len]
    elif len(w) < target_len:
        w += [w[-1]] * (target_len - len(w))
    return w
