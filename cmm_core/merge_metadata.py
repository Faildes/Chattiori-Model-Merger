"""Stateless merge metadata helpers."""
from __future__ import annotations

from collections import OrderedDict
import json
import numpy as np
import os
import re
import torch


def _json_safe(v):
    """Return a JSON-serializable representation for merge metadata."""
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, torch.Tensor):
        if v.numel() <= 256:
            return v.detach().cpu().tolist()
        return {"tensor_shape": list(v.shape), "dtype": str(v.dtype)}
    if isinstance(v, (list, tuple, set)):
        return [_json_safe(x) for x in v]
    if isinstance(v, OrderedDict):
        return {str(k): _json_safe(val) for k, val in v.items()}
    if isinstance(v, dict):
        return {str(k): _json_safe(val) for k, val in v.items()}
    return str(v)


def _meta_text(v):
    if v is None:
        return None
    if isinstance(v, str):
        return v if v != "" else None
    return json.dumps(_json_safe(v), ensure_ascii=False, default=str)


def _path_basename(v: str):
    t = str(v).rstrip("/\\")
    name = os.path.basename(t)
    return name or "<local_path_redacted>"


def _looks_like_local_path(v: str) -> bool:
    if not isinstance(v, str) or not v:
        return False
    if v.startswith(("http://", "https://", "hf://")):
        return False
    return (
        os.path.isabs(v)
        or v.startswith("~")
        or v.startswith("\\\\")
        or re.match(r"^[A-Za-z]:[\\/]", v) is not None
    )


def _sanitize_local_paths(v):
    """Remove author-identifying local paths from metadata payloads."""
    if isinstance(v, str):
        return _path_basename(v) if _looks_like_local_path(v) else v
    if isinstance(v, (list, tuple)):
        return [_sanitize_local_paths(x) for x in v]
    if isinstance(v, dict):
        out = {}
        for k, val in v.items():
            lk = str(k).lower()
            if isinstance(val, str) and ("path" in lk or lk in {"file", "filename", "source"}):
                out[k] = _path_basename(val) if _looks_like_local_path(val) else val
            else:
                out[k] = _sanitize_local_paths(val)
        return out
    return v


def _sanitize_info_local_paths(info):
    if info is None:
        return info
    for attr in ("path", "file", "filename", "source", "source_path", "model_path", "cache_path"):
        if hasattr(info, attr):
            try:
                setattr(info, attr, _sanitize_local_paths(getattr(info, attr)))
            except Exception:
                pass
    for attr in ("metadata", "extra_info", "parent_models"):
        if hasattr(info, attr):
            try:
                setattr(info, attr, _sanitize_local_paths(getattr(info, attr)))
            except Exception:
                pass
    return info


def _coerce_json_dict(v):
    if v is None:
        return {}
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        try:
            parsed = json.loads(v)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}
