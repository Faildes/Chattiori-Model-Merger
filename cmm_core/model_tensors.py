"""Model tensors services."""
from __future__ import annotations

from .cache import normalize_path as _normalize_path_impl
from pathlib import Path
from typing import Any
from typing import Optional
import os
import torch


def _normalize_path(path: str | os.PathLike[str] | None) -> str | None:
    if path is None:
        return None
    text = os.fspath(path)
    if _normalize_path_impl is not None:
        return _normalize_path_impl(text)
    return os.path.normpath(os.path.expanduser(text))


def _infer_name_from_path(path: str | None) -> Optional[str]:
    if not path:
        return None
    return Path(path).stem


def _infer_format_from_path(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext == ".ckpt":
        return "ckpt"
    if ext in {".safetensors", ".sft"}:
        return "safetensors"
    raise ValueError(f"Unsupported file extension: {ext}")


def _sanitize_theta(theta: dict[str, Any], *, device: str = "cpu") -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, value in theta.items():
        if not isinstance(key, str):
            continue
        if isinstance(value, torch.Tensor):
            out[key] = value.detach().to(device)
            continue
        try:
            out[key] = torch.as_tensor(value, device=device)
        except Exception:
            continue
    return out


def _clone_theta(theta: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in theta.items() if isinstance(v, torch.Tensor)}


def _make_theta_cpu_contiguous(theta: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, value in theta.items():
        out[key] = value.detach().to("cpu").contiguous()
    return out


def _make_theta_cpu_contiguous_inplace(theta: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    for key in list(theta.keys()):
        value = theta[key]
        theta[key] = value.detach().to("cpu").contiguous()
    return theta


def _cast_theta_inplace(
    theta: dict[str, torch.Tensor],
    *,
    save_half: bool = False,
    save_quarter: bool = False,
    save_bhalf: bool = False,
) -> dict[str, torch.Tensor]:
    quarter_dtype = getattr(torch, "float8_e4m3fn", None)
    use_quarter = bool(save_quarter and quarter_dtype is not None)
    for key in list(theta.keys()):
        value = theta[key]
        if not isinstance(value, torch.Tensor):
            continue
        if not value.is_floating_point():
            theta[key] = value.detach()
        elif use_quarter:
            theta[key] = value.detach().to(dtype=quarter_dtype)
        elif save_bhalf:
            theta[key] = value.detach().to(dtype=torch.bfloat16)
        elif save_half:
            theta[key] = value.detach().to(dtype=torch.float16)
        else:
            theta[key] = value.detach()
    return theta


def _cast_theta(
    theta: dict[str, torch.Tensor],
    *,
    save_half: bool = False,
    save_quarter: bool = False,
    save_bhalf: bool = False,
    save_int8: bool = False,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}

    quarter_dtype = getattr(torch, "float8_e4m3fn", None)
    use_quarter = bool(save_quarter and quarter_dtype is not None)

    for key, value in theta.items():
        if not value.is_floating_point():
            out[key] = value.detach()
            continue

        if use_quarter:
            out[key] = value.detach().to(dtype=quarter_dtype)
        elif save_bhalf:
            out[key] = value.detach().to(dtype=torch.bfloat16)
        elif save_half:
            out[key] = value.detach().to(dtype=torch.float16)
        else:
            out[key] = value.detach()
    return out


def _dtype_summary(theta: dict[str, torch.Tensor]) -> dict[str, int]:
    counter: dict[str, int] = {}
    for value in theta.values():
        if not isinstance(value, torch.Tensor):
            continue
        name = str(value.dtype).replace("torch.", "")
        counter[name] = counter.get(name, 0) + 1
    return counter


def _infer_quantization(theta: dict[str, torch.Tensor]) -> Optional[str]:
    dtypes = {str(v.dtype).replace("torch.", "") for v in theta.values() if isinstance(v, torch.Tensor)}
    if not dtypes:
        return None
    if "int8" in dtypes or "uint8" in dtypes:
        return "int8"
    if any(dt.startswith("float8") for dt in dtypes):
        return "fp8"
    if dtypes == {"float16"}:
        return "f16"
    if dtypes == {"bfloat16"}:
        return "bf16"
    if dtypes == {"float32"}:
        return "f32"
    return ",".join(sorted(dtypes))
