"""Precision services."""
from __future__ import annotations

from .block_tables import BNB
from .block_tables import QTYPES
from tqdm.auto import tqdm
from typing import Any
import base64
import json
import os
import torch
import zlib


try:
    FP8_E4M3 = getattr(torch, "float8_e4m3fn", None)
    FP8_E5M2 = getattr(torch, "float8_e5m2", None)
    FP8_DTYPES = tuple(d for d in (FP8_E4M3, FP8_E5M2) if d is not None)
except Exception:
    FP8_E4M3 = FP8_E5M2 = None
    FP8_DTYPES = ()


FP_SET = {torch.float32, torch.float16, torch.float64, torch.bfloat16}


_SAVE_PRECISION_ALIASES = {
    "fp32": "fp32", "float32": "fp32", "full": "fp32", "single": "fp32", "32": "fp32",
    "fp16": "fp16", "float16": "fp16", "half": "fp16", "f16": "fp16", "16": "fp16",
    "bf16": "bf16", "bfloat16": "bf16", "bhalf": "bf16",
    "fp8": "fp8", "float8": "fp8", "quarter": "fp8", "f8": "fp8", "8f": "fp8",
    "int8": "int8", "i8": "int8", "s8": "int8",
}


_SAVE_PRECISION_CANONICAL = ("fp32", "fp16", "bf16", "fp8", "int8")


def normalize_save_precision(value) -> str:
    """Return a canonical save precision name accepted by every CLI entry point."""
    key = str(value if value is not None else "fp32").strip().lower().replace("-", "").replace("_", "")
    canonical = _SAVE_PRECISION_ALIASES.get(key)
    if canonical is None:
        aliases = "fp32/float32/full, fp16/float16/half, bf16/bfloat16/bhalf, fp8/float8/quarter, int8/i8"
        raise ValueError(f"Unknown save precision '{value}'. Supported values and aliases: {aliases}.")
    return canonical


def configure_save_precision(args):
    """Normalize args.save_precision and populate internal compatibility booleans."""
    precision = normalize_save_precision(getattr(args, "save_precision", "fp32"))
    args.save_precision = precision
    args.save_half = precision == "fp16"
    args.save_bhalf = precision == "bf16"
    args.save_quarter = precision == "fp8"
    args.save_int8 = precision == "int8"
    return precision


_INT8_SCHEME_KEY = "chattiori_int8_scheme"


_INT8_SCALES_KEY = "chattiori_int8_scales"


_INT8_SCHEME = "symmetric_per_tensor_v1"


_INT8_METADATA_KEYS = {_INT8_SCHEME_KEY, _INT8_SCALES_KEY}


def _encode_int8_scales(scales: dict[str, float]) -> str:
    payload = json.dumps(scales, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(payload, level=9)).decode("ascii")


def _metadata_candidates(metadata: Any):
    if not isinstance(metadata, dict):
        return
    yield metadata
    nested = metadata.get("metadata")
    if isinstance(nested, dict):
        yield nested
    unified = metadata.get("unified_model_info")
    if isinstance(unified, str):
        try:
            unified = json.loads(unified)
        except Exception:
            unified = None
    if isinstance(unified, dict):
        yield unified
        nested_meta = unified.get("metadata")
        if isinstance(nested_meta, dict):
            yield nested_meta


def _decode_int8_scales(metadata: Any) -> dict[str, float]:
    encoded = None
    scheme = None
    for candidate in _metadata_candidates(metadata):
        if encoded is None and candidate.get(_INT8_SCALES_KEY) is not None:
            encoded = candidate.get(_INT8_SCALES_KEY)
        if scheme is None and candidate.get(_INT8_SCHEME_KEY) is not None:
            scheme = candidate.get(_INT8_SCHEME_KEY)
    if not encoded:
        return {}
    if scheme not in (None, _INT8_SCHEME):
        raise ValueError(f"Unsupported Chattiori int8 scheme: {scheme}")
    try:
        raw = zlib.decompress(base64.b64decode(str(encoded))).decode("utf-8")
        data = json.loads(raw)
        return {str(k): float(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception as exc:
        raise ValueError("Invalid Chattiori int8 scale metadata") from exc


def _required_quantization_metadata(metadata: Any) -> dict[str, str]:
    for candidate in _metadata_candidates(metadata):
        scales = candidate.get(_INT8_SCALES_KEY)
        if scales:
            return {
                _INT8_SCHEME_KEY: str(candidate.get(_INT8_SCHEME_KEY) or _INT8_SCHEME),
                _INT8_SCALES_KEY: str(scales),
            }
    return {}


def _info_dict_without_large_quantization_metadata(info: Any) -> dict[str, Any]:
    data = info.to_dict()
    metadata = dict(data.get("metadata") or {})
    for key in _INT8_METADATA_KEYS:
        metadata.pop(key, None)
    data["metadata"] = metadata
    return data


def _quantize_int8_theta(theta: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    out: dict[str, torch.Tensor] = {}
    scales: dict[str, float] = {}
    for key, value in theta.items():
        value = value.detach()
        if not value.is_floating_point():
            out[key] = value.to("cpu").contiguous()
            continue
        work = torch.nan_to_num(value.float(), nan=0.0, posinf=0.0, neginf=0.0)
        max_abs = float(work.abs().max().item()) if work.numel() else 0.0
        scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
        quantized = torch.round(work / scale).clamp_(-127, 127).to(torch.int8)
        out[key] = quantized.to("cpu").contiguous()
        scales[key] = float(scale)
    return out, scales


def _quantize_int8_theta_inplace(theta: dict[str, torch.Tensor]) -> dict[str, float]:
    scales: dict[str, float] = {}
    for key in list(theta.keys()):
        value = theta[key].detach()
        if not value.is_floating_point():
            theta[key] = value.to("cpu").contiguous()
            continue
        # Expand only one tensor to fp32 at a time; replacing the entry lets the
        # previous tensor storage be reclaimed immediately.
        work = torch.nan_to_num(value.float(), nan=0.0, posinf=0.0, neginf=0.0)
        max_abs = float(work.abs().max().item()) if work.numel() else 0.0
        scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
        theta[key] = torch.round(work / scale).clamp_(-127, 127).to(torch.int8).cpu().contiguous()
        scales[key] = float(scale)
        del work
    return scales


def _normalize_int8_compute_dtype(value: Any = None) -> torch.dtype:
    """Resolve the temporary dtype used while merging Chattiori int8 models."""
    if isinstance(value, torch.dtype):
        if value in {torch.float16, torch.bfloat16, torch.float32}:
            return value
        raise ValueError(f"Unsupported int8 compute dtype: {value}")

    text = str(value or os.environ.get("CHATTIORI_INT8_COMPUTE_DTYPE", "fp16")).strip().lower()
    aliases = {
        "fp16": torch.float16, "float16": torch.float16, "half": torch.float16, "f16": torch.float16,
        "bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "bhalf": torch.bfloat16,
        "fp32": torch.float32, "float32": torch.float32, "full": torch.float32, "f32": torch.float32,
    }
    if text not in aliases:
        raise ValueError(f"Unsupported int8 compute precision '{text}'. Use fp16, bf16, or fp32.")
    return aliases[text]


def _dequantize_int8_theta(
    theta: dict[str, torch.Tensor], metadata: Any, *, device: str = "cpu", dtype: Any = None
) -> tuple[dict[str, torch.Tensor], bool, bool]:
    int8_keys = [
        k for k, v in theta.items()
        if isinstance(v, torch.Tensor) and v.dtype in {torch.int8, torch.uint8}
    ]
    if not int8_keys:
        return theta, False, False
    scales = _decode_int8_scales(metadata)
    used_scales = bool(scales)
    target_dtype = _normalize_int8_compute_dtype(dtype)
    out: dict[str, torch.Tensor] = {}
    for key, value in theta.items():
        if not isinstance(value, torch.Tensor) or value.dtype not in {torch.int8, torch.uint8}:
            out[key] = value
            continue
        scale = float(scales.get(key, 1.0))
        out[key] = value.to(device=device, dtype=target_dtype).mul_(scale)
    return out, True, used_scales


DTYPES = {torch.float32, torch.float64, torch.bfloat16}


def to_half(tensor, enable):
    return tensor.half() if enable and getattr(tensor, "dtype", None) in DTYPES else tensor


def upcast_fp8_state_dict(theta: dict, target_dtype: torch.dtype = torch.float16):
    if not FP8_DTYPES:
        return theta

    fp8_keys = []
    for k, v in theta.items():
        if isinstance(v, torch.Tensor) and v.dtype in FP8_DTYPES:
            fp8_keys.append(k)

    if not fp8_keys:
        return theta

    for k in tqdm(fp8_keys, total=len(fp8_keys), desc=f"Upcasting {len(fp8_keys)} fp8 tensors..."):
        theta[k] = theta[k].to(target_dtype)

    return theta


@torch.inference_mode()
def prepare_state_dict_for_save(
    theta: dict,
    args,
    *,
    arch: dict,
    vae_prefix: str | None,
    prune: bool = True,
    make_cpu: bool = True,
    make_contiguous: bool = True,
):
    # roots
    if arch.get("FLUX", False):
        cond_prefixes = ("clip.cond_stage_model.",)
    elif arch.get("XL", False):
        cond_prefixes = ("conditioner.",)
    elif arch.get("ZI", False):
        cond_prefixes = ("text_encoders.qwen3_4b.",)
    elif arch.get("AM", False):
        cond_prefixes = (
            "text_encoders.qwen3_06b.",
            "text_encoders.qwen3_06b_base.",
            "cond_stage_model.qwen3_06b.",
            "qwen3_06b.", "qwen3_06b_base.",
        )
    else:
        cond_prefixes = ("cond_stage_model.",)

    roots = (
        "model.diffusion_model.",
        "depth_model.",
        "first_stage_model.",
        "vae.",
        *cond_prefixes,
    )

    want_fp8  = bool(getattr(args, "save_quarter", False)) and bool(FP8_DTYPES)
    want_fp16 = bool(getattr(args, "save_half", False)) and not want_fp8
    want_bf16 = bool(getattr(args, "save_bhalf", False)) and not want_fp8

    fp8_dtype = FP8_E4M3 if FP8_E4M3 is not None else (FP8_E5M2 if FP8_E5M2 is not None else None)
    if want_fp8 and fp8_dtype is None:
        want_fp8 = False

    cpu = torch.device("cpu")
    
    key_list = list(theta.keys())

    for k in tqdm(key_list, desc="Preparing merged model for save...", unit="param"):
        v = theta.get(k, None)

        # prune
        if prune and ((".scale" in k and arch.get("ZI", False)) or ("pos_embedder" in k and arch.get("AM", False)) or (not any(k.startswith(r) for r in roots))):
            theta.pop(k, None)
            continue

        if not isinstance(v, torch.Tensor):
            continue

        # keep_ema
        if getattr(args, "keep_ema", False):
            k_ema = "model_ema." + k[6:].replace(".", "")
            v_ema = theta.get(k_ema, None)
            if isinstance(v_ema, torch.Tensor):
                v = v_ema

        # dtype
        is_vae = bool(vae_prefix) and k.startswith(vae_prefix)
        if (not is_vae) and v.is_floating_point():
            dt = v.dtype
            if want_fp8:
                if dt in FP_SET:
                    v = v.to(fp8_dtype)
            elif want_fp16:
                if dt in {torch.float32, torch.float64, torch.bfloat16, *FP8_DTYPES}:
                    v = v.to(torch.float16)
            elif want_bf16:
                if dt in {torch.float32, torch.float64, torch.float16, *FP8_DTYPES}:
                    v = v.to(torch.bfloat16)
            else:
                if dt in {torch.float16, torch.float64, torch.bfloat16, *FP8_DTYPES}:
                    v = v.to(torch.float32)

        v = v.detach()

        if make_cpu and v.device.type != "cpu":
            v = v.to(cpu, non_blocking=False)
        if make_contiguous and not v.is_contiguous():
            v = v.contiguous()

        theta[k] = v

    return theta


def qdtyper(sd):
    if any("fp4" in k for k in sd): return "fp4"
    if any("nf4" in k for k in sd): return "nf4"
    for v in sd.values():
        dt = getattr(v, "dtype", None)
        if dt is not None: return dt


def to_qdtype(sd1, sd2, qd1, qd2, device):
    t1 = t2 = torch.float16 if (qd1 in QTYPES and qd2 in QTYPES) else None
    if qd1 in QTYPES: sd1, _ = q_dequantize(sd1, qd1, device, t1)
    if qd2 in QTYPES: sd2, _ = q_dequantize(sd2, qd2, device, t2)
    return sd1, sd2


def maybe_to_qdtype(a, b, qa, qb, device, isflux: bool = True):
    return to_qdtype(a, b, qa, qb, device) if isflux and qa != qb else (a, b)


def _common_dtype(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
    dt = torch.promote_types(torch.promote_types(a.dtype, b.dtype), c.dtype)
    if dt in FP8_DTYPES:
        dt = torch.float16
    return dt


def q_dequantize(sd, qtype, device, dtype, setbnb=True):
    from bitsandbytes.functional import dequantize_4bit
    dels = []
    calc = "cuda:0" if torch.cuda.is_available() else ("mps:0" if torch.backends.mps.is_available() else "cpu")
    for k, v in list(sd.items()):
        qk = k + BNB + qtype
        if ("weight" in k) and ("weight." not in k) and (qk in sd):
            qs   = q_tensor_to_dict(sd[qk])
            out  = torch.empty(qs["shape"], device = calc)
            deq  = dequantize_4bit(v.to(calc), out = out,
                                   absmax = sd[k + ".absmax"].to(calc),
                                   blocksize = qs["blocksize"], quant_type = qs["quant_type"])
            sd[k] = deq.to(device, dtype) if dtype else deq.to(device)
            dels += [k + ".absmax", k + ".quant_map"] + ([qk] if setbnb else [])
        elif isinstance(v, torch.Tensor) and dtype:
            sd[k] = v.to(dtype)
    for k in dels: sd.pop(k, None)
    return sd, dtype


def q_tensor_to_dict(t):
    return json.loads(bytes(t.tolist()).decode("utf-8"))
