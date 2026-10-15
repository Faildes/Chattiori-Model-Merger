"""Lora zimage services."""
from __future__ import annotations

from .lora_anima import anima_target_candidates_from_lora_down
from .lora_tensor import apply_lora_to_weight_inplace
import re
import torch


_ZI_LAYER_RE = re.compile(
    r"^(?:model\.)?diffusion_model\.layers\.(\d+)\.(.+)\.lora_(A|down)\.weight$"
)


_ZI_DOWN_SPLIT_RE = re.compile(r"^(.*)\.lora_(?:A|down)\.weight$")


_ZI_DOT_BASE_RE   = re.compile(r"^(?:model\.)?diffusion_model\.layers\.(\d+)\.(.+)$")


_ZI_US_BASE_RE    = re.compile(r"^(?:lora_(?:unet|diffusion_model)_)?layers_(\d+)_(.+)$")


_ZI_US2_BASE_RE   = re.compile(r"^diffusion_model_layers_(\d+)_(.+)$")


_ZI_NORM_RE = re.compile(r"[^a-z0-9]+")


def _zi_norm_tail(s: str) -> str:
    s = s.lower()
    s = s.replace("weight", "")
    return _ZI_NORM_RE.sub("", s)


def _zi_extract_layer_tail_from_downkey(down_k: str):
    m = _ZI_DOWN_SPLIT_RE.match(down_k)
    if not m:
        return None, None
    base = m.group(1)

    m2 = _ZI_DOT_BASE_RE.match(base)
    if m2:
        return int(m2.group(1)), m2.group(2)

    m3 = _ZI_US_BASE_RE.match(base)
    if m3:
        return int(m3.group(1)), m3.group(2)

    m4 = _ZI_US2_BASE_RE.match(base)
    if m4:
        return int(m4.group(1)), m4.group(2)

    return None, None


def _build_zi_layer_index(theta_0: dict):
    """
    layer -> { normalized_tail -> full_weight_key }
    weight key is: model.diffusion_model.layers.{i}.{tail}.weight
    """
    idx = {}
    prefix = "model.diffusion_model.layers."
    for k in theta_0.keys():
        if not (k.startswith(prefix) and k.endswith(".weight")):
            continue
        rest = k[len(prefix):]  # "{i}.{tail}.weight"
        p = rest.find(".")
        if p < 0:
            continue
        li = rest[:p]
        if not li.isdigit():
            continue
        layer = int(li)
        tail = rest[p + 1 : -len(".weight")]
        idx.setdefault(layer, {})[_zi_norm_tail(tail)] = k
    return idx


def zimage_resolve_target_any(down_k: str, zi_index: dict):
    layer, tail = _zi_extract_layer_tail_from_downkey(down_k)
    if layer is None:
        return None, None

    m = zi_index.get(layer)
    if not m:
        return None, None

    t = tail
    tu = re.sub(r"[./]", "_", t).lower()

    if "attention" in tu and "to_q" in tu:
        k_sep = m.get(_zi_norm_tail("attention.to_q")) or m.get(_zi_norm_tail("attention_to_q"))
        if k_sep:
            return k_sep, None
        k_fused = m.get(_zi_norm_tail("attention.qkv")) or m.get(_zi_norm_tail("attention_qkv"))
        if k_fused:
            return k_fused, "q"
        return None, None

    if "attention" in tu and "to_k" in tu:
        k_sep = m.get(_zi_norm_tail("attention.to_k")) or m.get(_zi_norm_tail("attention_to_k"))
        if k_sep:
            return k_sep, None
        k_fused = m.get(_zi_norm_tail("attention.qkv")) or m.get(_zi_norm_tail("attention_qkv"))
        if k_fused:
            return k_fused, "k"
        return None, None

    if "attention" in tu and "to_v" in tu:
        k_sep = m.get(_zi_norm_tail("attention.to_v")) or m.get(_zi_norm_tail("attention_to_v"))
        if k_sep:
            return k_sep, None
        k_fused = m.get(_zi_norm_tail("attention.qkv")) or m.get(_zi_norm_tail("attention_qkv"))
        if k_fused:
            return k_fused, "v"
        return None, None

    if "attention" in tu and ("to_out" in tu or tu.endswith("_out")):
        for cand in ("attention.out", "attention.to_out.0", "attention.to_out", "attention_out", "attention_to_out_0"):
            kk = m.get(_zi_norm_tail(cand))
            if kk:
                return kk, None

    kk = m.get(_zi_norm_tail(t))
    if kk:
        return kk, None
    kk = m.get(_zi_norm_tail(tu))
    if kk:
        return kk, None

    return None, None


def _am_target_key_from_lora_down(down_k: str) -> str | None:
    cands = anima_target_candidates_from_lora_down(down_k)
    return cands[0] if cands else None


def zimage_resolve_target(down_k: str):
    """
    return (target_weight_key_in_theta0, part) where part in {None,'q','k','v'}
    """
    m = _ZI_LAYER_RE.match(down_k)
    if not m:
        return None, None

    layer = int(m.group(1))
    tail  = m.group(2)  # e.g. "attention.to_q" / "feed_forward.w1" / "adaLN_modulation.0" etc

    part = None

    # attention mapping
    if tail.startswith("attention.to_out.0"):
        # to_out.0 -> out
        tgt_tail = tail.replace("attention.to_out.0", "attention.out")
    elif tail.startswith("attention.to_q"):
        tgt_tail = tail.replace("attention.to_q", "attention.qkv")
        part = "q"
    elif tail.startswith("attention.to_k"):
        tgt_tail = tail.replace("attention.to_k", "attention.qkv")
        part = "k"
    elif tail.startswith("attention.to_v"):
        tgt_tail = tail.replace("attention.to_v", "attention.qkv")
        part = "v"
    else:
        tgt_tail = tail

    target = f"model.diffusion_model.layers.{layer}.{tgt_tail}.weight"
    return target, part


@torch.inference_mode()
def apply_zimage_lora_to_weight(
    W: torch.Tensor,
    part: str | None,
    up: torch.Tensor,
    down: torch.Tensor,
    alpha,
    ratio: float,
) -> torch.Tensor | None:
    if W is None or (not isinstance(W, torch.Tensor)):
        return None

    if down.ndim < 2 or up.ndim < 2 or down.shape[0] == 0 or up.shape[1] != down.shape[0]:
        raise ValueError("Invalid ZImage LoRA rank or factor dimensions")
    if part is not None and part not in {"q", "k", "v"}:
        raise ValueError(f"Unknown fused QKV part: {part}")
    rank = int(down.size(0))
    a = alpha
    if isinstance(a, torch.Tensor):
        a = float(a.item())
    a = float(rank if a is None else a)

    scale = (a / float(rank))
    alpha_mm = float(ratio) * scale

    orig_dtype = W.dtype
    compute_dtype = torch.float32 if (W.device.type == "cpu") else orig_dtype

    Wc = W.to(dtype=compute_dtype)
    uc = up.to(device=W.device, dtype=compute_dtype)
    dc = down.to(device=W.device, dtype=compute_dtype)

    if Wc.ndim != 2:
        apply_lora_to_weight_inplace(Wc, uc, dc, scale, ratio=float(ratio))
    else:
        if part is None:
            Wc.addmm_(uc, dc, beta=1.0, alpha=alpha_mm)
        else:
            d = int(uc.shape[0])
            off = {"q": 0, "k": d, "v": 2 * d}[part]

            if tuple(Wc.shape) == (3 * d, int(dc.shape[1])):
                view = Wc.narrow(0, off, d)
                view.addmm_(uc, dc, beta=1.0, alpha=alpha_mm)
            elif tuple(Wc.shape) == (int(dc.shape[1]), 3 * d):
                view = Wc.narrow(1, off, d)
                view.addmm_(dc.T, uc.T, beta=1.0, alpha=alpha_mm)
            else:
                raise ValueError(
                    f"Unsupported fused QKV shape {tuple(Wc.shape)} for "
                    f"LoRA factors {tuple(uc.shape)}, {tuple(dc.shape)}"
                )

    if compute_dtype != orig_dtype:
        Wc = Wc.to(orig_dtype)

    return Wc
