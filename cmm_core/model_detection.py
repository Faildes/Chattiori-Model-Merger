"""Model detection services."""
from __future__ import annotations

from .architecture import detect_arch as _detect_arch_impl
from .model_tensors import _infer_name_from_path
from typing import Any
from typing import Optional
import os
import re
import torch


def _infer_model_type_from_theta(theta: dict[str, torch.Tensor]) -> str:
    if not theta:
        return "checkpoint"

    keys = list(theta.keys())
    lower_keys = [k.lower() for k in keys]

    if any(
        (
            "lora_" in k
            or ".lora_up." in k
            or ".lora_down." in k
            or ".hada_" in k
            or ".oft_" in k
            or ".dora_" in k
            or k.endswith(".alpha")
        )
        for k in lower_keys
    ):
        return "lora"

    vae_ratio = sum(k.startswith(("first_stage_model.", "vae.", "model.vae.")) for k in keys) / max(len(keys), 1)
    if vae_ratio > 0.95:
        return "vae"

    text_ratio = sum(
        k.startswith((
            "cond_stage_model.",
            "conditioner.",
            "text_encoders.",
            "text_model.",
            "transformer.text_model.",
        ))
        for k in keys
    ) / max(len(keys), 1)
    if text_ratio > 0.95:
        return "text_encoder"

    return "checkpoint"


def _fallback_arch(theta: dict[str, torch.Tensor], *, model_type: Optional[str]) -> dict[str, bool]:
    keys = list(theta.keys())
    arch = {
        "XL": False,
        "FLUX": False,
        "ZI": False,
        "AM": False,
        "AM29": False,
        "K2": False,
    }

    if any("conditioner.embedders" in k or "text_encoders.clip_g" in k for k in keys):
        arch["XL"] = True

    if any(
        (
            "double_blocks." in k
            or "single_blocks." in k
            or "img_in." in k
            or "txt_in." in k
            or "time_in." in k
        )
        for k in keys
    ):
        arch["FLUX"] = True

    if any("cap_embedder" in k for k in keys):
        arch["ZI"] = True

    # Krea 2 SingleStreamDiT detection (official Raw/Turbo and common wrappers).
    def _k2strip(k: str) -> str:
        for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
            if k.startswith(prefix):
                return k[len(prefix):]
        return k
    k2keys = [_k2strip(k) for k in keys]
    if ("txtfusion.projector.weight" in k2keys) and (
        "first.weight" in k2keys or any(re.match(r"^blocks\.\d+\.attn\.w[qkvo]\.weight$", k) for k in k2keys)
    ):
        arch["K2"] = True

    # Anima detection.  Keep the checkpoint-side checks structure-specific, and
    # recognize the kohya-style Anima LoRA families used by Anima trainers.
    if (not arch["K2"]) and any("anima" in k.lower() for k in keys):
        arch["AM"] = True

    if (not arch["K2"]) and any(
        (
            k.startswith(("blocks.", "net.blocks.", "diffusion_model.blocks.", "model.diffusion_model.blocks."))
            and (
                ".self_attn." in k
                or ".cross_attn." in k
                or ".q_proj.weight" in k
                or ".k_proj.weight" in k
                or ".v_proj.weight" in k
                or "adaln_modulation" in k
            )
        )
        or k.startswith("cond_stage_model.qwen3_06b.")
        or k.startswith((
            "model.diffusion_model.final_layer",
            "diffusion_model.final_layer",
            "net.final_layer",
            "final_layer",
            "model.diffusion_model.llm_adapter",
            "diffusion_model.llm_adapter",
            "net.llm_adapter",
            "llm_adapter",
            "model.diffusion_model.t_embedder",
            "diffusion_model.t_embedder",
            "net.t_embedder",
            "t_embedder",
            "model.diffusion_model.x_embedder",
            "diffusion_model.x_embedder",
            "net.x_embedder",
            "x_embedder",
        ))
        for k in keys
    ):
        arch["AM"] = True

    if arch["AM"]:
        anima_idxs = set()
        for k in keys:
            m = re.match(r"^(?:(?:model\.diffusion_model\.|diffusion_model\.|net\.)?)blocks\.(\d+)\.", k)
            if m:
                anima_idxs.add(int(m.group(1)))
        arch["AM29"] = bool(anima_idxs and (max(anima_idxs) + 1 >= 40))

    if model_type == "lora":
        if any("conditioner.embedders" in k or "clip_g" in k for k in keys):
            arch["XL"] = True
        if any("double_blocks" in k or "single_blocks" in k for k in keys):
            arch["FLUX"] = True
        if any(
            (
                "lora_unet_blocks_" in k
                or "lora_te_layers_" in k
                or (
                    k.startswith(("blocks.", "net.blocks.", "diffusion_model.blocks.", "model.diffusion_model.blocks."))
                    and (".lora_A.weight" in k or ".lora_B.weight" in k or ".lora_down.weight" in k or ".lora_up.weight" in k)
                )
                or (
                    k.startswith((
                        "diffusion_model.final_layer.", "model.diffusion_model.final_layer.",
                        "net.final_layer.", "final_layer.",
                        "diffusion_model.llm_adapter.blocks.", "model.diffusion_model.llm_adapter.blocks.",
                        "net.llm_adapter.blocks.", "llm_adapter.blocks.",
                        "diffusion_model.llm_adapter.", "model.diffusion_model.llm_adapter.",
                        "net.llm_adapter.", "llm_adapter.",
                        "diffusion_model.t_embedder.", "model.diffusion_model.t_embedder.",
                        "net.t_embedder.", "t_embedder.",
                        "diffusion_model.x_embedder.", "model.diffusion_model.x_embedder.",
                        "net.x_embedder.", "x_embedder.",
                    ))
                    and (".lora_A.weight" in k or ".lora_B.weight" in k or ".lora_down.weight" in k or ".lora_up.weight" in k)
                )
            )
            for k in keys
        ):
            arch["AM"] = True

    if arch["AM"] and not arch["AM29"]:
        anima_idxs = set()
        for k in keys:
            m = re.search(r"(?:^|[._])blocks[._](\d+)[._]", k)
            if m:
                anima_idxs.add(int(m.group(1)))
        arch["AM29"] = bool(anima_idxs and (max(anima_idxs) + 1 >= 40))

    return arch


def _infer_arch(
    theta: dict[str, torch.Tensor],
    *,
    model_type: Optional[str],
) -> tuple[dict[str, bool], dict[str, torch.Tensor]]:
    if not theta:
        return ({}, theta)

    if _detect_arch_impl is not None and model_type != "lora":
        try:
            arch, maybe_theta = _detect_arch_impl(theta)
            return dict(arch or {}), maybe_theta
        except Exception:
            pass

    return _fallback_arch(theta, model_type=model_type), theta


def _guess_vae_prefix(arch: dict[str, bool]) -> str:
    if arch.get("FLUX", False) or arch.get("ZI", False) or arch.get("K2", False):
        return "vae"
    return "first_stage_model"


def _extract_legacy_hash(metadata: dict[str, Any]) -> Optional[str]:
    for key in (
        "legacy_hash",
        "sd_model_hash",
        "sshs_model_hash",
        "model_hash",
        "hash",
    ):
        value = metadata.get(key)
        if value:
            return str(value)
    return None


def _title_for_hash(path: str, model_type: str | None, name: str | None) -> str:
    stem = name or _infer_name_from_path(path) or os.path.splitext(os.path.basename(path))[0]
    if model_type == "lora":
        return f"lora/{stem}"
    if model_type == "vae":
        return f"vae/{stem}"
    return f"checkpoint/{stem}"
