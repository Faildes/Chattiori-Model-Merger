"""Lora io services."""
from __future__ import annotations

from .model import UnifiedModel
from .model_info import ModelInfo
from .model_io import _load_umodel
import os
import torch


def _load_lora(path: str, *, device: str = "cpu", cache_path: str | None = None) -> tuple[UnifiedModel, dict, bool]:
    lm = _load_umodel(path, device=device, model_type="lora", verify_hash=True, cache_path=cache_path)
    meta = dict(lm.metadata)
    keys = list(lm.theta.keys())
    isv2 = any("resblocks" in k for k in keys)
    return lm, meta, isv2


def _make_checkpoint_model(theta: dict[str, torch.Tensor], base: UnifiedModel, *, output: str, metadata: dict) -> UnifiedModel:
    info = base.info.clone()
    info.path = output
    info.name = os.path.splitext(os.path.basename(output))[0]
    info.model_type = "checkpoint"
    info.metadata = dict(metadata)
    info.arch = dict(base.arch)
    out = UnifiedModel.from_theta(theta, info=info, clone_tensors=False)
    out.register_parent(base, role="base_checkpoint")
    return out


def _make_lora_model(theta: dict[str, torch.Tensor], *, output: str, metadata: dict, arch: dict | None = None) -> UnifiedModel:
    info = ModelInfo(
        path=output,
        name=os.path.splitext(os.path.basename(output))[0],
        format="safetensors",
        model_type="lora",
        metadata=dict(metadata),
        arch=dict(arch or {}),
    )
    return UnifiedModel.from_theta(theta, info=info, clone_tensors=False)


def _save_umodel(model: UnifiedModel, output: str, *, args) -> None:
    model.save(
        output,
        no_metadata=bool(args.no_metadata),
        save_half=bool(getattr(args, "save_half", False)),
        save_quarter=bool(getattr(args, "save_quarter", False)),
        save_bhalf=bool(getattr(args, "save_bhalf", False)),
        save_int8=bool(getattr(args, "save_int8", False)),
        prune=bool(getattr(args, "prune", False)),
        args=args,
    )


def _load_state_dict_umodel(path: str, dtype=torch.float, device="cpu", depatch=True, *, model_type: str | None = None):
    um = _load_umodel(path, device=device, model_type=model_type, verify_hash=False)
    sd = um.theta
    if depatch:
        for k, v in list(sd.items()):
            if isinstance(v, torch.Tensor):
                sd[k] = v.to(dtype=dtype, device=device)
    isv2 = any("resblocks" in k for k in sd.keys())
    return um, sd, dict(um.metadata), isv2


def load_state_dict(path: str, dtype=torch.float, device="cpu", depatch=True, *, model_type: str | None = None):
    _um, sd, meta, isv2 = _load_state_dict_umodel(path, dtype=dtype, device=device, depatch=depatch, model_type=model_type)
    return sd, meta, isv2
