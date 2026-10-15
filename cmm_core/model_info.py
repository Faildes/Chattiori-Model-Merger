"""Model info services."""
from __future__ import annotations

from .precision import _info_dict_without_large_quantization_metadata
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Optional
import copy
import json


try:
    import safetensors
    import safetensors.torch
    from safetensors import safe_open
except Exception:  # pragma: no cover
    safetensors = None
    safe_open = None



@dataclass
class ModelInfo:
    path: Optional[str] = None
    name: Optional[str] = None

    format: Optional[str] = None        # ckpt / safetensors
    model_type: Optional[str] = None    # checkpoint / lora / vae / text_encoder / merged

    arch: dict[str, bool] = field(default_factory=dict)

    sha256: Optional[str] = None
    legacy_hash: Optional[str] = None
    quantization: Optional[str] = None

    tensor_count: int = 0
    param_count: int = 0
    dtype_summary: dict[str, int] = field(default_factory=dict)

    metadata: dict[str, Any] = field(default_factory=dict)
    extra_info: dict[str, Any] = field(default_factory=dict)
    parent_models: list[dict[str, Any]] = field(default_factory=list)

    def clone(self) -> "ModelInfo":
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "format": self.format,
            "model_type": self.model_type,
            "arch": dict(self.arch),
            "sha256": self.sha256,
            "legacy_hash": self.legacy_hash,
            "quantization": self.quantization,
            "tensor_count": self.tensor_count,
            "param_count": self.param_count,
            "dtype_summary": dict(self.dtype_summary),
            "metadata": copy.deepcopy(self.metadata),
            "extra_info": copy.deepcopy(self.extra_info),
            "parent_models": copy.deepcopy(self.parent_models),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelInfo":
        return cls(
            path=data.get("path"),
            name=data.get("name"),
            format=data.get("format"),
            model_type=data.get("model_type"),
            arch=dict(data.get("arch") or {}),
            sha256=data.get("sha256"),
            legacy_hash=data.get("legacy_hash"),
            quantization=data.get("quantization"),
            tensor_count=int(data.get("tensor_count") or 0),
            param_count=int(data.get("param_count") or 0),
            dtype_summary=dict(data.get("dtype_summary") or {}),
            metadata=copy.deepcopy(data.get("metadata") or {}),
            extra_info=copy.deepcopy(data.get("extra_info") or {}),
            parent_models=copy.deepcopy(data.get("parent_models") or []),
        )

    def to_safetensors_metadata(self) -> dict[str, str]:
        base = {}
        for k, v in (self.metadata or {}).items():
            if v is None:
                continue
            if isinstance(v, str):
                base[str(k)] = v
            else:
                base[str(k)] = json.dumps(v, ensure_ascii=False)

        base["unified_model_info"] = json.dumps(_info_dict_without_large_quantization_metadata(self), ensure_ascii=False)
        if self.model_type is not None:
            base.setdefault("model_type", str(self.model_type))
        if self.format is not None:
            base.setdefault("format", str(self.format))
        return base
