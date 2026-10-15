"""Model services."""
from __future__ import annotations

from .cache import read_metadata_from_safetensors as _read_st_metadata_impl
from .cache import sha256
from .atomic_io import atomic_output_path
from .model_detection import _extract_legacy_hash
from .model_detection import _guess_vae_prefix
from .model_detection import _infer_arch
from .model_detection import _infer_model_type_from_theta
from .model_detection import _title_for_hash
from .model_info import ModelInfo
from .model_info import safe_open
from .model_info import safetensors
from .model_tensors import _cast_theta
from .model_tensors import _cast_theta_inplace
from .model_tensors import _clone_theta
from .model_tensors import _dtype_summary
from .model_tensors import _infer_format_from_path
from .model_tensors import _infer_name_from_path
from .model_tensors import _infer_quantization
from .model_tensors import _make_theta_cpu_contiguous
from .model_tensors import _make_theta_cpu_contiguous_inplace
from .model_tensors import _normalize_path
from .model_tensors import _sanitize_theta
from .precision import _INT8_METADATA_KEYS
from .precision import _INT8_SCALES_KEY
from .precision import _INT8_SCHEME
from .precision import _INT8_SCHEME_KEY
from .precision import _dequantize_int8_theta
from .precision import _encode_int8_scales
from .precision import _info_dict_without_large_quantization_metadata
from .precision import _normalize_int8_compute_dtype
from .precision import _quantize_int8_theta
from .precision import _quantize_int8_theta_inplace
from .precision import _required_quantization_metadata
from .precision import prepare_state_dict_for_save as _prepare_state_dict_for_save_impl
from .precision import upcast_fp8_state_dict as _upcast_fp8_state_dict_impl
from dataclasses import dataclass
from dataclasses import field
from types import SimpleNamespace
from typing import Any
from typing import Optional
import copy
import gc
import os
import torch


@dataclass
class UnifiedModel:
    info: ModelInfo = field(default_factory=ModelInfo)
    theta: dict[str, torch.Tensor] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def empty(cls, *, model_type: str = "checkpoint") -> "UnifiedModel":
        return cls(info=ModelInfo(model_type=model_type), theta={})

    @classmethod
    def from_file(
        cls,
        path: str,
        *,
        name: Optional[str] = None,
        device: str = "cpu",
        model_type: Optional[str] = None,
        verify_hash: bool = True,
        cache_path: str | None = None,
        int8_compute_dtype: Any = None,
    ) -> "UnifiedModel":
        model = cls(info=ModelInfo(path=_normalize_path(path)))
        if cache_path is not None:
            model.info.extra_info["cache_path"] = _normalize_path(cache_path)
        return model.load(
            device=device,
            name=name,
            model_type=model_type,
            verify_hash=verify_hash,
            cache_path=cache_path,
            int8_compute_dtype=int8_compute_dtype,
        )

    @classmethod
    def from_theta(
        cls,
        theta: dict[str, torch.Tensor],
        *,
        info: ModelInfo | None = None,
        path: Optional[str] = None,
        name: Optional[str] = None,
        model_type: str = "checkpoint",
        arch: Optional[dict[str, bool]] = None,
        metadata: Optional[dict[str, Any]] = None,
        parent_models: Optional[list[dict[str, Any]]] = None,
        clone_tensors: bool = False,
    ) -> "UnifiedModel":
        if info is None:
            info = ModelInfo(
                path=_normalize_path(path) if path else None,
                name=name,
                model_type=model_type,
                metadata=copy.deepcopy(metadata or {}),
                arch=dict(arch or {}),
                parent_models=copy.deepcopy(parent_models or []),
            )
        else:
            info = info.clone()
            if path is not None:
                info.path = _normalize_path(path)
            if name is not None:
                info.name = name
            if metadata is not None:
                info.metadata = copy.deepcopy(metadata)
            if arch is not None:
                info.arch = dict(arch)
            if parent_models is not None:
                info.parent_models = copy.deepcopy(parent_models)
            if model_type is not None:
                info.model_type = model_type

        body = _clone_theta(theta) if clone_tensors else dict(theta)
        obj = cls(info=info, theta=body)
        obj.refresh_info(refresh_arch=(not bool(info.arch)), refresh_hash=False)
        return obj

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def path(self) -> Optional[str]:
        return self.info.path

    @path.setter
    def path(self, value: Optional[str]) -> None:
        self.info.path = _normalize_path(value) if value else None

    @property
    def name(self) -> Optional[str]:
        return self.info.name

    @name.setter
    def name(self, value: Optional[str]) -> None:
        self.info.name = value

    @property
    def format(self) -> Optional[str]:
        return self.info.format

    @property
    def model_type(self) -> Optional[str]:
        return self.info.model_type

    @property
    def arch(self) -> dict[str, bool]:
        return self.info.arch

    @property
    def metadata(self) -> dict[str, Any]:
        return self.info.metadata

    @property
    def sha256(self) -> Optional[str]:
        return self.info.sha256

    @property
    def device(self) -> str:
        for tensor in self.theta.values():
            if isinstance(tensor, torch.Tensor):
                return str(tensor.device)
        return "cpu"

    @property
    def num_tensors(self) -> int:
        return len(self.theta)

    @property
    def has_tensors(self) -> bool:
        """True while this model still owns a non-empty state dict.

        Tensor payloads are released by clearing the state dict instead of
        deleting the ``theta`` attribute.  Keeping the attribute stable avoids
        late AttributeError crashes in common cleanup/remerge paths.
        """
        return isinstance(self.theta, dict) and bool(self.theta)

    def release_tensors(self) -> None:
        """Release tensor references without invalidating the UnifiedModel.

        Do not ``del model.theta``.  A UnifiedModel is passed through several
        shared merge/cleanup branches and those branches are allowed to inspect
        ``theta`` after a payload has been consumed.  Clearing the dict releases
        tensor storage while preserving the object's structural contract.
        """
        theta = getattr(self, "theta", None)
        if isinstance(theta, dict):
            theta.clear()
        self.theta = {}

    @property
    def num_parameters(self) -> int:
        return int(sum(int(v.numel()) for v in self.theta.values() if isinstance(v, torch.Tensor)))

    @property
    def is_checkpoint(self) -> bool:
        return self.info.model_type in {"checkpoint", "merged", "vae", "text_encoder"}

    @property
    def is_lora(self) -> bool:
        return self.info.model_type == "lora"

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------

    def clone(self, *, clone_tensors: bool = True) -> "UnifiedModel":
        return UnifiedModel(
            info=self.info.clone(),
            theta=_clone_theta(self.theta) if clone_tensors else dict(self.theta),
        )

    def to(self, device: str | torch.device, *, dtype: torch.dtype | None = None) -> "UnifiedModel":
        new_theta: dict[str, torch.Tensor] = {}
        for key, value in self.theta.items():
            if not isinstance(value, torch.Tensor):
                continue
            if dtype is None:
                new_theta[key] = value.to(device)
            else:
                new_theta[key] = value.to(device=device, dtype=dtype)
        self.theta = new_theta
        return self

    def cpu(self) -> "UnifiedModel":
        return self.to("cpu")

    def detach(self) -> "UnifiedModel":
        self.theta = {k: v.detach() for k, v in self.theta.items() if isinstance(v, torch.Tensor)}
        return self

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.theta

    def load(
        self,
        *,
        name: Optional[str] = None,
        device: str = "cpu",
        model_type: Optional[str] = None,
        verify_hash: bool = True,
        cache_path: str | None = None,
        int8_compute_dtype: Any = None,
    ) -> "UnifiedModel":
        if not self.info.path:
            raise ValueError("ModelInfo.path is not set")

        self.info.path = _normalize_path(self.info.path)
        self.info.name = name or self.info.name or _infer_name_from_path(self.info.path)
        self.info.format = _infer_format_from_path(self.info.path)

        if self.info.format == "ckpt":
            self._load_ckpt(self.info.path, device=device)
        elif self.info.format == "safetensors":
            self._load_safetensors(self.info.path, device=device)
        else:
            raise ValueError(f"Unsupported format: {self.info.format}")

        self.theta = _sanitize_theta(self.theta, device=device)
        source_int8 = any(
            isinstance(v, torch.Tensor) and v.dtype in {torch.int8, torch.uint8}
            for v in self.theta.values()
        )
        if source_int8:
            target_dtype = _normalize_int8_compute_dtype(int8_compute_dtype)
            self.theta, _, used_scales = _dequantize_int8_theta(
                self.theta, self.info.metadata, device=device, dtype=target_dtype
            )
            self.info.extra_info["int8_compute_dtype"] = str(target_dtype).replace("torch.", "")
            self.info.extra_info["source_quantization"] = "int8"
            self.info.extra_info["int8_scale_metadata"] = bool(used_scales)
            if not used_scales:
                self.info.extra_info["int8_warning"] = (
                    "No Chattiori scale metadata was found; raw integer values were cast without dequantization scales."
                )
                print(f"[int8] Scale metadata not found; raw int8 values were cast to {target_dtype} without scales.")
        if _upcast_fp8_state_dict_impl is not None and self.theta:
            self.theta = _upcast_fp8_state_dict_impl(self.theta)
            
        if cache_path is not None:
            self.info.extra_info["cache_path"] = _normalize_path(cache_path)
        else:
            cache_path = self.info.extra_info.get("cache_path")

        self.info.model_type = model_type or self.info.model_type or _infer_model_type_from_theta(self.theta)
        self.refresh_info(refresh_arch=True, refresh_hash=verify_hash, cache_path=cache_path)
        return self

    def save(
        self,
        path: str,
        *,
        name: Optional[str] = None,
        format: Optional[str] = None,
        no_metadata: bool = False,
        save_half: bool = False,
        save_quarter: bool = False,
        save_bhalf: bool = False,
        save_int8: bool = False,
        prune: bool = False,
        args: Any = None,
        cache_path: str | None = None,
    ) -> str:
        if not self.theta:
            raise ValueError("Cannot save an empty model (theta is empty)")

        out_path = _normalize_path(path)
        out_format = format or _infer_format_from_path(out_path)
        if out_format not in {"ckpt", "safetensors"}:
            raise ValueError(f"Unsupported save format: {out_format}")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

        # The merge subprocess exits after saving, so prepare the state dict in
        # place.  This avoids holding a complete cloned model alongside the
        # precision-converted output at the RAM peak.
        prepared = self.prepare_for_save(
            save_half=save_half,
            save_quarter=save_quarter,
            save_bhalf=save_bhalf,
            save_int8=save_int8,
            prune=prune,
            args=args,
            in_place=True,
        )

        print(f"Saving as {name or out_path.split('/')[-1]}...")

        try:
            with atomic_output_path(out_path) as temporary:
                if out_format == "ckpt":
                    self._save_ckpt(temporary, prepared, no_metadata=no_metadata)
                else:
                    self._save_safetensors(temporary, prepared, no_metadata=no_metadata)
        finally:
            # Drop saver temporaries promptly.  prepared is self.theta for the
            # in-place path, so do not clear the state dict itself here.
            gc.collect()

        if cache_path is not None:
            self.info.extra_info["cache_path"] = _normalize_path(cache_path)
        else:
            cache_path = self.info.extra_info.get("cache_path")

        self.info.path = out_path
        self.info.name = _infer_name_from_path(out_path)
        self.info.format = out_format
        # self.refresh_info(refresh_arch=False, refresh_hash=True, cache_path=cache_path)
        return out_path

    def prepare_for_save(
        self,
        *,
        save_half: bool = False,
        save_quarter: bool = False,
        save_bhalf: bool = False,
        save_int8: bool = False,
        prune: bool = False,
        args: Any = None,
        in_place: bool = False,
    ) -> dict[str, torch.Tensor]:
        # Container-only copy by default.  The old implementation cloned every
        # tensor, doubling model memory before any save conversion occurred.
        theta = self.theta if in_place else dict(self.theta)

        # Remove stale format metadata before preparing a different precision.
        for key in _INT8_METADATA_KEYS:
            self.info.metadata.pop(key, None)

        if self.is_lora:
            if in_place:
                theta = _cast_theta_inplace(
                    theta, save_half=save_half, save_quarter=save_quarter,
                    save_bhalf=save_bhalf
                )
                theta = _make_theta_cpu_contiguous_inplace(theta)
            else:
                theta = _cast_theta(
                    theta, save_half=save_half, save_quarter=save_quarter,
                    save_bhalf=save_bhalf, save_int8=False
                )
                theta = _make_theta_cpu_contiguous(theta)
        else:
            arch = dict(self.info.arch or {})
            if (not arch) and self.theta:
                arch = _infer_arch(self.theta, model_type=self.info.model_type)[0]

            vae_prefix = _guess_vae_prefix(arch)

            if _prepare_state_dict_for_save_impl is not None:
                local_args = args or SimpleNamespace(
                    save_half=save_half,
                    save_quarter=save_quarter,
                    save_bhalf=save_bhalf,
                    save_int8=save_int8,
                    prune=prune,
                )
                theta = _prepare_state_dict_for_save_impl(
                    theta,
                    args=local_args,
                    arch=arch,
                    vae_prefix=vae_prefix,
                    prune=bool(prune),
                    make_cpu=True,
                    make_contiguous=True,
                )
            else:
                if in_place:
                    theta = _cast_theta_inplace(
                        theta, save_half=save_half, save_quarter=save_quarter,
                        save_bhalf=save_bhalf
                    )
                    theta = _make_theta_cpu_contiguous_inplace(theta)
                else:
                    theta = _cast_theta(
                        theta, save_half=save_half, save_quarter=save_quarter,
                        save_bhalf=save_bhalf, save_int8=False
                    )
                    theta = _make_theta_cpu_contiguous(theta)

        if save_int8:
            if in_place:
                scales = _quantize_int8_theta_inplace(theta)
            else:
                theta, scales = _quantize_int8_theta(theta)
            self.info.metadata[_INT8_SCHEME_KEY] = _INT8_SCHEME
            self.info.metadata[_INT8_SCALES_KEY] = _encode_int8_scales(scales)
            self.info.quantization = "int8"
        else:
            self.info.quantization = _infer_quantization(theta)
        return theta

    def refresh_info(
        self,
        *,
        refresh_arch: bool = True,
        refresh_hash: bool = False,
        cache_path: str | None = None,
    ) -> "UnifiedModel":
        self.info.tensor_count = len(self.theta)
        self.info.param_count = self.num_parameters
        self.info.dtype_summary = _dtype_summary(self.theta)
        self.info.quantization = _infer_quantization(self.theta)

        if self.info.name is None and self.info.path:
            self.info.name = _infer_name_from_path(self.info.path)
        if self.info.model_type is None:
            self.info.model_type = _infer_model_type_from_theta(self.theta)

        if refresh_arch and self.theta:
            arch, maybe_theta = _infer_arch(self.theta, model_type=self.info.model_type)
            self.info.arch = arch
            self.theta = maybe_theta

        if cache_path is not None:
            cache_path = _normalize_path(cache_path)
            self.info.extra_info["cache_path"] = cache_path
        else:
            cache_path = self.info.extra_info.get("cache_path")

        if refresh_hash and self.info.path and os.path.isfile(self.info.path):
            title = _title_for_hash(self.info.path, self.info.model_type, self.info.name)
            self.info.sha256 = sha256(self.info.path, title, cache_path)
            self.info.legacy_hash = self.info.legacy_hash or _extract_legacy_hash(self.info.metadata)

        return self

    def register_parent(self, parent: "UnifiedModel", *, role: Optional[str] = None) -> None:
        self.info.parent_models.append(
            {
                "role": role,
                "name": parent.info.name,
                "path": parent.info.path,
                "format": parent.info.format,
                "model_type": parent.info.model_type,
                "sha256": parent.info.sha256,
                "arch": dict(parent.info.arch),
            }
        )

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.info.name,
            "path": self.info.path,
            "format": self.info.format,
            "model_type": self.info.model_type,
            "arch": dict(self.info.arch),
            "sha256": self.info.sha256,
            "quantization": self.info.quantization,
            "tensor_count": self.info.tensor_count,
            "param_count": self.info.param_count,
            "dtype_summary": dict(self.info.dtype_summary),
        }

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def _load_ckpt(self, path: str, *, device: str) -> None:
        raw = torch.load(path, map_location=device)
        metadata: dict[str, Any] = {}

        if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
            theta = raw["state_dict"]
            metadata = {k: v for k, v in raw.items() if k != "state_dict"}
        elif isinstance(raw, dict):
            theta = raw
        else:
            raise TypeError(f"Unsupported ckpt payload type: {type(raw)!r}")

        self.theta = _sanitize_theta(theta, device=device)
        self.info.metadata = metadata
        self.info.legacy_hash = _extract_legacy_hash(metadata)

    def _load_safetensors(self, path: str, *, device: str) -> None:
        if safe_open is None or safetensors is None:
            raise ImportError("safetensors is not installed")

        theta: dict[str, torch.Tensor] = {}
        metadata: dict[str, Any] = {}

        with safe_open(path, framework="pt", device=device) as handle:
            metadata = dict(handle.metadata() or {})
            for key in handle.keys():
                theta[key] = handle.get_tensor(key)

        if not metadata and _read_st_metadata_impl is not None:
            metadata = dict(_read_st_metadata_impl(path) or {})

        self.theta = _sanitize_theta(theta, device=device)
        self.info.metadata = metadata
        self.info.legacy_hash = _extract_legacy_hash(metadata)

    # ------------------------------------------------------------------
    # Savers
    # ------------------------------------------------------------------

    def _save_ckpt(
        self,
        path: str,
        theta: dict[str, torch.Tensor],
        *,
        no_metadata: bool,
    ) -> None:
        payload: dict[str, Any] = {"state_dict": theta}
        required_metadata = _required_quantization_metadata(self.info.metadata)
        if not no_metadata:
            payload["metadata"] = _info_dict_without_large_quantization_metadata(self.info)
            payload.update({k: v for k, v in self.info.metadata.items() if k != "state_dict"})
        elif required_metadata:
            # Scale data is part of the int8 storage format, not descriptive metadata.
            payload.update(required_metadata)
        torch.save(payload, path, _use_new_zipfile_serialization=False)

    def _save_safetensors(
        self,
        path: str,
        theta: dict[str, torch.Tensor],
        *,
        no_metadata: bool,
    ) -> None:
        if safetensors is None:
            raise ImportError("safetensors is not installed")

        if no_metadata:
            metadata = _required_quantization_metadata(self.info.metadata) or None
        else:
            metadata = self.info.to_safetensors_metadata()
        safetensors.torch.save_file(theta, path, metadata=metadata)
