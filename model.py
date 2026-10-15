"""Compatibility facade. Edit implementation in cmm_core; keep this import path stable."""
from __future__ import annotations

from cmm_core.model import UnifiedModel
from cmm_core.model_detection import _extract_legacy_hash, _fallback_arch, _guess_vae_prefix, _infer_arch, _infer_model_type_from_theta, _title_for_hash
from cmm_core.model_info import ModelInfo, safe_open, safetensors
from cmm_core.model_tensors import _cast_theta, _cast_theta_inplace, _clone_theta, _dtype_summary, _infer_format_from_path, _infer_name_from_path, _infer_quantization, _make_theta_cpu_contiguous, _make_theta_cpu_contiguous_inplace, _normalize_path, _sanitize_theta
