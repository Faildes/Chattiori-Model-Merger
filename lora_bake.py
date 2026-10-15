"""Compatibility facade. Edit implementation in cmm_core; keep this import path stable."""
from __future__ import annotations

from cmm_core.lora_anima import _AM_DIFFUSERS_BLOCK_BASE_RE, _AM_DIFFUSERS_BLOCK_TO_NATIVE, _AM_DIFFUSERS_ROOT_BASE_RE, _AM_DIFFUSERS_ROOT_TO_NATIVE, _AM_FINAL_LAYER_DOT_BASE_RE, _AM_LLM_ADAPTER_DOT_BASE_RE, _AM_LLM_ADAPTER_ROOT_DOT_BASE_RE, _AM_TE_BASE_RE, _AM_T_EMBEDDER_DOT_BASE_RE, _AM_UNET_BASE_RE, _AM_UNET_DOT_BASE_RE, _AM_VAE_BASE_RE, _AM_X_EMBEDDER_DOT_BASE_RE, _ANIMA_LORA_BLOCK_PATTERNS, _ANIMA_WEIGHT_BLOCK_RE, _am_dot_tail_to_paths, _am_existing_or_first, _am_expand_numeric_mlp_tail, _am_merge_pairs, _am_prefixed_weight_candidates, _am_strip_lora_suffix, _am_tail_to_path, _am_weight_candidates, _anima_lora_block_index, _anima_metadata_depth, anima_resolve_target_any, anima_resolve_targets_compatible, anima_target_candidates_from_lora_down, detect_anima_lora_source_depth, prepare_anima_bake_compat, validate_anima_bake_shapes
from cmm_core.lora_budget import _budget_for_target, _parse_budget_spec
from cmm_core.lora_engine import darelora, pluslora
from cmm_core.lora_io import _load_lora, _load_state_dict_umodel, _make_checkpoint_model, _make_lora_model, _save_umodel, load_state_dict
from cmm_core.lora_krea2 import _krea2_strip_lora_suffix, krea2_resolve_target_any
from cmm_core.lora_merge import _SDXL_TE1_DIRECT_PREFIXES, _SDXL_TE2_DIRECT_PREFIXES, _canonical_lora_base, _direct_sdxl_textenc_base_to_kohya, _direct_unet_base_to_kohya, _infer_arch_from_lora_keys, _normalized_compvis_to_kohya_base, _strip_any_model_prefix, canonical_kohya_base_from_down_key, merge_loras_only
from cmm_core.lora_plan import _build_keymap, _conv_cache, _effective_ratio_for_target, _find_block_index, _is_text_encoder_lora_key, _iter_lora_down_keys, _normalize_blocks, _pair_from_down_key, _weight_index_for_target_key, build_apply_plan, convert_diffusers_name_to_compvis_cached, parse_lora_key
from cmm_core.lora_sd import _DIRECT_LORA_DOWN_SUFFIXES, _SDXL_ADD_EMB_RE, _SDXL_TEXTENC_DIRECT_FINAL_RE, _SDXL_TEXTENC_DIRECT_LN_RE, _SDXL_TEXTENC_DIRECT_MLP_RE, _SDXL_TEXTENC_DIRECT_OUT_RE, _SDXL_TEXTENC_DIRECT_POS_RE, _SDXL_TEXTENC_DIRECT_QKV_RE, _SDXL_TEXTENC_DIRECT_TOKEN_RE, _SDXL_TEXTENC_DIRECT_TPROJ_RE, _SDXL_UPSAMPLE_RE, _TE2_OUT_DOWN_RE, _TE2_QKV_DOWN_RE, _first_keymap_hit, _m, _normalize_direct_lora_base_for_keymap, _re_cache, _re_digits, _strip_direct_lora_down_suffix, _strip_lora_runtime_suffix, _suffix_map, convert_diffusers_name_to_compvis, resolve_sdxl_special_unet_target_any, resolve_sdxl_te2_target_any, resolve_sdxl_textenc_direct_target_any
from cmm_core.lora_spec import _LORA_FILE_EXTS, _UNC_PATH_RE, _WINDOWS_DRIVE_PATH_RE, _candidate_lora_path_exists, _consume_one_bracket_group, _has_lora_file_ext, _is_absish_path, _is_float, _is_windows_drive_colon, _parse_float_list, _resolve_lora_path, _split_lora_spec, _split_rules, _split_top_level, _strip_outer_quotes, _strip_quotes, _top_level_colon_positions, get_loralist, parse_ratio_spec
from cmm_core.lora_tensor import CLAMP_QUANTILE_DEFAULT, _apply_delta_cap_to_ratio, _clamp_uv_quantile_inplace, _compress_uv_rankcap_dimstyle, _estimate_rel_delta_bound, _estimate_rel_update_bound, _preprocess_up_down, _to_2d_up_down, apply_lora_to_weight_inplace, merge_weights_inplace
from cmm_core.lora_zimage import _ZI_DOT_BASE_RE, _ZI_DOWN_SPLIT_RE, _ZI_LAYER_RE, _ZI_NORM_RE, _ZI_US2_BASE_RE, _ZI_US_BASE_RE, _am_target_key_from_lora_down, _build_zi_layer_index, _zi_extract_layer_tail_from_downkey, _zi_norm_tail, apply_zimage_lora_to_weight, zimage_resolve_target, zimage_resolve_target_any

_pluslora_impl = pluslora
def pluslora(*positional, options=None, **kwargs):
    return _pluslora_impl(*positional, options=options if options is not None else globals().get("args"), **kwargs)

_darelora_impl = darelora
def darelora(*positional, options=None, **kwargs):
    return _darelora_impl(*positional, options=options if options is not None else globals().get("args"), **kwargs)

_merge_loras_only_impl = merge_loras_only
def merge_loras_only(*positional, options=None, **kwargs):
    return _merge_loras_only_impl(*positional, options=options if options is not None else globals().get("args"), **kwargs)

from cmm_core.lora_cli import main

if __name__ == "__main__":
    main()
