"""Compatibility facade. Edit implementation in cmm_core; keep this import path stable."""
from __future__ import annotations

from cmm_core.block_tables import ANIMA28_TO_40
from cmm_core.block_tables import ANIMA29_BLOCK_COUNT
from cmm_core.block_tables import ANIMA29_INSERTED_TO_SOURCE
from cmm_core.block_tables import ANIMA29_INSERTION_POSITIONS
from cmm_core.block_tables import ANIMA29_NATIVE_POSITIONS
from cmm_core.block_tables import ANIMA40_TO_28
from cmm_core.block_tables import ANIMA_BASE_BLOCK_COUNT
from cmm_core.block_tables import ANIMA_KEY_PREFIXES
from cmm_core.block_tables import BLOCKID
from cmm_core.block_tables import BLOCKIDAM
from cmm_core.block_tables import BLOCKIDAM28
from cmm_core.block_tables import BLOCKIDAM29
from cmm_core.block_tables import BLOCKIDFLUX
from cmm_core.block_tables import BLOCKIDK2
from cmm_core.block_tables import BLOCKIDXLL
from cmm_core.block_tables import BLOCKIDZI
from cmm_core.block_tables import BNB
from cmm_core.block_tables import COLS
from cmm_core.block_tables import COLSXL
from cmm_core.block_tables import EXTRA_ELEM_TAGS
from cmm_core.block_tables import FINETUNES
from cmm_core.block_tables import LBLOCKS26
from cmm_core.block_tables import LBLOCKS_AM
from cmm_core.block_tables import LBLOCKS_AM28
from cmm_core.block_tables import LBLOCKS_AM29
from cmm_core.block_tables import LBLOCKS_FLUX
from cmm_core.block_tables import LBLOCKS_K2
from cmm_core.block_tables import LBLOCKS_SDXL
from cmm_core.block_tables import LBLOCKS_ZI
from cmm_core.block_tables import MODEL_DETECTION_KEYS
from cmm_core.block_tables import NUM_INPUT_BLOCKS
from cmm_core.block_tables import NUM_MID_BLOCK
from cmm_core.block_tables import NUM_OUTPUT_BLOCKS
from cmm_core.block_tables import NUM_TOTAL_BLOCKS
from cmm_core.block_tables import QTYPES
from cmm_core.anima_topology import _ANIMA29_ZERO_SUFFIXES
from cmm_core.anima_topology import _ANIMA_MAIN_BLOCK_RE
from cmm_core.anima_topology import _anima_rekey_block
from cmm_core.architecture import _blocker_cache
from cmm_core.architecture import _blockfromkey_cached_flags
from cmm_core.architecture import _digits_concat
from cmm_core.architecture import _extend_blockids_for_elementals
from cmm_core.architecture import _parse_int_after
from cmm_core.block_tables import _re_flux_any_num
from cmm_core.block_tables import _re_inp
from cmm_core.block_tables import _re_mid
from cmm_core.block_tables import _re_out
from cmm_core.block_tables import _re_xl_tf
from cmm_core.anima_topology import anima_blockids_for_arch
from cmm_core.anima_topology import anima_lblocks_for_arch
from cmm_core.architecture import blocker
from cmm_core.architecture import blockfromkey
from cmm_core.block_tables import checkpoint_dict_replacements
from cmm_core.block_tables import checkpoint_dict_skip_on_merge
from cmm_core.anima_topology import detect_anima_block_count
from cmm_core.architecture import detect_arch
from cmm_core.architecture import extra_tag_for_key
from cmm_core.block_tables import make_lblocks_am
from cmm_core.block_tables import make_lblocks_flux
from cmm_core.block_tables import make_lblocks_k2
from cmm_core.block_tables import make_lblocks_sdxl
from cmm_core.block_tables import make_lblocks_zi
from cmm_core.anima_topology import remap_anima_theta
from cmm_core.anima_topology import remap_anima_weights
from cmm_core.cache import _SPLIT, _safe_load_json, base_path, cache, calculate_sha256, dump_cache, file_path, merge_cache_json, model_hash, normalize_path, read_metadata_from_safetensors, sha256, sha256_from_cache, tagdict, weights_presets_list
from cmm_core.components import _best_prefix_match, _component_prefix_map, _key_belongs_to_component, _normalize_components_list, _parse_components_with_only, _suffix_candidates, _swap_components_inplace, normalize_external_text_encoder
from cmm_core.finetune import _am_block_band, _am_saturation_finetune_tensor, _detail_kernel_inplace, _finetune_inplace, _hp_kernel_inplace, _is_attn1_vout, _is_bias, _is_conv_weight, _is_norm_key, _is_proj_ff, _is_resnetish, _is_unet_out, _is_vae_rgb, _is_weight_like, prune_extras_vs_model1, trim_delta
from cmm_core.model_io import _build_output_path, _clone_info, _load_umodel, _model_path, _model_stem, _register_merge_parents, _save_umodel
from cmm_core.permutation import PermutationSpec, apply_permutation, get_permuted_param, inner_matching, permutation_spec_from_axes_to_perm, unet_permutation_spec, weight_matching
from cmm_core.precision import DTYPES, FP8_DTYPES, FP8_E4M3, FP8_E5M2, FP_SET, _INT8_METADATA_KEYS, _INT8_SCALES_KEY, _INT8_SCHEME, _INT8_SCHEME_KEY, _SAVE_PRECISION_ALIASES, _SAVE_PRECISION_CANONICAL, _common_dtype, _decode_int8_scales, _dequantize_int8_theta, _encode_int8_scales, _info_dict_without_large_quantization_metadata, _metadata_candidates, _normalize_int8_compute_dtype, _quantize_int8_theta, _quantize_int8_theta_inplace, _required_quantization_metadata, configure_save_precision, maybe_to_qdtype, normalize_save_precision, prepare_state_dict_for_save, q_dequantize, q_tensor_to_dict, qdtyper, to_half, to_qdtype, upcast_fp8_state_dict
from cmm_core.ratios import _get_cast, _split, colorcalc, deepblock, elementals2, fineman, parse_ratio, rand_ratio, rinfo, roundeep, weighttoxl, wgt
from cmm_core.saturation import _rgb_sat_matrix, apply_vae_saturation_inplace
from cmm_core.tensor_math import diff_inplace
from cmm_core.text_encoder import _apply_stat_alignment, _clip_roots_for_arch, _clip_tier_for_flux, _clip_tier_for_xl, _clip_tier_for_zi, _clipxor_semi_hard_blend, _collect_clip_pairs_by_suffix, _collect_clipxor_targets, _is_clip_key, _is_small_or_norm_or_bias, _iter_clip_items, _maybe_skip_small_norm_bias_for_clipxor, _norm_stats, _tensor_cosine, _topk_mask
from cmm_core.turbo import _filter_state_dict_by_components, _is_cond_sensitive_key, _scalar_ls_scale, _turbo_force_copy_key, turbo_convert_inplace
