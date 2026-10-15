# Function and method index


## cmm_core/anima_topology.py

- `detect_anima_block_count`
- `anima_blockids_for_arch`
- `anima_lblocks_for_arch`
- `_anima_rekey_block`
- `remap_anima_theta`
- `remap_anima_weights`

## cmm_core/architecture.py

- `detect_arch`
- `blocker`
- `_parse_int_after`
- `_digits_concat`
- `_blockfromkey_cached_flags`
- `blockfromkey`
- `extra_tag_for_key`
- `_extend_blockids_for_elementals`

## cmm_core/atomic_io.py

- `atomic_output_path`

## cmm_core/bake_options.py

- `BakeOptions`

## cmm_core/block_tables.py

- `make_lblocks_sdxl`
- `make_lblocks_flux`
- `make_lblocks_zi`
- `make_lblocks_am`
- `make_lblocks_k2`

## cmm_core/cache.py

- `normalize_path`
- `tagdict`
- `base_path`
- `_safe_load_json`
- `merge_cache_json`
- `dump_cache`
- `cache`
- `model_hash`
- `sha256_from_cache`
- `calculate_sha256`
- `sha256`
- `read_metadata_from_safetensors`

## cmm_core/components.py

- `_normalize_components_list`
- `_parse_components_with_only`
- `_component_prefix_map`
- `_key_belongs_to_component`
- `_best_prefix_match`
- `_suffix_candidates`
- `normalize_external_text_encoder`
- `_swap_components_inplace`

## cmm_core/finetune.py

- `_hp_kernel_inplace`
- `_detail_kernel_inplace`
- `_is_conv_weight`
- `_is_bias`
- `_is_weight_like`
- `_is_norm_key`
- `_is_attn1_vout`
- `_is_resnetish`
- `_is_proj_ff`
- `_is_unet_out`
- `_is_vae_rgb`
- `_am_block_band`
- `_am_saturation_finetune_tensor`
- `_finetune_inplace`
- `trim_delta`
- `prune_extras_vs_model1`

## cmm_core/lora_anima.py

- `_am_strip_lora_suffix`
- `_am_merge_pairs`
- `_am_tail_to_path`
- `_am_existing_or_first`
- `_am_weight_candidates`
- `_am_prefixed_weight_candidates`
- `_am_expand_numeric_mlp_tail`
- `_am_dot_tail_to_paths`
- `anima_target_candidates_from_lora_down`
- `_anima_lora_block_index`
- `_anima_metadata_depth`
- `detect_anima_lora_source_depth`
- `prepare_anima_bake_compat`
- `anima_resolve_targets_compatible`
- `validate_anima_bake_shapes`
- `anima_resolve_target_any`

## cmm_core/lora_budget.py

- `_parse_budget_spec`
- `_budget_for_target`

## cmm_core/lora_cli.py

- `build_parser`
- `main`

## cmm_core/lora_engine.py

- `pluslora`
- `darelora`

## cmm_core/lora_io.py

- `_load_lora`
- `_make_checkpoint_model`
- `_make_lora_model`
- `_save_umodel`
- `_load_state_dict_umodel`
- `load_state_dict`

## cmm_core/lora_krea2.py

- `_krea2_strip_lora_suffix`
- `krea2_resolve_target_any`

## cmm_core/lora_merge.py

- `_infer_arch_from_lora_keys`
- `_canonical_lora_base`
- `_strip_any_model_prefix`
- `_direct_unet_base_to_kohya`
- `_direct_sdxl_textenc_base_to_kohya`
- `_normalized_compvis_to_kohya_base`
- `canonical_kohya_base_from_down_key`
- `merge_loras_only`

## cmm_core/lora_plan.py

- `build_apply_plan`
- `_weight_index_for_target_key`
- `_effective_ratio_for_target`
- `_build_keymap`
- `_normalize_blocks`
- `_find_block_index`
- `_iter_lora_down_keys`
- `_pair_from_down_key`
- `convert_diffusers_name_to_compvis_cached`
- `parse_lora_key`
- `_is_text_encoder_lora_key`

## cmm_core/lora_sd.py

- `_m`
- `resolve_sdxl_te2_target_any`
- `_strip_direct_lora_down_suffix`
- `_strip_lora_runtime_suffix`
- `_normalize_direct_lora_base_for_keymap`
- `convert_diffusers_name_to_compvis`
- `_first_keymap_hit`
- `resolve_sdxl_special_unet_target_any`
- `resolve_sdxl_textenc_direct_target_any`

## cmm_core/lora_spec.py

- `_split_top_level`
- `_strip_outer_quotes`
- `_is_windows_drive_colon`
- `_is_absish_path`
- `_has_lora_file_ext`
- `_resolve_lora_path`
- `_top_level_colon_positions`
- `_candidate_lora_path_exists`
- `_split_lora_spec`
- `get_loralist`
- `_is_float`
- `_strip_quotes`
- `_split_rules`
- `_parse_float_list`
- `_consume_one_bracket_group`
- `parse_ratio_spec`

## cmm_core/lora_tensor.py

- `apply_lora_to_weight_inplace`
- `merge_weights_inplace`
- `_preprocess_up_down`
- `_apply_delta_cap_to_ratio`
- `_estimate_rel_update_bound`
- `_estimate_rel_delta_bound`
- `_to_2d_up_down`
- `_compress_uv_rankcap_dimstyle`
- `_clamp_uv_quantile_inplace`

## cmm_core/lora_zimage.py

- `_zi_norm_tail`
- `_zi_extract_layer_tail_from_downkey`
- `_build_zi_layer_index`
- `zimage_resolve_target_any`
- `_am_target_key_from_lora_down`
- `zimage_resolve_target`
- `apply_zimage_lora_to_weight`

## cmm_core/merge_cli.py

- `build_parser`

## cmm_core/merge_cosine.py

- `_cosine_keys_intersection`
- `_cosine_combined_similarity_tensor`
- `_cosine_blend_tensor`
- `_cosine_merge_pair_inplace`
- `_pick_base_and_others_for_cosine`

## cmm_core/merge_filters.py

- `_parse_csv_set`
- `_is_vae_key`
- `_is_cfg_attn2_key`
- `_cfg_targets_match`
- `apply_cfg_sens_inplace`
- `_cap_delta_percentile`
- `_strip_vae_root`
- `_is_checkpoint_vae_key`

## cmm_core/merge_metadata.py

- `_json_safe`
- `_meta_text`
- `_path_basename`
- `_looks_like_local_path`
- `_sanitize_local_paths`
- `_sanitize_info_local_paths`
- `_coerce_json_dict`

## cmm_core/merge_runtime.py

- `main`

## cmm_core/merge_support.py

- `_parse_save_component_values`
- `_apply_clipxor_inplace`
- `_safe_thread_default`
- `_configure_cpu_threads`

## cmm_core/merge_validation.py

- `_require_live_model`
- `_fit_weights_to_len`

## cmm_core/model.py

- `UnifiedModel`
- `UnifiedModel.empty`
- `UnifiedModel.from_file`
- `UnifiedModel.from_theta`
- `UnifiedModel.path`
- `UnifiedModel.path`
- `UnifiedModel.name`
- `UnifiedModel.name`
- `UnifiedModel.format`
- `UnifiedModel.model_type`
- `UnifiedModel.arch`
- `UnifiedModel.metadata`
- `UnifiedModel.sha256`
- `UnifiedModel.device`
- `UnifiedModel.num_tensors`
- `UnifiedModel.has_tensors`
- `UnifiedModel.release_tensors`
- `UnifiedModel.num_parameters`
- `UnifiedModel.is_checkpoint`
- `UnifiedModel.is_lora`
- `UnifiedModel.clone`
- `UnifiedModel.to`
- `UnifiedModel.cpu`
- `UnifiedModel.detach`
- `UnifiedModel.state_dict`
- `UnifiedModel.load`
- `UnifiedModel.save`
- `UnifiedModel.prepare_for_save`
- `UnifiedModel.refresh_info`
- `UnifiedModel.register_parent`
- `UnifiedModel.summary`
- `UnifiedModel._load_ckpt`
- `UnifiedModel._load_safetensors`
- `UnifiedModel._save_ckpt`
- `UnifiedModel._save_safetensors`

## cmm_core/model_detection.py

- `_infer_model_type_from_theta`
- `_fallback_arch`
- `_infer_arch`
- `_guess_vae_prefix`
- `_extract_legacy_hash`
- `_title_for_hash`

## cmm_core/model_info.py

- `ModelInfo`
- `ModelInfo.clone`
- `ModelInfo.to_dict`
- `ModelInfo.from_dict`
- `ModelInfo.to_safetensors_metadata`

## cmm_core/model_io.py

- `_model_path`
- `_model_stem`
- `_load_umodel`
- `_clone_info`
- `_build_output_path`
- `_save_umodel`
- `_register_merge_parents`

## cmm_core/model_tensors.py

- `_normalize_path`
- `_infer_name_from_path`
- `_infer_format_from_path`
- `_sanitize_theta`
- `_clone_theta`
- `_make_theta_cpu_contiguous`
- `_make_theta_cpu_contiguous_inplace`
- `_cast_theta_inplace`
- `_cast_theta`
- `_dtype_summary`
- `_infer_quantization`

## cmm_core/permutation.py

- `PermutationSpec`
- `permutation_spec_from_axes_to_perm`
- `unet_permutation_spec`
- `get_permuted_param`
- `apply_permutation`
- `inner_matching`
- `weight_matching`

## cmm_core/precision.py

- `normalize_save_precision`
- `configure_save_precision`
- `_encode_int8_scales`
- `_metadata_candidates`
- `_decode_int8_scales`
- `_required_quantization_metadata`
- `_info_dict_without_large_quantization_metadata`
- `_quantize_int8_theta`
- `_quantize_int8_theta_inplace`
- `_normalize_int8_compute_dtype`
- `_dequantize_int8_theta`
- `to_half`
- `upcast_fp8_state_dict`
- `prepare_state_dict_for_save`
- `qdtyper`
- `to_qdtype`
- `maybe_to_qdtype`
- `_common_dtype`
- `q_dequantize`
- `q_tensor_to_dict`

## cmm_core/ratios.py

- `_split`
- `_get_cast`
- `wgt`
- `deepblock`
- `rinfo`
- `roundeep`
- `rand_ratio`
- `colorcalc`
- `fineman`
- `weighttoxl`
- `parse_ratio`
- `elementals2`

## cmm_core/saturation.py

- `_rgb_sat_matrix`
- `apply_vae_saturation_inplace`

## cmm_core/tensor_math.py

- `diff_inplace`

## cmm_core/text_encoder.py

- `_is_clip_key`
- `_tensor_cosine`
- `_maybe_skip_small_norm_bias_for_clipxor`
- `_is_small_or_norm_or_bias`
- `_collect_clipxor_targets`
- `_clip_roots_for_arch`
- `_iter_clip_items`
- `_collect_clip_pairs_by_suffix`
- `_clip_tier_for_xl`
- `_clip_tier_for_flux`
- `_clip_tier_for_zi`
- `_norm_stats`
- `_apply_stat_alignment`
- `_topk_mask`
- `_clipxor_semi_hard_blend`

## cmm_core/turbo.py

- `_filter_state_dict_by_components`
- `_is_vae_tensor`
- `_is_auxiliary_state`
- `turbo_convert_inplace`

## cmm_core/turbo_legacy.py

- `_filter_state_dict_by_components`
- `_turbo_force_copy_key`
- `_scalar_ls_scale`
- `_is_cond_sensitive_key`
- `turbo_convert_inplace`
