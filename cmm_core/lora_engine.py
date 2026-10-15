"""Lora engine services."""
from __future__ import annotations

from .block_tables import BLOCKID
from .block_tables import BLOCKIDFLUX
from .block_tables import BLOCKIDK2
from .block_tables import BLOCKIDXLL
from .block_tables import BLOCKIDZI
from .block_tables import LBLOCKS26
from .block_tables import LBLOCKS_FLUX
from .block_tables import LBLOCKS_K2
from .block_tables import LBLOCKS_SDXL
from .block_tables import LBLOCKS_ZI
from .anima_topology import anima_blockids_for_arch
from .anima_topology import anima_lblocks_for_arch
from .anima_topology import detect_anima_block_count
from .cache import base_path
from .cache import merge_cache_json
from .cache import normalize_path
from .lora_anima import anima_resolve_target_any
from .lora_anima import anima_resolve_targets_compatible
from .lora_anima import prepare_anima_bake_compat
from .lora_anima import validate_anima_bake_shapes
from .lora_budget import _parse_budget_spec
from .lora_io import _load_lora
from .lora_io import _make_checkpoint_model
from .lora_io import _save_umodel
from .lora_krea2 import krea2_resolve_target_any
from .lora_plan import _build_keymap
from .lora_plan import _effective_ratio_for_target
from .lora_plan import _is_text_encoder_lora_key
from .lora_plan import _iter_lora_down_keys
from .lora_plan import _pair_from_down_key
from .lora_plan import build_apply_plan
from .lora_plan import convert_diffusers_name_to_compvis_cached
from .lora_sd import resolve_sdxl_special_unet_target_any
from .lora_sd import resolve_sdxl_te2_target_any
from .lora_sd import resolve_sdxl_textenc_direct_target_any
from .lora_spec import _resolve_lora_path
from .lora_spec import parse_ratio_spec
from .lora_tensor import _apply_delta_cap_to_ratio
from .lora_tensor import _estimate_rel_delta_bound
from .lora_tensor import _estimate_rel_update_bound
from .lora_tensor import _preprocess_up_down
from .lora_tensor import apply_lora_to_weight_inplace
from .lora_tensor import merge_weights_inplace
from .lora_zimage import _build_zi_layer_index
from .lora_zimage import apply_zimage_lora_to_weight
from .lora_zimage import zimage_resolve_target_any
from .model_io import _load_umodel
from tqdm.auto import tqdm
import json
import math
import os
import torch


@torch.inference_mode()
def pluslora(lora_list, model, output, model_path, device="cpu", *, options=None):
    from .bake_options import BakeOptions
    args = options if options is not None else BakeOptions()

    cache_path = os.path.join(base_path(), "cache.json")
    merge_cache_json(cache_path, model_path)
    model_path = normalize_path(model_path)
    if not model:     return "ERROR: No model Selected"
    if not lora_list: return "ERROR: No LoRA Selected"

    print("Plus LoRA start")

    # checkpoint
    mpath = normalize_path(os.path.join(model_path, model))
    base_model = _load_umodel(mpath, device=device, model_type="checkpoint", verify_hash=True, cache_path=cache_path)
    if base_model.arch.get("AM", False):
        # Tensor inventory is authoritative even if stored AM29 metadata is stale.
        base_model.arch["AM29"] = (detect_anima_block_count(base_model.theta) == 40)

    zi_index = None
    if base_model.arch.get("ZI", False):
        zi_index = _build_zi_layer_index(base_model.theta)
        
    Wn_cache = {}
    for k, W in base_model.theta.items():
        if isinstance(W, torch.Tensor) and W.is_floating_point():
            Wn_cache[k] = float(torch.linalg.norm(W.detach().float()).item())
        else:
            Wn_cache[k] = 0.0

    def _get_Wn(key: str) -> float:
        return float(Wn_cache.get(key, 0.0))
        
    # ---- W0 norms (fixed) for order-independent budget ----
    # Both consumers need the same immutable, pre-bake norm values.
    # Share the dictionary rather than traversing every checkpoint tensor twice.
    W0_norm = Wn_cache

    def _get_W0n(key: str) -> float:
        return float(W0_norm.get(key, 0.0))

    blocks = (
        LBLOCKS_ZI if base_model.arch.get("ZI", False) else
        (LBLOCKS_FLUX if base_model.arch.get("FLUX", False) else
        (LBLOCKS_SDXL if base_model.arch.get("XL", False) else
        (anima_lblocks_for_arch(base_model.arch) if base_model.arch.get("AM", False) else (LBLOCKS_K2 if base_model.arch.get("K2", False) else LBLOCKS26))))
    )

    blocknum = (
        BLOCKIDZI if base_model.arch.get("ZI", False) else
        (BLOCKIDFLUX if base_model.arch.get("FLUX", False) else
        (BLOCKIDXLL if base_model.arch.get("XL", False) else
        (anima_blockids_for_arch(base_model.arch) if base_model.arch.get("AM", False) else (BLOCKIDK2 if base_model.arch.get("K2", False) else BLOCKID))))
    )

    keymap   = _build_keymap(base_model.theta)

    lr_strs   = []
    lora_meta = {}
    anima_mapping_log = []
    
    # ---- global normalization when baking many LoRAs ----
    n_loras = max(1, len(lora_list))
    if getattr(args, "bake_norm", "sqrt") == "mean":
        bake_norm = 1.0 / float(n_loras)
    elif getattr(args, "bake_norm", "sqrt") == "sqrt":
        bake_norm = 1.0 / math.sqrt(float(n_loras))
    else:
        bake_norm = 1.0
    bake_norm *= float(getattr(args, "bake_scale", 1.0))

    bake_unet_only = bool(getattr(args, "bake_unet_only", False))
    bake_rank_cap  = int(getattr(args, "bake_rank_cap", 0))
    bake_clamp_q   = float(getattr(args, "bake_clamp_q", 0.0))
    bake_delta_cap = float(getattr(args, "bake_delta_cap", 0.0))
    bake_clip_scale = float(getattr(args, "bake_clip_scale", 1.0))
    bake_delta_cap_user = float(getattr(args, "bake_delta_cap", 0.0))
    bake_guard = str(getattr(args, "bake_guard", "auto"))
    bake_guard_cap = float(getattr(args, "bake_guard_cap", 0.05))
    bake_guard_skip = float(getattr(args, "bake_guard_skip", 0.25))
    budget_spec = _parse_budget_spec(str(getattr(args, "bake_budget", "")).strip(), len(blocknum))
    use_budget = (budget_spec[0] != "off")

    # effective delta cap
    bake_delta_cap_eff = bake_delta_cap_user
    if bake_guard == "cap":
        bake_delta_cap_eff = bake_guard_cap
    elif bake_guard == "auto":
        if (n_loras >= 2) and (bake_delta_cap_user <= 0.0):
            bake_delta_cap_eff = bake_guard_cap
            
    bake_fp32      = bool(getattr(args, "bake_fp32", False))
    
    from collections import defaultdict
    sum_rho = defaultdict(float)
    
    if use_budget:
        print("Budget pass-1: collecting per-target update sums...")

        for lora_model, ratio_str in lora_list:
            lora_path = _resolve_lora_path(lora_model, model_path)
            lora_model_obj, meta, lisv2 = _load_lora(lora_path, device=device, cache_path=cache_path)
            anima_compat = prepare_anima_bake_compat(
                lora_model_obj.theta, meta, base_model.theta,
                source=getattr(args, "anima_lora_source", "auto"),
                inserted=getattr(args, "anima_inserted", "original"),
                inserted_scale=getattr(args, "anima_inserted_scale", 1.0),
            ) if base_model.arch.get("AM", False) else None

            g, weights, deep = parse_ratio_spec(ratio_str, len(blocknum))

            for down_k in tqdm(list(_iter_lora_down_keys(lora_model_obj.theta)), desc=f"Budget scan {lora_model}...", leave=False):
                bake_norm_use = bake_norm
                d, u, a = _pair_from_down_key(down_k)
                if d is None or (u not in lora_model_obj.theta) or (d not in lora_model_obj.theta):
                    continue
                if bake_unet_only and _is_text_encoder_lora_key(d):
                    continue
                
                if _is_text_encoder_lora_key(d):
                    bake_norm_use *= bake_clip_scale

                direct_te_target, direct_te_part = (None, None)
                te2_target, te2_part = (None, None)
                special_target, special_part = (None, None)

                if base_model.arch.get("XL", False):
                    direct_te_target, direct_te_part = resolve_sdxl_textenc_direct_target_any(d, keymap)
                    if direct_te_target is None:
                        te2_target, te2_part = resolve_sdxl_te2_target_any(d, keymap)
                        special_target, special_part = resolve_sdxl_special_unet_target_any(d, keymap)

                if direct_te_target is not None:
                    target_key = direct_te_target
                elif te2_target is not None:
                    target_key = te2_target
                elif special_target is not None:
                    target_key = special_target
                elif base_model.arch.get("K2", False):
                    target_key = krea2_resolve_target_any(d, base_model.theta)
                    if target_key is None or (target_key not in base_model.theta):
                        continue
                elif base_model.arch.get("AM", False):
                    target_entries = anima_resolve_targets_compatible(d, base_model.theta, anima_compat)
                    if not target_entries:
                        continue
                else:
                    full = convert_diffusers_name_to_compvis_cached(d, bool(lisv2))
                    msd  = full.split(".", 1)[0]
                    if base_model.arch.get("XL", False):
                        msd = msd.replace("lora_unet","diffusion_model").replace("lora_te1_text_model","0_transformer_text_model")
                    target_key = keymap.get(msd)
                    if target_key is None or (target_key not in base_model.theta):
                        continue

                if not base_model.arch.get("AM", False):
                    target_entries = [(target_key, 1.0)]

                for target_key, target_factor in target_entries:
                    # ratio (include bake_norm)
                    ratio_eff = _effective_ratio_for_target(
                        target_key,
                        g=g, weights=weights, deep=deep,
                        blockids=blocknum,
                        arch=base_model.arch,
                    )
                    ratio_eff = float(ratio_eff) * float(bake_norm_use) * float(target_factor)

                    down = lora_model_obj.theta[d]
                    up   = lora_model_obj.theta[u]
                    if not (isinstance(down, torch.Tensor) and isinstance(up, torch.Tensor)):
                        continue
                    dim = int(down.size(0))
                    alpha = lora_model_obj.theta.get(a, dim)
                    if alpha is None and isinstance(a, str) and a.endswith(".weight"):
                        alpha = lora_model_obj.theta.get(a[:-len(".weight")], dim)
                    if isinstance(alpha, torch.Tensor):
                        alpha = float(alpha.item())
                    sc = float(alpha) / float(dim)

                    # preprocess (same as apply side) to keep estimate consistent
                    up_p, down_p = _preprocess_up_down(up, down, rank_cap=bake_rank_cap, clamp_q=bake_clamp_q)

                    Wn0 = _get_W0n(target_key)
                    rho = _estimate_rel_update_bound(Wn0, up_p, down_p, sc=sc, ratio=ratio_eff)
                    if rho > 0.0:
                        sum_rho[target_key] += float(rho)

            lora_model_obj.release_tensors()

    for lora_model, ratio_str in lora_list:
        print(f"loading: {lora_model}")

        g, weights, deep = parse_ratio_spec(ratio_str, len(blocknum))
        lr_strs.append(ratio_str)

        lora_path = _resolve_lora_path(lora_model, model_path)
        lora_model_obj, meta, lisv2 = _load_lora(lora_path, device=device, cache_path=cache_path)
        lora_meta[lora_model_obj.sha256] = meta
        anima_compat = prepare_anima_bake_compat(
            lora_model_obj.theta, meta, base_model.theta,
            source=getattr(args, "anima_lora_source", "auto"),
            inserted=getattr(args, "anima_inserted", "original"),
            inserted_scale=getattr(args, "anima_inserted_scale", 1.0),
        ) if base_model.arch.get("AM", False) else None
        if anima_compat is not None:
            anima_mapping_log.append({"lora": str(lora_model), **anima_compat})

        # --- apply plan build ---
        plan = []  # (kind, target_key, part, down_k, up_k, alpha_k, ratio)
        unresolved = 0
        unresolved_examples = []
        for down_k in tqdm(list(_iter_lora_down_keys(lora_model_obj.theta)), desc=f"Planning {lora_model}..."):
            bake_norm_use = bake_norm
            d, u, a = _pair_from_down_key(down_k)
            if d is None:
                continue
            if (u not in lora_model_obj.theta) or (d not in lora_model_obj.theta):
                continue
            if bake_unet_only and _is_text_encoder_lora_key(d):
                continue
            if _is_text_encoder_lora_key(d):
                bake_norm_use *= bake_clip_scale
            
            if base_model.arch.get("ZI", False):
                target_key, part = zimage_resolve_target_any(d, zi_index)
                if target_key is None:
                    continue
                ratio = _effective_ratio_for_target(
                    target_key,
                    g=g, weights=weights, deep=deep,
                    blockids=blocknum,
                    arch=base_model.arch,
                )
                ratio = float(ratio) * float(bake_norm_use)
                plan.append(("zi", target_key, part, d, u, a, float(ratio)))
                continue
            
            if base_model.arch.get("XL", False):
                direct_te_target, direct_te_part = resolve_sdxl_textenc_direct_target_any(d, keymap)
                if direct_te_target is not None:
                    ratio = _effective_ratio_for_target(
                        direct_te_target,
                        g=g, weights=weights, deep=deep,
                        blockids=blocknum,
                        arch=base_model.arch,
                    )
                    ratio = float(ratio) * float(bake_norm_use)
                    kind = "fused" if direct_te_part in ("q", "k", "v") else "std"
                    plan.append((kind, direct_te_target, direct_te_part, d, u, a, float(ratio)))
                    continue

                te2_target, te2_part = resolve_sdxl_te2_target_any(d, keymap)
                if te2_target is not None:
                    ratio = _effective_ratio_for_target(
                        te2_target,
                        g=g, weights=weights, deep=deep,
                        blockids=blocknum,
                        arch=base_model.arch,
                    )
                    ratio = float(ratio) * float(bake_norm_use)
                    plan.append(("fused", te2_target, te2_part, d, u, a, float(ratio)))
                    continue
                
                special_target, special_part = resolve_sdxl_special_unet_target_any(d, keymap)
                if special_target is not None:
                    ratio = _effective_ratio_for_target(
                        special_target,
                        g=g, weights=weights, deep=deep,
                        blockids=blocknum,
                        arch=base_model.arch,
                    )
                    ratio = float(ratio) * float(bake_norm_use)
                    plan.append(("std", special_target, special_part, d, u, a, float(ratio)))
                    continue

            if base_model.arch.get("K2", False):
                target = krea2_resolve_target_any(d, base_model.theta)
                if target is None or target not in base_model.theta:
                    unresolved += 1
                    if len(unresolved_examples) < 12:
                        unresolved_examples.append(d)
                    continue
                ratio = _effective_ratio_for_target(
                    target,
                    g=g, weights=weights, deep=deep,
                    blockids=blocknum,
                    arch=base_model.arch,
                )
                ratio = float(ratio) * float(bake_norm_use)
                plan.append(("std", target, None, d, u, a, float(ratio)))
                continue

            if base_model.arch.get("AM", False):
                target_entries = anima_resolve_targets_compatible(d, base_model.theta, anima_compat)
                if not target_entries:
                    unresolved += 1
                    if len(unresolved_examples) < 12:
                        unresolved_examples.append(d)
                    continue
                for target, target_factor in target_entries:
                    ratio = _effective_ratio_for_target(
                        target, g=g, weights=weights, deep=deep,
                        blockids=blocknum, arch=base_model.arch,
                    )
                    ratio = float(ratio) * float(bake_norm_use) * float(target_factor)
                    plan.append(("std", target, None, d, u, a, float(ratio)))
                continue

            # standard (SD/SDXL/Flux)
            full = convert_diffusers_name_to_compvis_cached(d, lisv2)
            msd  = full.split(".", 1)[0]
            if base_model.arch.get("XL", False):
                msd = msd.replace("lora_unet","diffusion_model").replace("lora_te1_text_model","0_transformer_text_model")

            target = keymap.get(msd)
            if target is None:
                unresolved += 1
                if len(unresolved_examples) < 12:
                    unresolved_examples.append(d)
                continue

            ratio = _effective_ratio_for_target(
                target,
                g=g, weights=weights, deep=deep,
                blockids=blocknum,
                arch=base_model.arch,
            )
            ratio = float(ratio) * float(bake_norm_use)
            plan.append(("std", target, None, d, u, a, float(ratio)))

        print(f"[plan] {lora_model}: resolved={len(plan)} unresolved={unresolved}")
        if unresolved_examples:
            print("[plan] unresolved samples:")
            for s in unresolved_examples:
                print("  -", s)

        if anima_compat is not None:
            if not plan:
                raise ValueError(f"No compatible Anima LoRA targets found for {lora_model}; refusing to save an unchanged checkpoint")
            validate_anima_bake_shapes(
                [(tgt, down_k, up_k) for _kind, tgt, _part, down_k, up_k, _alpha, _ratio in plan],
                lora_model_obj.theta, base_model.theta,
            )

        # --- apply ---
        for kind, target_key, part, down_k, up_k, alpha_k, ratio in tqdm(plan, desc=f"Merging {lora_model}...", leave=False):
            if target_key not in base_model.theta:
                continue

            # alpha / scale
            down = lora_model_obj.theta[down_k]
            up   = lora_model_obj.theta[up_k]
            dim  = int(down.size(0))
            alpha = lora_model_obj.theta.get(alpha_k, dim)
            if alpha is None and isinstance(alpha_k, str) and alpha_k.endswith(".weight"):
                alpha = lora_model_obj.theta.get(alpha_k[:-len(".weight")], dim)

            sc = float(alpha) / float(dim)
            
            # preprocess (rank cap + clamp) on CPU tensors
            up_p, down_p = _preprocess_up_down(
                up, down, rank_cap=bake_rank_cap, clamp_q=bake_clamp_q
            )

            # ---- Guard: auto scale down / skip only problematic modules ----
            if bake_guard != "none":
                Wn = _get_Wn(target_key)
                rho = _estimate_rel_delta_bound(Wn, up_p, down_p, sc=sc, ratio=ratio)

                # too extreme -> skip this module only
                if (bake_guard_skip and bake_guard_skip > 0.0) and (rho > bake_guard_skip):
                    # (optional) log
                    # print(f"[guard-skip] {lora_model} :: {target_key} rho={rho:.3f} ratio={ratio:.4g}")
                    continue

                # cap -> scale ratio down to satisfy cap
                if (bake_delta_cap_eff and bake_delta_cap_eff > 0.0) and (rho > bake_delta_cap_eff):
                    ratio = float(ratio) * float(bake_delta_cap_eff / max(rho, 1e-12))
                    # (optional) log
                    # print(f"[guard-cap ] {lora_model} :: {target_key} rho={rho:.3f}->{bake_delta_cap_eff:.3f} ratio-> {ratio:.4g}")

            # delta cap (adjust ratio downward if too strong for this module)
            if bake_delta_cap > 0.0:
                # for zi we cap vs the actual target weight
                W_ref = base_model.theta.get(target_key)
                if isinstance(W_ref, torch.Tensor):
                    ratio = _apply_delta_cap_to_ratio(W_ref, up_p, down_p, sc=sc, ratio=ratio, cap=bake_delta_cap)

            # overwrite local up/down used below
            up, down = up_p, down_p
            
            if kind == "fused":
                W = base_model.theta.get(target_key)
                if not isinstance(W, torch.Tensor):
                    continue

                out = apply_zimage_lora_to_weight(
                    W, part=part,
                    up=up, down=down,
                    alpha=alpha,
                    ratio=ratio,
                )
                if out is not None:
                    base_model.theta[target_key] = out
                continue

            if kind == "zi":
                W = base_model.theta.get(target_key)
                if not isinstance(W, torch.Tensor):
                    continue

                out = apply_zimage_lora_to_weight(
                    W, part=part,
                    up=up, down=down,
                    alpha=alpha,
                    ratio=ratio,
                )
                if out is not None:
                    base_model.theta[target_key] = out
                continue

            W = base_model.theta[target_key]
            dev = W.device

            if bake_fp32 and isinstance(W, torch.Tensor) and W.is_floating_point():
                W_work = W.float()
                u = up.to(device=dev, dtype=torch.float32, non_blocking=False)
                d = down.to(device=dev, dtype=torch.float32, non_blocking=False)
                W_out = apply_lora_to_weight_inplace(W_work, u, d, sc, ratio)
                base_model.theta[target_key] = W_out.to(dtype=W.dtype)
            else:
                dt = W.dtype if (isinstance(W, torch.Tensor) and W.is_floating_point()) else torch.float32
                u = up.to(device=dev, dtype=dt, non_blocking=False)
                d = down.to(device=dev, dtype=dt, non_blocking=False)
                base_model.theta[target_key] = apply_lora_to_weight_inplace(W, u, d, sc, ratio)
            
        lora_model_obj.release_tensors()

    out_name = os.path.splitext(os.path.basename(output))[0]
    meta_new = {
        "sd_merge_models": json.dumps({
            "type": "pluslora-chattiori",
            "checkpoint_hash": base_model.sha256 or "",
            "lora_hash": ",".join([k for k in lora_meta.keys() if k]),
            "alpha_info": ",".join(lr_strs),
            "anima_bake_mappings": anima_mapping_log,
            "output_name": out_name,
        }),
        "checkpoint": json.dumps(base_model.metadata),
        "lora": json.dumps(lora_meta),
    }
    if args.memo is not None:
        meta_new["memo"] = args.memo

    baked = _make_checkpoint_model(base_model.theta, base_model, output=output, metadata=meta_new)
    print(f"Saving as {output}...")
    _save_umodel(baked, output, args=args)
    del base_model, baked
    print(f"Done! ({round(os.path.getsize(output)/1073741824, 2)}G)")


@torch.inference_mode()
def darelora(mainlora, lora_list, model, output, model_path, device="cpu", *, options=None):
    from .bake_options import BakeOptions
    args = options if options is not None else BakeOptions()

    cache_path = os.path.join(base_path(), "cache.json")
    model_path = normalize_path(model_path)
    if not model:
        return "ERROR: No model Selected"
    if not lora_list:
        return "ERROR: No LoRA Selected"

    print("Plus LoRA DARE start")

    mpath = normalize_path(os.path.join(model_path, model))
    base_model = _load_umodel(
        mpath,
        device=device,
        model_type="checkpoint",
        verify_hash=True,
        cache_path=cache_path,
    )
    if base_model.arch.get("AM", False):
        # Tensor inventory is authoritative even if stored AM29 metadata is stale.
        base_model.arch["AM29"] = (detect_anima_block_count(base_model.theta) == 40)

    zi_index = None
    if base_model.arch.get("ZI", False):
        zi_index = _build_zi_layer_index(base_model.theta)

    blocks = (
        LBLOCKS_ZI if base_model.arch.get("ZI", False) else
        (LBLOCKS_FLUX if base_model.arch.get("FLUX", False) else
         (LBLOCKS_SDXL if base_model.arch.get("XL", False) else
          (anima_lblocks_for_arch(base_model.arch) if base_model.arch.get("AM", False) else (LBLOCKS_K2 if base_model.arch.get("K2", False) else LBLOCKS26))))
    )
    blocknum = (
        BLOCKIDZI if base_model.arch.get("ZI", False) else
        (BLOCKIDFLUX if base_model.arch.get("FLUX", False) else
         (BLOCKIDXLL if base_model.arch.get("XL", False) else
          (anima_blockids_for_arch(base_model.arch) if base_model.arch.get("AM", False) else (BLOCKIDK2 if base_model.arch.get("K2", False) else BLOCKID))))
    )

    keymap = _build_keymap(base_model.theta)

    lam, p, scale = 1.5, 0.13, 0.2
    torch.manual_seed(0)

    lr_strs, lora_meta = [], {}
    anima_mapping_log = []

    for lora_model, ratio_str in lora_list:
        print(f"loading: {lora_model}")

        g, weights, deep = parse_ratio_spec(ratio_str, len(blocknum))
        lr_strs.append(ratio_str)

        lora_path = _resolve_lora_path(lora_model, model_path)
        lora_model_obj, meta, lisv2 = _load_lora(lora_path, device=device, cache_path=cache_path)
        lora_meta[lora_model_obj.sha256] = meta
        anima_compat = prepare_anima_bake_compat(
            lora_model_obj.theta, meta, base_model.theta,
            source=getattr(args, "anima_lora_source", "auto"),
            inserted=getattr(args, "anima_inserted", "original"),
            inserted_scale=getattr(args, "anima_inserted_scale", 1.0),
        ) if base_model.arch.get("AM", False) else None
        if anima_compat is not None:
            anima_mapping_log.append({"lora": str(lora_model), **anima_compat})

        lw = merge_weights_inplace(
            lora_model_obj.theta,
            lisv2,
            base_model.arch.get("XL", False),
            blocks,
            p,
            lam,
            scale,
            [1.0],
        )
        
        plan = build_apply_plan(
            lw.keys(),
            arch=base_model.arch,
            mlv2=lisv2,
            keymap=keymap,
            theta_0=base_model.theta,
            anima_compat=anima_compat,
        )
        print(f"[dare-plan] {lora_model}: resolved={len(plan)}")
        if anima_compat is not None:
            if not plan:
                raise ValueError(f"No compatible Anima LoRA targets found for {lora_model}; refusing to save an unchanged checkpoint")
            validate_anima_bake_shapes(
                [(item[4], item[1], item[2]) for item in plan], lw, base_model.theta,
            )

        for plan_item in tqdm(plan, desc=f"Applying {lora_model}...", leave=False):
            if len(plan_item) == 7:
                kind, down_k, up_k, alpha_k, tgt, part, target_factor = plan_item
            else:
                kind, down_k, up_k, alpha_k, tgt, part = plan_item
                target_factor = 1.0
            if down_k not in lw or up_k not in lw:
                continue

            target_key = tgt
            target_part = part
            
            if kind == "zi":
                if (target_key is None) or (target_key not in base_model.theta):
                    target_key, target_part = zimage_resolve_target_any(down_k, zi_index)
                if target_key is None or target_key not in base_model.theta:
                    continue

            elif base_model.arch.get("K2", False):
                if (target_key is None) or (target_key not in base_model.theta):
                    target_key = krea2_resolve_target_any(down_k, base_model.theta)
                if target_key is None or target_key not in base_model.theta:
                    continue

            elif base_model.arch.get("AM", False):
                if (target_key is None) or (target_key not in base_model.theta):
                    target_key = anima_resolve_target_any(down_k, base_model.theta)
                if target_key is None or target_key not in base_model.theta:
                    continue

            else:
                if target_key is None or target_key not in base_model.theta:
                    continue

            ratio = _effective_ratio_for_target(
                target_key,
                g=g,
                weights=weights,
                deep=deep,
                blockids=blocknum,
                arch=base_model.arch,
            )
            ratio *= float(target_factor)

            down = lw[down_k]
            up = lw[up_k]
            dim = int(down.size(0))

            alpha = lw.get(alpha_k, dim)
            if alpha is None and isinstance(alpha_k, str) and alpha_k.endswith(".weight"):
                alpha = lw.get(alpha_k[:-len(".weight")], dim)
            if isinstance(alpha, torch.Tensor):
                alpha = float(alpha.item())
            alpha = float(dim if alpha is None else alpha)

            sc = float(alpha) / float(dim)

            if kind in {"zi", "fused"}:
                W = base_model.theta.get(target_key)
                if not isinstance(W, torch.Tensor):
                    continue

                out = apply_zimage_lora_to_weight(
                    W,
                    part=target_part,
                    up=up,
                    down=down,
                    alpha=alpha,
                    ratio=ratio,
                )
                if out is not None:
                    base_model.theta[target_key] = out
                continue

            W = base_model.theta.get(target_key)
            if not isinstance(W, torch.Tensor):
                continue

            dev = W.device
            W32 = W.float()
            out = apply_lora_to_weight_inplace(
                W32,
                up.to(dev).float(),
                down.to(dev).float(),
                sc,
                ratio=ratio,
            )
            base_model.theta[target_key] = out.to(W.dtype)

        del lw
        lora_model_obj.release_tensors()

    out_name = os.path.splitext(os.path.basename(output))[0]
    meta_new = {
        "sd_merge_models": json.dumps({
            "type": "pluslora-chattiori",
            "checkpoint_hash": base_model.sha256,
            "lora_hash": ",".join([k for k in lora_meta.keys() if k]),
            "alpha_info": "DARE:" + ",".join(lr_strs),
            "anima_bake_mappings": anima_mapping_log,
            "output_name": out_name,
        }),
        "checkpoint": json.dumps(base_model.metadata),
        "lora": json.dumps(lora_meta),
    }
    if args.memo is not None:
        meta_new["memo"] = args.memo

    baked = _make_checkpoint_model(base_model.theta, base_model, output=output, metadata=meta_new)
    print(f"Saving as {output}...")
    _save_umodel(baked, output, args=args)
    print(f"Done! ({round(os.path.getsize(output)/1073741824, 2)}G)")
