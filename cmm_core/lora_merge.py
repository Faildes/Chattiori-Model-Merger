"""Lora merge services."""
from __future__ import annotations

from .block_tables import BLOCKID
from .block_tables import BLOCKIDAM
from .block_tables import BLOCKIDFLUX
from .block_tables import BLOCKIDK2
from .block_tables import BLOCKIDXLL
from .block_tables import BLOCKIDZI
from .cache import base_path
from .cache import normalize_path
from .lora_io import _load_lora
from .lora_io import _make_lora_model
from .lora_io import _save_umodel
from .lora_krea2 import _krea2_strip_lora_suffix
from .lora_plan import _effective_ratio_for_target
from .lora_plan import _iter_lora_down_keys
from .lora_plan import _pair_from_down_key
from .lora_plan import convert_diffusers_name_to_compvis_cached
from .lora_spec import _resolve_lora_path
from .lora_spec import parse_ratio_spec
from .lora_tensor import CLAMP_QUANTILE_DEFAULT
from .lora_tensor import _clamp_uv_quantile_inplace
from .lora_tensor import _compress_uv_rankcap_dimstyle
from .lora_tensor import _to_2d_up_down
from .lora_zimage import _ZI_LAYER_RE
from .lora_zimage import _am_target_key_from_lora_down
from .lora_zimage import zimage_resolve_target
from tqdm.auto import tqdm
import json
import math
import os
import re
import torch


def _infer_arch_from_lora_keys(keys: list[str]) -> tuple[bool, bool, bool]:
    """
    return (isxl, isflux, iszi)  heuristic
    """
    arch = {"XL": False, "FLUX": False, "ZI": False, "AM": False, "K2": False}

    # Krea 2
    for k in keys:
        kl = k.lower()
        if ("txtfusion" in kl) or re.search(r"(?:^|[._])blocks[._]\d+[._]attn[._]w[qkvo](?:[._]|$)", kl):
            arch["K2"] = True
            return arch

    # AM (Anima)
    for k in keys:
        if (
            "lora_unet_blocks_" in k
            or "lora_te_layers_" in k
            or re.match(
                r"^(?:base_model\.model\.)?(?:(?:transformer\.)?core\.|transformer\.)?"
                r"transformer_blocks\.\d+\.(?:attn[12]|ff|norm[123])\..*\.lora_(?:A|B|down|up)\.weight$",
                k,
            )
            or re.match(r"^(?:model\.)?diffusion_model\.blocks\.\d+\..*\.lora_(?:A|B|down|up)\.weight$", k)
            or re.match(r"^(?:model\.)?diffusion_model\.final_layer\..*\.lora_(?:A|B|down|up)\.weight$", k)
            or re.match(r"^(?:model\.)?diffusion_model\.llm_adapter\.blocks\.\d+\..*\.lora_(?:A|B|down|up)\.weight$", k)
        ):
            arch["AM"] = True
            return arch
        
    # Z-Image / DiT
    for k in keys:
        if _ZI_LAYER_RE.match(k) or "diffusion_model.layers." in k or "diffusion_model_layers_" in k:
            arch["ZI"] = True
            return arch
        if "context_refiner" in k or "noise_refiner" in k:
            arch["ZI"] = True
            return arch

    # SDXL 
    for k in keys:
        if k.startswith("lora_te2_") or "te2_text_model" in k or "lora_te2_text_model_encoder_layers_" in k:
            arch["XL"] = True
            return arch

    # Flux
    for k in keys:
        if "text_encoders" in k or "qwen" in k:
            arch["FLUX"] = True
            return arch

    return arch


def _canonical_lora_base(down_k: str) -> str | None:
    """
    '...lora_A.weight' or '...lora_down.weight' -> base (without suffix)
    """
    if down_k.endswith(".lora_A.weight"):
        return down_k[:-len(".lora_A.weight")]
    if down_k.endswith(".lora_down.weight"):
        return down_k[:-len(".lora_down.weight")]
    return None


_SDXL_TE1_DIRECT_PREFIXES = (
    "text_encoders.clip_l.transformer.text_model.",
    "conditioner.embedders.0.model.transformer.text_model.",
)


_SDXL_TE2_DIRECT_PREFIXES = (
    "text_encoders.clip_g.transformer.text_model.",
    "conditioner.embedders.1.model.transformer.text_model.",
)


def _strip_any_model_prefix(s: str, prefixes: tuple[str, ...]) -> str | None:
    for p in prefixes:
        if s.startswith(p):
            return s[len(p):]
    return None


def _direct_unet_base_to_kohya(base: str) -> str | None:
    b = base
    if b.startswith("model.diffusion_model."):
        b = b[len("model.diffusion_model."):]
    elif b.startswith("diffusion_model."):
        b = b[len("diffusion_model."):]
    else:
        return None
    return "lora_unet_" + b.replace(".", "_")


def _direct_sdxl_textenc_base_to_kohya(base: str) -> str | None:
    rest = _strip_any_model_prefix(base, _SDXL_TE1_DIRECT_PREFIXES)
    if rest is not None:
        if rest.startswith("encoder.layers."):
            m = re.match(r"^encoder\.layers\.(\d+)\.(.+)$", rest)
            if m:
                return f"lora_te1_text_model_encoder_layers_{m.group(1)}_{m.group(2).replace('.', '_')}"
        if rest.startswith("embeddings."):
            return "lora_te1_text_model_" + rest.replace(".", "_")
        if rest == "final_layer_norm":
            return "lora_te1_text_model_final_layer_norm"

    rest = _strip_any_model_prefix(base, _SDXL_TE2_DIRECT_PREFIXES)
    if rest is not None:
        if rest.startswith("encoder.layers."):
            m = re.match(r"^encoder\.layers\.(\d+)\.(.+)$", rest)
            if m:
                return f"lora_te2_text_model_encoder_layers_{m.group(1)}_{m.group(2).replace('.', '_')}"
        if rest.startswith("embeddings."):
            return "lora_te2_text_model_" + rest.replace(".", "_")
        if rest == "final_layer_norm":
            return "lora_te2_text_model_final_layer_norm"

    if base in ("text_encoders.clip_l.text_projection", "conditioner.embedders.0.model.text_projection"):
        return "lora_te1_text_projection"
    if base in ("text_encoders.clip_g.text_projection", "conditioner.embedders.1.model.text_projection"):
        return "lora_te2_text_projection"

    return None


def _normalized_compvis_to_kohya_base(full: str) -> str | None:
    if full.startswith("diffusion_model_input_blocks_"):
        return "lora_unet_" + full[len("diffusion_model_"):]
    if full.startswith("diffusion_model_middle_block_"):
        return "lora_unet_" + full[len("diffusion_model_"):]
    if full.startswith("diffusion_model_output_blocks_"):
        return "lora_unet_" + full[len("diffusion_model_"):]
    if full.startswith("diffusion_model_out_"):
        return "lora_unet_" + full[len("diffusion_model_"):]

    if full.startswith("0_transformer_text_model_"):
        return "lora_te1_" + full[len("0_transformer_"):]
    if full.startswith("transformer_text_model_"):
        return "lora_te1_" + full[len("transformer_"):]

    return None


def canonical_kohya_base_from_down_key(down_k: str, *, arch: dict, lisv2: bool) -> str | None:
    base = _canonical_lora_base(down_k)
    if base is None:
        return None

    # already kohya-style
    if base.startswith(("lora_unet_", "lora_te_", "lora_te1_", "lora_te2_", "lora_vae_", "lora_first_stage_model_")):
        return base

    # direct unet
    k = _direct_unet_base_to_kohya(base)
    if k is not None:
        return k

    # direct sdxl text encoder
    if arch.get("XL", False):
        k = _direct_sdxl_textenc_base_to_kohya(base)
        if k is not None:
            return k

    # fallback through normalized converted name
    full = convert_diffusers_name_to_compvis_cached(down_k, bool(lisv2))
    k = _normalized_compvis_to_kohya_base(full)
    if k is not None:
        return k

    # last resort: keep original stripped base
    return base


@torch.inference_mode()
def merge_loras_only(
    lora_list: list[list[str]],
    output: str,
    model_path: str,
    device: str = "cpu",
    *,
    merge_rank: int = 64,
    arch_set: str = "auto",
    merge_norm="none",
    merge_scale=1.0,
    unet_only=False,
    clamp_quantile: float = CLAMP_QUANTILE_DEFAULT,
    intermediate_mult: int = 4,
    options=None
):
    from .bake_options import BakeOptions
    args = options if options is not None else BakeOptions()

    cache_path = os.path.join(base_path(), "cache.json")

    model_path = normalize_path(model_path)
    if not lora_list:
        return "ERROR: No LoRA Selected"

    print("Merge LoRAs start")
    print(f"Output: {output}")
    print(f"merge_rank(target): {merge_rank}  (0=keep as-is per module)")
    print(f"arch: {arch_set}")
    print(f"merge_norm: {merge_norm}  merge_scale: {merge_scale}")
    print(f"clamp_quantile: {clamp_quantile}  intermediate_mult: {intermediate_mult}")

    # arch decision
    arch = {"XL": False, "FLUX": False, "ZI": False, "AM": False, "K2": False}
    decided = False
    blocknum = None

    merged_meta = {}
    merged_sources = []

    n_src = max(1, len(lora_list))
    if merge_norm == "mean":
        global_norm = 1.0 / n_src
    elif merge_norm == "sqrt":
        global_norm = 1.0 / math.sqrt(n_src)
    else:
        global_norm = 1.0
    global_norm *= float(merge_scale)

    # base -> state(U,V,is_conv,shape_info,out_ch,in_flat)
    merged: dict[str, dict] = {}

    # intermediate keep rank
    k_soft = 0
    if merge_rank > 0:
        k_soft = max(int(merge_rank), 1) * max(int(intermediate_mult), 1)

    for lora_model, ratio_str in lora_list:
        lpath = _resolve_lora_path(lora_model, model_path)
        print(f"loading lora: {lora_model}")

        lora_obj, meta, lisv2 = _load_lora(lpath, device=device, cache_path=cache_path)
        merged_meta[lora_obj.sha256] = meta
        merged_sources.append({"name": lora_model, "hash": lora_obj.sha256, "ratio": ratio_str})

        if not decided:
            if arch_set == "auto":
                arch = _infer_arch_from_lora_keys(list(lora_obj.theta.keys()))
            else:
                arch["XL"] = (arch_set == "sdxl")
                arch["FLUX"] = (arch_set == "flux")
                arch["ZI"] = (arch_set == "zi")
                arch["AM"] = (arch_set == "am")
                arch["K2"] = (arch_set in {"k2", "krea2"})

            blocknum = (
                BLOCKIDZI if arch["ZI"] else
                (BLOCKIDFLUX if arch["FLUX"] else
                (BLOCKIDXLL if arch["XL"] else
                (BLOCKIDAM if arch["AM"] else (BLOCKIDK2 if arch["K2"] else BLOCKID))))
            )
            decided = True
            print(f"detected arch: isxl={arch['XL']} isflux={arch['FLUX']} iszi={arch['ZI']} isam={arch['AM']} isk2={arch.get('K2', False)} (blocklen={len(blocknum)})")

        g, weights, deep = parse_ratio_spec(ratio_str, len(blocknum))

        for down_k in tqdm(list(_iter_lora_down_keys(lora_obj.theta)), desc=f"Merging factors {lora_model}..."):
            d, u, a = _pair_from_down_key(down_k)
            if d is None:
                continue
            if (u not in lora_obj.theta) or (d not in lora_obj.theta):
                continue

            base = canonical_kohya_base_from_down_key(
                d,
                arch=arch,
                lisv2=bool(lisv2),
            )
            if base is None:
                continue

            if unet_only:
                if ("lora_te" in base) or ("text_encoder" in base) or ("te_" in base):
                    continue

            down = lora_obj.theta[d]
            up = lora_obj.theta[u]
            if not (isinstance(down, torch.Tensor) and isinstance(up, torch.Tensor)):
                continue

            rank = int(down.size(0))
            alpha = lora_obj.theta.get(a, rank)
            if alpha is None and isinstance(a, str) and a.endswith(".weight"):
                alpha = lora_obj.theta.get(a[:-len(".weight")], rank)
            if isinstance(alpha, torch.Tensor):
                alpha = float(alpha.item())
            alpha = float(rank if alpha is None else alpha)

            # ratio target key (block/elementals)
            if arch["ZI"]:
                tgt, _part = zimage_resolve_target(d)
                target_key = tgt if tgt is not None else d
            elif arch["K2"]:
                base = _krea2_strip_lora_suffix(d)
                target_key = base
            elif arch["AM"]:
                target_key = _am_target_key_from_lora_down(d) or d
            else:
                full = convert_diffusers_name_to_compvis_cached(d, bool(lisv2))
                msd = full.split(".", 1)[0]
                if arch["XL"]:
                    msd = msd.replace("lora_unet", "diffusion_model").replace("lora_te1_text_model", "0_transformer_text_model")
                target_key = msd

            ratio_eff = _effective_ratio_for_target(
                target_key,
                g=g, weights=weights, deep=deep,
                blockids=blocknum,
                arch=arch,
            )

            # bake scale = ratio * (alpha/rank)
            s = global_norm * float(ratio_eff) * (float(alpha) / float(rank))
            if s == 0.0:
                continue

            up2d, down2d, is_conv, shape_info = _to_2d_up_down(up, down)
            if up2d.ndim != 2 or down2d.ndim != 2:
                continue
            out_ch = int(up2d.shape[0])
            r_up = int(up2d.shape[1])
            r_dn = int(down2d.shape[0])
            if r_up != r_dn:
                continue
            in_flat = int(down2d.shape[1])

            sign = -1.0 if s < 0 else 1.0
            fac = math.sqrt(abs(float(s)))

            U_add = up2d.to(dtype=torch.float32, device="cpu") * fac
            V_add = down2d.to(dtype=torch.float32, device="cpu") * (fac * sign)

            st = merged.get(base)
            if st is None:
                merged[base] = {
                    "U": U_add,
                    "V": V_add,
                    "is_conv": bool(is_conv),
                    "shape_info": shape_info,
                    "out_ch": out_ch,
                    "in_flat": in_flat,
                }
            else:
                if int(st["out_ch"]) != out_ch or int(st["in_flat"]) != in_flat:
                    continue

                st["U"] = torch.cat([st["U"], U_add], dim=1)  # out x (k+rank)
                st["V"] = torch.cat([st["V"], V_add], dim=0)  # (k+rank) x in

                if (merge_rank > 0) and (k_soft > 0) and (int(st["U"].shape[1]) > k_soft):
                    st["U"], st["V"] = _compress_uv_rankcap_dimstyle(st["U"], st["V"], int(k_soft))

        del lora_obj

    # finalize + save
    out_sd = {}

    for base, st in tqdm(list(merged.items()), desc="Finalizing merged LoRA..."):
        U = st["U"]
        V = st["V"]
        is_conv = bool(st["is_conv"])
        out_ch = int(st["out_ch"])
        in_flat = int(st["in_flat"])

        k = int(U.shape[1])
        if k <= 0:
            continue
        if merge_rank > 0:
            U, V = _compress_uv_rankcap_dimstyle(U, V, int(merge_rank))
            r = int(U.shape[1])
            if r < int(merge_rank):
                pad = int(merge_rank) - r
                U = torch.cat([U, torch.zeros((U.shape[0], pad), dtype=U.dtype, device=U.device)], dim=1)
                V = torch.cat([V, torch.zeros((pad, V.shape[1]), dtype=V.dtype, device=V.device)], dim=0)
                r = int(merge_rank)
        else:
            r = int(U.shape[1])

        # clamp
        U, V = _clamp_uv_quantile_inplace(U, V, clamp_quantile)

        # reshape back to kohya style
        if is_conv:
            in_ch, kh, kw = st["shape_info"]
            down_t = V.reshape(r, int(in_ch), int(kh), int(kw))
            up_t = U.reshape(out_ch, r, 1, 1)
        else:
            down_t = V.reshape(r, in_flat)
            up_t = U.reshape(out_ch, r)

        # save dtype
        up_t = up_t.contiguous().cpu().to(torch.float16)
        down_t = down_t.contiguous().cpu().to(torch.float16)

        # output keys (kohya)
        down_k = base + ".lora_down.weight"
        up_k = base + ".lora_up.weight"
        alpha_k = base + ".alpha"

        out_sd[down_k] = down_t
        out_sd[up_k] = up_t
        out_sd[alpha_k] = torch.tensor(float(r), dtype=torch.float32)

    meta_new = {
        "sd_merge_models": json.dumps({
            "type": "lora-merge-chattiori-dim",
            "merge_rank_target": int(merge_rank),
            "intermediate_mult": int(intermediate_mult),
            "clamp_quantile": float(clamp_quantile),
            "arch": ("zi" if arch["ZI"] else ("flux" if arch["FLUX"] else ("sdxl" if arch["XL"] else ("am" if arch["AM"] else ("krea2" if arch["K2"] else "sd"))))),
            "merge_norm": str(merge_norm),
            "merge_scale": float(merge_scale),
            "sources": merged_sources,
            "output_name": os.path.splitext(os.path.basename(output))[0],
        }),
        "lora": json.dumps(merged_meta),
    }
    
    merged_lora_model = _make_lora_model(out_sd, output=output, metadata=meta_new, arch=arch)
    print(f"Saving merged LoRA as {output}...")
    _save_umodel(merged_lora_model, output, args=args)

    print(f"Done! {round(os.path.getsize(output)/1073741824, 3)}G")
