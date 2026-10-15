"""Components services."""
from __future__ import annotations

from .architecture import detect_arch
from tqdm.auto import tqdm
import torch


def _normalize_components_list(alpha_text: str):
    # "UNet, CLIP-L, VAE" -> {'unet','clip-l','vae'}
    if not alpha_text:
        return set()

    tokens = [t.strip().lower() for t in alpha_text.replace(";", ",").split(",") if t.strip()]
    syn = {
        "u": "unet", "unet": "unet",
        "v": "vae", "vae": "vae",
        "clip": "clip", "text": "clip", "te": "clip",
        "clip-l": "clip-l", "clipl": "clip-l", "clip_l": "clip-l", "l": "clip-l", "text-l": "clip-l",
        "clip-g": "clip-g", "clipg": "clip-g", "clip_g": "clip-g", "g": "clip-g", "text-g": "clip-g",
        "denoiser": "transformer", "denoise": "transformer", "transformer": "transformer", "mmdit": "transformer",
        "t5": "text", "t5-xxl": "text", "text1": "text", "text2": "text2",
        "all": "all",
    }

    mapped = []
    for t in tokens:
        tt = syn.get(t, None)
        if tt is None:
            try:
                float(t)
                continue
            except Exception:
                continue
        mapped.append(tt)

    if (not mapped) or ("all" in mapped):
        return {"unet", "vae", "clip-l", "clip-g", "clip", "transformer", "text", "text2"}

    return set(mapped)


def _parse_components_with_only(alpha_text: str):
    if not alpha_text:
        return set(), set()

    tokens = [t.strip().lower() for t in alpha_text.replace(";", ",").split(",") if t.strip()]

    syn = {
        "u": "unet", "unet": "unet",
        "v": "vae", "vae": "vae",
        "clip": "clip", "text": "clip", "te": "clip",
        "clip-l": "clip-l", "clipl": "clip-l", "clip_l": "clip-l", "l": "clip-l", "text-l": "clip-l",
        "clip-g": "clip-g", "clipg": "clip-g", "clip_g": "clip-g", "g": "clip-g", "text-g": "clip-g",
        "denoiser":"transformer", "denoise":"transformer", "transformer":"transformer", "mmdit":"transformer",
        "t5":"text", "t5-xxl":"text", "text1":"text", "text2":"text2",
        "all": "all",
    }

    all_set = {"unet", "vae", "clip-l", "clip-g", "clip", "transformer", "text", "text2"}

    comps = set()
    only  = set()

    for t in tokens:
        is_only = False
        if t.endswith("_only"):
            is_only = True
            t = t[:-5]

        try:
            float(t)
            continue
        except Exception:
            pass

        t = syn.get(t, None)
        if t is None:
            continue

        if t == "all":
            return set(all_set), set()

        if t in all_set:
            comps.add(t)
            if is_only:
                only.add(t)

    return comps, only


def _component_prefix_map(arch: dict) -> dict[str, list[str]]:
    if arch.get("FLUX", False):
        return {
            "transformer": ["transformer."],
            "vae":         ["vae.", "first_stage_model."],
            "text":        ["text_encoder.", "conditioner.embedders.", "clip.", "t5."],
            "text2":       ["text_encoder_2."],
            "unet":        ["transformer."],
            "clip":        ["text_encoder.", "text_encoder_2.", "conditioner.embedders.", "clip.", "t5."],
            "clip-l":      ["text_encoder."],
            "clip-g":      ["text_encoder_2."],
        }

    if arch.get("XL", False):
        return {
            "unet":   ["model.diffusion_model."],
            "vae":    ["first_stage_model."],
            "clip-l": [
                "conditioner.embedders.0.",
                "text_encoders.encoder_l.",
                "clip_l.", "clip_l/"
            ],
            "clip-g": [
                "conditioner.embedders.1.",
                "text_encoders.encoder_g.",
                "clip_g.", "clip_g/"
            ],
            "clip": [
                "conditioner.embedders.",
                "text_encoders.", "clip_l.", "clip_g."
            ],
            "text": [
                "conditioner.embedders.",
                "text_encoders."
            ],
            "text2": [],
            "transformer": ["model.diffusion_model."],
        }

    if arch.get("ZI", False):
        return {
            "unet":        ["model.diffusion_model."],
            "transformer": ["model.diffusion_model."],
            "vae":         ["first_stage_model.", "vae."],
            "text":        ["text_encoders.qwen3_4b.transformer.", "qwen3_4b.", "cap_embedder.", "text_encoders.qwen3_4b."],
            "text2":       [],
            "clip":        ["text_encoders.qwen3_4b.transformer.", "qwen3_4b.", "cap_embedder.", "model.diffusion_model.cap_embedder.", "text_encoders.qwen3_4b."],
            "clip-l":      ["qwen3_4b.", "text_encoders.qwen3_4b."],
            "clip-g":      ["cap_embedder.", "model.diffusion_model.cap_embedder."],
        }
        
    if arch.get("K2", False):
        roots = ("first.", "blocks.", "tmlp.", "tproj.", "txtmlp.", "txtfusion.", "last.")
        prefixes = []
        for wrapper in ("", "model.diffusion_model.", "diffusion_model.", "transformer."):
            prefixes.extend(wrapper + root for root in roots)
        return {
            "unet":        list(prefixes),
            "transformer": list(prefixes),
            "vae":         ["vae.", "first_stage_model.", "model.vae."],
            "text":        ["text_encoder.", "text_encoders.", "qwen3_vl.", "conditioner."],
            "text2":       [],
            "clip":        ["text_encoder.", "text_encoders.", "qwen3_vl.", "conditioner."],
            "clip-l":      [],
            "clip-g":      [],
        }

    if arch.get("AM", False):
        return {
            "unet":        ["model.diffusion_model."],
            "transformer": ["model.diffusion_model."],
            "vae":         ["first_stage_model.", "vae."],
            "text":        ["text_encoders.qwen3_06b.", "text_encoders.qwen3_06b_base.", "cond_stage_model.qwen3_06b."],
            "text2":       [],
            "clip":        ["text_encoders.qwen3_06b.", "text_encoders.qwen3_06b_base.", "cond_stage_model.qwen3_06b."],
            "clip-l":      ["text_encoders.qwen3_06b.", "text_encoders.qwen3_06b_base.", "cond_stage_model.qwen3_06b."],
            "clip-g":      [],
        }

    # SD1.x / SD2.x (non-XL, non-Flux, non-ZI)
    return {
        "unet": ["model.diffusion_model."],
        "vae":  ["first_stage_model."],
        "clip": ["cond_stage_model.", "clip."],
        "text": ["cond_stage_model.", "clip."],
        "text2": [],
        "transformer": ["model.diffusion_model."],
    }


def _key_belongs_to_component(key: str, prefixes: list[str]) -> bool:
    for p in prefixes:
        if key.startswith(p):
            return True
        if p.endswith(".") and key.startswith(p[:-1] + "/"):
            return True
    return False


def _best_prefix_match(k: str, prefixes: list[str]) -> str | None:
    best = None
    best_len = -1
    for p in prefixes:
        if k.startswith(p) and len(p) > best_len:
            best = p
            best_len = len(p)
    return best


def _suffix_candidates(k: str):
    cands = [k]
    if k.startswith("transformer."):
        cands.append(k[len("transformer."):])
    if k.startswith("transformer.model."):
        cands.append(k[len("transformer."):])
    if not k.startswith("model."):
        cands.append("model." + k)
    seen = set()
    out = []
    for x in cands:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def normalize_external_text_encoder(theta_src: dict, arch: dict) -> dict:
    if not isinstance(theta_src, dict) or not theta_src:
        return theta_src

    if arch.get("AM", False):
        te_root = "text_encoders.qwen3_06b."
        raw_model_prefix = te_root + "transformer."
        ok_prefixes = (
            "text_encoders.qwen3_06b.",
            "text_encoders.qwen3_06b_base.",
            "cond_stage_model.qwen3_06b.",
            "qwen3_06b.",
            "qwen3_06b_base.",
        )
    elif arch.get("ZI", False):
        te_root = "text_encoders.qwen3_4b."
        raw_model_prefix = te_root + "transformer."
        ok_prefixes = (
            "text_encoders.qwen3_4b.",
            "cond_stage_model.qwen3_4b.",
            "qwen3_4b.",
        )
    else:
        return theta_src

    def is_raw_qwen_key(k: str) -> bool:
        return k.startswith((
            "model.layers.", "model.embed_tokens.", "model.norm.", "lm_head.",
            "transformer.model.layers.", "transformer.model.embed_tokens.", "transformer.model.norm.", "transformer.lm_head.",
        )) or (k in ("logit_scale",))

    def map_key(k: str) -> str:
        if k.startswith("cond_stage_model.qwen3_06b.") and arch.get("AM", False):
            return te_root + k[len("cond_stage_model.qwen3_06b."):]
        if k.startswith("cond_stage_model.qwen3_4b.") and arch.get("ZI", False):
            return te_root + k[len("cond_stage_model.qwen3_4b."):]
        if k.startswith("qwen3_06b.") and arch.get("AM", False):
            return te_root + k[len("qwen3_06b."):]
        if k.startswith("qwen3_4b.") and arch.get("ZI", False):
            return te_root + k[len("qwen3_4b."):]

        if k.startswith(ok_prefixes):
            return k

        if k == "logit_scale":
            return te_root + "logit_scale"

        if k.startswith("transformer."):
            return te_root + k

        if k.startswith("model.") or k.startswith("lm_head."):
            return raw_model_prefix + k

        return k

    has_raw = any(is_raw_qwen_key(k) for k in theta_src.keys())
    has_any_ok = any(k.startswith(ok_prefixes) for k in theta_src.keys())

    if not has_raw and has_any_ok:
        return theta_src

    out = {}
    for k, v in theta_src.items():
        nk = map_key(k)
        out[nk] = v
    return out


@torch.inference_mode()
def _swap_components_inplace(
    theta_dst: dict,
    theta_src: dict,
    components: set[str],
    arch: dict,
    *,
    src_only: set[str] | None = None,
):
    if all(not v for v in arch.values()):
        arch, theta_src = detect_arch(theta_src)

    pref = _component_prefix_map(arch)

    selected = {c for c in (components or set()) if c in pref and pref.get(c)}
    prefixes = [p for c in selected for p in pref.get(c, [])]

    if not prefixes:
        return 0, 0, 0, theta_dst

    only = set(src_only or set())
    do_only = bool(only & selected)

    suffix_map = None
    if do_only:
        p_sorted = sorted(prefixes, key=len, reverse=True)
        suffix_map = {}
        for kd in theta_dst.keys():
            mp = _best_prefix_match(kd, p_sorted)
            if mp is None:
                continue
            suf = kd[len(mp):]
            if suf and (suf not in suffix_map):
                suffix_map[suf] = kd

    moved, created, skipped_shape = 0, 0, 0

    for k, v in tqdm(theta_src.items(), desc="Swapping components...", unit="param"):
        if not do_only:
            if not _key_belongs_to_component(k, prefixes):
                continue
            k_use = k
        else:
            k_use = None
            if k in theta_dst:
                k_use = k
            else:
                for cand in _suffix_candidates(k):
                    kk = suffix_map.get(cand) if suffix_map is not None else None
                    if kk is not None:
                        k_use = kk
                        break
                    
                if k_use is None:
                    k_use = prefixes[0] + k

        if k_use in theta_dst:
            dv = theta_dst[k_use]
            if hasattr(dv, "shape") and hasattr(v, "shape") and tuple(dv.shape) != tuple(v.shape):
                skipped_shape += 1
                continue

            if isinstance(dv, torch.Tensor) and isinstance(v, torch.Tensor):
                vv = v
                if vv.dtype != dv.dtype or vv.device != dv.device:
                    vv = vv.to(device=dv.device, dtype=dv.dtype)
                dv.copy_(vv)
                theta_dst[k_use] = dv
            else:
                theta_dst[k_use] = v
            moved += 1
        else:
            theta_dst[k_use] = v
            created += 1

    return moved, created, skipped_shape, theta_dst
