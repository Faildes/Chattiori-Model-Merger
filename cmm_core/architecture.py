"""Architecture definitions."""
from __future__ import annotations

from .anima_topology import detect_anima_block_count
from .block_tables import ANIMA29_BLOCK_COUNT
from .block_tables import ANIMA_BASE_BLOCK_COUNT
from .block_tables import ANIMA_KEY_PREFIXES
from .block_tables import BLOCKID
from .block_tables import EXTRA_ELEM_TAGS
from .block_tables import NUM_INPUT_BLOCKS
from .block_tables import NUM_MID_BLOCK
from .block_tables import NUM_TOTAL_BLOCKS
from .block_tables import _re_flux_any_num
from .block_tables import _re_inp
from .block_tables import _re_mid
from .block_tables import _re_out
from .block_tables import _re_xl_tf
from functools import lru_cache
from typing import Tuple
import re


def detect_arch(theta):
    keys = list(theta.keys())

    # -------------------------
    # Krea 2 detection
    # Official SingleStreamDiT checkpoints expose first.*, blocks.0..27.*,
    # txtfusion.projector.* and last.*.  Prefixes used by wrapper checkpoints
    # (model.diffusion_model./diffusion_model./transformer.) are accepted too.
    # -------------------------
    def _strip_krea2_prefix(k: str) -> str:
        for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
            if k.startswith(prefix):
                return k[len(prefix):]
        return k

    krea2_roots = [_strip_krea2_prefix(k) for k in keys]
    has_krea2_projector = any(k == "txtfusion.projector.weight" for k in krea2_roots)
    has_krea2_first = any(k == "first.weight" for k in krea2_roots)
    has_krea2_attn = any(re.match(r"^blocks\.\d+\.attn\.w[qkvo]\.weight$", k) for k in krea2_roots)
    isk2 = bool(has_krea2_projector and (has_krea2_first or has_krea2_attn))

    # -------------------------
    # Anima (AM) detection
    # -------------------------
    def _is_am_key(k: str) -> bool:
        # diffusion signature (DiT blocks + adaln + proj names)
        if (".blocks." in k or k.startswith(("blocks.", "net.blocks.", "model.diffusion_model.blocks."))):
            if ("adaln_modulation_" in k) or (".q_proj.weight" in k) or (".k_proj.weight" in k) or (".v_proj.weight" in k):
                return True
            if (".self_attn." in k) or (".cross_attn." in k):
                return True
        # diffusion head / adapters
        if (
            "final_layer.linear.weight" in k
            or "final_layer.adaln_modulation" in k
            or "llm_adapter." in k
            or "t_embedding_norm" in k
            or (k.startswith(("diffusion_model.final_layer.", "model.diffusion_model.final_layer.", "net.final_layer.", "final_layer.")) and ".lora_" in k)
            or (k.startswith(("diffusion_model.llm_adapter.", "model.diffusion_model.llm_adapter.", "net.llm_adapter.", "llm_adapter.")) and ".lora_" in k)
        ):
            return True
        # AIO text encoder signature
        if k.startswith("cond_stage_model.qwen3_06b."):
            return True
        return False

    # ComfyUI model_detection.py uses the LLM-adapter q_proj as the Anima
    # family signature and derives depth by counting blocks.  Mirror that
    # behaviour while accepting both requested key roots.
    # Primary supported roots.  Historical unwrapped/diffusion_model roots stay
    # as read-compatibility fallbacks, but new detection is defined by these two.
    _am_prefixes = ANIMA_KEY_PREFIXES + ("diffusion_model.", "")
    def _am_has(suffix: str) -> bool:
        return any((prefix + suffix) in theta for prefix in _am_prefixes)

    has_am_signature = (
        _am_has("llm_adapter.blocks.0.cross_attn.q_proj.weight")
        and _am_has("x_embedder.proj.1.weight")
    )
    isam = (not isk2) and (has_am_signature or any(_is_am_key(k) for k in keys))
    am_block_count = detect_anima_block_count(keys) if isam else 0
    isam29 = bool(isam and am_block_count >= ANIMA29_BLOCK_COUNT)

    # -------------------------
    # Z-Image (ZI) detection (avoid x_embedder/t_embedder false positives)
    # -------------------------
    iszi = (not isk2) and (not isam) and (
        ("model.diffusion_model.cap_embedder.0.weight" in theta) or
        ("cap_embedder.0.weight" in theta) or
        any(k.startswith(("model.diffusion_model.layers.", "diffusion_model.layers.", "layers.")) for k in keys) or
        any("context_refiner" in k for k in keys) or
        any("noise_refiner" in k for k in keys)
    )

    isxl = ("conditioner.embedders.1.model.transformer.resblocks.9.mlp.c_proj.weight" in theta)

    # Flux detection (keep both keys for compatibility)
    isflux = (not isk2) and any(("double_blocks" in k) or ("double_block" in k) or ("single_blocks" in k) or ("single_block" in k) for k in keys)

    arch = {
        "XL":   bool(isxl),
        "FLUX": bool(isflux),
        "ZI":   bool(iszi),
        "AM":   bool(isam),
        "AM29": bool(isam29),
        "K2":   bool(isk2),
    }

    # -------------------------
    # normalize keys for ZI
    # -------------------------
    if iszi:
        def _zi_key(k: str) -> str:
            if k.startswith(("vae.", "text_encoders.", "model.diffusion_model.")):
                return k

            if k.startswith("diffusion_model."):
                return "model." + k

            if k.startswith(("layers.", "context_refiner.", "noise_refiner.", "final_layer.", "all_final_layer.", "cap_embedder.")):
                return "model.diffusion_model." + k

            return k

        theta = {_zi_key(k): v for k, v in theta.items()}

    # -------------------------
    # normalize keys for AM (format conversion)
    #   official:   net.* -> model.diffusion_model.*
    #   unofficial: blocks.* -> model.diffusion_model.blocks.*
    #   AIO text:   cond_stage_model.qwen3_06b.* -> text_encoders.qwen3_06b.*
    # -------------------------
    if isam:
        def _am_key(k: str) -> str:
            # VAE keep
            if k.startswith(("vae.", "first_stage_model.")):
                return k

            # AIO text encoder -> canonical text_encoders.*
            if k.startswith("text_encoders.qwen3_06b."):
                return "cond_stage_model.qwen3_06b." + k[len("text_encoders.qwen3_06b."):]

            # already canonical diffusion
            if k.startswith("model.diffusion_model."):
                return k

            # strip net. if present
            k2 = k[4:] if k.startswith("net.") else k

            # diffusion modules: map to model.diffusion_model.*
            if k2.startswith((
                "blocks.",
                "x_embedder.",
                "t_embedder.",
                "t_embedding_norm.",
                "pos_embedder.",
                "final_layer.",
                "llm_adapter.",
            )):
                return "model.diffusion_model." + k2

            # some packs may use diffusion_model.* without model.
            if k2.startswith("diffusion_model."):
                return "model." + k2

            # split-file style text encoders already ok
            if k2.startswith(("cond_stage_model.", "qwen3_")):
                return k2

            return k

        theta = {_am_key(k): v for k, v in theta.items()}

    return arch, theta


_blocker_cache = {}


def blocker(blocks: str, blockids: list[str]) -> str:
    ck = (id(blockids), blocks)
    hit = _blocker_cache.get(ck)
    if hit is not None:
        return hit

    out = []
    idx = {b:i for i,b in enumerate(blockids)}
    for w in blocks.split():
        if "-" in w:
            a, b = (t.strip() for t in w.split("-", 1))
            i, j = idx[a], idx[b]
            lo, hi = (i, j) if i <= j else (j, i)
            out.extend(blockids[lo:hi + 1])
        else:
            out.append(w)

    res = " ".join(out)
    _blocker_cache[ck] = res
    return res


def _parse_int_after(s: str, marker: str):
    i = s.find(marker)
    if i < 0:
        return None
    j = i + len(marker)
    k = j
    while k < len(s) and s[k].isdigit():
        k += 1
    if k == j:
        return None
    try:
        return int(s[j:k])
    except ValueError:
        return None


def _digits_concat(s: str) -> str:
    return "".join(ch for ch in s if ch.isdigit())


@lru_cache(maxsize=250_000)
def _blockfromkey_cached_flags(key: str, xl: bool, flux: bool, zi: bool, am: bool, am29: bool, k2: bool) -> Tuple[str, str]:
    arch = {"XL": bool(xl), "FLUX": bool(flux), "ZI": bool(zi), "AM": bool(am), "AM29": bool(am29), "K2": bool(k2)}

    # -------------------------
    # SD1.5 / SD2.x (non-XL/non-Flux/non-ZI/non-AM/non-K2)
    # -------------------------
    if not (arch["XL"] or arch["FLUX"] or arch["ZI"] or arch["AM"] or arch["K2"]):
        if "time_embed" in key:
            idx = -2
        elif ".out." in key:
            idx = NUM_TOTAL_BLOCKS - 1
        else:
            m = _re_inp.search(key)
            if m:
                idx = int(m.group(1))
            else:
                if _re_mid.search(key):
                    idx = NUM_INPUT_BLOCKS
                else:
                    m2 = _re_out.search(key)
                    if m2:
                        idx = NUM_INPUT_BLOCKS + NUM_MID_BLOCK + int(m2.group(1))
                    else:
                        return "Not Merge", "Not Merge"

        b = BLOCKID[idx + 1]
        return b, b

    # -------------------------
    # Flux
    # -------------------------
    if arch.get("FLUX", False):
        if "vae" in key:
            return "VAE", "Not Merge"
        if "t5xxl" in key:
            return "T5", "T5"
        if "text_encoders.clip" in key:
            return "CLIP", "CLIP"

        di = _parse_int_after(key, "double_blocks.")
        if di is None:
            di = _parse_int_after(key, "double_block.")
        if di is not None:
            tag = f"D{di:02d}"
            return tag, tag

        si = _parse_int_after(key, "single_blocks.")
        if si is None:
            si = _parse_int_after(key, "single_block.")
        if si is not None:
            tag = f"S{si:02d}"
            return tag, tag

        if "_in" in key:
            return "IN", "IN"
        if "final_layer" in key:
            return "OUT", "OUT"

        m = _re_flux_any_num.search(key)
        if m and "double_blocks" in key:
            tag = f"D{int(m.group(1)):02d}"
            return tag, tag
        if m and "single_blocks" in key:
            tag = f"S{int(m.group(1)):02d}"
            return tag, tag

        return "Not Merge", "Not Merge"

    # -------------------------
    # SDXL
    # -------------------------
    if arch.get("XL", False):
        if not ("weight" in key or "bias" in key):
            return "Not Merge", "Not Merge"
        if "label_emb" in key or "time_embed" in key:
            return "Not Merge", "Not Merge"
        if "conditioner.embedders" in key:
            return "BASE", "BASE"

        if "first_stage_model" in key:
            return "VAE", "BASE"

        if "model.diffusion_model.out." in key:
            return "OUT8", "OUT08"

        if "model.diffusion_model" in key:
            if ".input_blocks." in key:
                blk = "IN"
            elif ".middle_block." in key:
                blk = "MID"
            elif ".output_blocks." in key:
                blk = "OUT"
            else:
                return "Not Merge", "Not Merge"

            nums = _digits_concat(key)
            if not nums:
                return "Not Merge", "Not Merge"

            tag = (nums[:1] + "0") if blk == "MID" else nums[:2]

            add = ""
            mi = _parse_int_after(key, "transformer_blocks.")
            if mi is None:
                m = _re_xl_tf.search(key)
                if m:
                    mi = int(m.group(1))
            if mi is not None:
                add = str(mi)

            left = blk + tag + add
            right = ("M00" if blk == "MID" else f"{blk}0{tag[0]}")
            return left, right

        return "Not Merge", "Not Merge"

    # -------------------------
    # Krea 2 SingleStreamDiT
    # -------------------------
    if arch.get("K2", False):
        # Block-local weights dominate the model.  Wrapper prefixes are
        # intentionally ignored because _parse_int_after works anywhere.
        li = _parse_int_after(key, "blocks.")
        if li is not None and 0 <= li < 28:
            tag = f"L{li:02d}"
            return tag, tag

        kl = key.lower()
        # Input/output projections are coupled to the edge blocks.
        stripped = key
        for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
            if stripped.startswith(prefix):
                stripped = stripped[len(prefix):]
                break
        if stripped.startswith("first."):
            return "L00", "L00"
        if stripped.startswith("last."):
            return "L27", "L27"
        if stripped.startswith(("tmlp.", "tproj.", "txtmlp.", "txtfusion.")):
            return "BASE", "BASE"
        # Optional wrapper companions are not part of the official Krea2
        # transformer block layout and therefore stay outside block merge.
        if kl.startswith(("vae.", "first_stage_model.", "text_encoder.", "text_encoders.", "qwen3_vl.")):
            return "Not Merge", "Not Merge"
        return "Not Merge", "Not Merge"

    # -------------------------
    # Anima (AM)
    # -------------------------
    if arch.get("AM", False):
        if ("qwen3_06b" in key) or key.startswith("text_encoders.") or key.startswith("cond_stage_model.qwen3_06b."):
            return "BASE", "BASE"

        if "vae" in key or key.startswith("first_stage_model."):
            return "VAE", "VAE"

        block_count = ANIMA29_BLOCK_COUNT if arch.get("AM29", False) else ANIMA_BASE_BLOCK_COUNT

        # Conditioning-side modules must be classified before the generic
        # ``blocks.N`` parser: llm_adapter.blocks.0..5 are adapter blocks, not
        # the main Anima DiT L00..L05 layers.
        if any(s in key for s in ("t_embedder", "t_embedding_norm", "pos_embedder", "llm_adapter")):
            return "BASE", "BASE"

        li = _parse_int_after(key, "blocks.")
        if li is not None and 0 <= li < block_count:
            tag = f"L{li:02d}"
            return tag, tag

        if "x_embedder" in key:
            return "L00", "L00"
        if "final_layer" in key:
            tag = f"L{block_count - 1:02d}"
            return tag, tag

        return "Not Merge", "Not Merge"

    # -------------------------
    # Z-Image
    # -------------------------
    if arch.get("ZI", False):
        if ("qwen3_4b" in key) or ("cap_embedder" in key):
            return "BASE", "BASE"
        if not ("weight" in key or "bias" in key):
            return "Not Merge", "Not Merge"
        if "t_embedder" in key or "x_embedder" in key:
            return "Not Merge", "Not Merge"
        if "vae" in key:
            return "VAE", "VAE"
        if "norm_final" in key:
            return "L29", "L29"

        if "model.diffusion_model" in key:
            if ("model.diffusion_model.final_layer" in key or
                    "model.diffusion_model.all_final_layer" in key):
                return "L29", "L29"
            if "model.diffusion_model.context_refiner" in key:
                return "CONT", "CONT"
            if "model.diffusion_model.noise_refiner" in key:
                return "NOISE", "NOISE"

            li = _parse_int_after(key, "layers.")
            if li is not None:
                tag = f"L{li:02d}"
                return tag, tag

        return "Not Merge", "Not Merge"

    return "Not Merge", "Not Merge"


def blockfromkey(key: str, arch: dict) -> Tuple[str, str]:
    xl   = bool(arch.get("XL", False))
    flux = bool(arch.get("FLUX", False) or arch.get("Flux", False))
    zi   = bool(arch.get("ZI", False))
    am   = bool(arch.get("AM", False))
    am29 = bool(arch.get("AM29", False))
    k2   = bool(arch.get("K2", False) or arch.get("Krea2", False))
    return _blockfromkey_cached_flags(key, xl, flux, zi, am, am29, k2)


def extra_tag_for_key(key: str, *, arch: dict) -> str | None:
    kl = key.lower()

    # --- explicit pseudo blocks ---
    if "label_emb" in kl:
        return "LABEL"
    if "time_embed" in kl:
        return "TIME"
    if ".out." in kl or "final_layer" in kl:
        return "OUT"

    # --- CLIP grouping (for elementals targeting) ---
    if arch.get("XL", False):
        # SDXL: CLIP-L / CLIP-G
        if ("conditioner.embedders.0." in kl) or ("text_encoders.encoder_l." in kl) or ("clip_l." in kl):
            return "CLIP-L"
        if ("conditioner.embedders.1." in kl) or ("text_encoders.encoder_g." in kl) or ("clip_g." in kl):
            return "CLIP-G"
        if ("conditioner.embedders." in kl) or ("text_encoders." in kl) or ("clip_l." in kl) or ("clip_g." in kl):
            return "CLIP"

    elif arch.get("FLUX", False):
        # Flux: CLIP / T5
        if ("t5" in kl) or ("t5xxl" in kl) or ("text_encoders.t5" in kl):
            return "T5"
        if ("clip" in kl) or ("text_encoder" in kl) or ("conditioner.embedders" in kl):
            return "CLIP"

    elif arch.get("ZI", False):
        # ZI: Qwen + cap_embedder (treat as CLIP tag for elementals convenience)
        if ("qwen3_4b" in kl) or ("cap_embedder" in kl) or ("text_encoders.qwen3_4b" in kl):
            return "CLIP"
        
    elif arch.get("AM", False):
        if ("qwen3_06b" in kl) or ("text_encoders.qwen3_06b" in kl) or ("cond_stage_model.qwen3_06b" in kl) or ("llm_adapter" in kl):
            return "CLIP"

    else:
        # SD1.x/2.x: cond_stage_model / clip
        if kl.startswith("cond_stage_model.") or kl.startswith("clip."):
            return "CLIP"

    return None


def _extend_blockids_for_elementals(blockids: list[str]) -> list[str]:
    out = list(blockids)
    for t in EXTRA_ELEM_TAGS:
        if t not in out:
            out.append(t)
    return out
