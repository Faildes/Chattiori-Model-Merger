"""Lora sd services."""
from __future__ import annotations

import re


_re_digits = re.compile(r"\d+")


_re_cache  = {}


_suffix_map = {
    "attentions": {},
    "resnets": {
        "conv1": "in_layers_2", "conv2": "out_layers_3",
        "norm1": "in_layers_0", "norm2": "out_layers_0",
        "time_emb_proj": "emb_layers_1", "conv_shortcut": "skip_connection",
    },
}


def _m(rx, key, buf):
    rg = _re_cache.get(rx) or re.compile(rx)
    _re_cache.setdefault(rx, rg)
    s = rg.match(key)
    if not s:
        return False
    buf[:] = [int(x) if _re_digits.fullmatch((x or "")) else x for x in s.groups()]
    return True


_TE2_QKV_DOWN_RE = re.compile(
    r"^lora_te2_text_model_encoder_layers_(\d+)_self_attn_([qkv])_proj\.lora_(?:A|down)\.weight$"
)


_TE2_OUT_DOWN_RE = re.compile(
    r"^lora_te2_text_model_encoder_layers_(\d+)_self_attn_out_proj\.lora_(?:A|down)\.weight$"
)


def resolve_sdxl_te2_target_any(down_k: str, keymap: dict):
    m = _TE2_QKV_DOWN_RE.match(down_k)
    if m:
        li = int(m.group(1))
        part = m.group(2)
        tgt = keymap.get(f"1_model_transformer_resblocks_{li}_attn_in_proj")
        if tgt is not None:
            return tgt, part
        return None, None

    m = _TE2_OUT_DOWN_RE.match(down_k)
    if m:
        li = int(m.group(1))
        tgt = keymap.get(f"1_model_transformer_resblocks_{li}_attn_out_proj")
        if tgt is not None:
            return tgt, None
        return None, None

    return None, None


_DIRECT_LORA_DOWN_SUFFIXES = (
    ".lora_down.weight",
    ".lora_A.weight",
)


def _strip_direct_lora_down_suffix(key: str) -> str | None:
    for suf in _DIRECT_LORA_DOWN_SUFFIXES:
        if key.endswith(suf):
            return key[:-len(suf)]
    return None


def _strip_lora_runtime_suffix(key: str) -> str:
    for suf in (
        ".lora_down.weight",
        ".lora_up.weight",
        ".lora_A.weight",
        ".lora_B.weight",
        ".alpha",
    ):
        if key.endswith(suf):
            return key[:-len(suf)]
    return key


def _normalize_direct_lora_base_for_keymap(base: str) -> str:
    sk = base.replace(".", "_")

    if "conditioner_embedders_" in sk:
        return sk.split("conditioner_embedders_", 1)[1]

    if "text_encoders_" in sk:
        return sk.split("text_encoders_", 1)[1]

    if "wrapped_" in sk:
        return sk.split("wrapped_", 1)[1]

    if sk.startswith("model_"):
        return sk.split("model_", 1)[1]

    return sk


def convert_diffusers_name_to_compvis(key: str, is_sd2: bool) -> str:
    g: list = []
    direct_base = _strip_direct_lora_down_suffix(key)
    if direct_base is not None and not direct_base.startswith((
        "lora_unet_",
        "lora_te_",
        "lora_te1_",
        "lora_te2_",
        "lora_diffusion_model_",
    )):
        return _normalize_direct_lora_base_for_keymap(direct_base)
    
    key = _strip_lora_runtime_suffix(key)
    
    if _m(r"lora_unet_input_blocks_(\d+)_(\d+)_(.+)", key, g):
        return f"diffusion_model_input_blocks_{g[0]}_{g[1]}_{g[2]}"
    if _m(r"lora_unet_middle_block_(\d+)_(.+)", key, g):
        return f"diffusion_model_middle_block_{g[0]}_{g[1]}"
    if _m(r"lora_unet_output_blocks_(\d+)_(\d+)_(.+)", key, g):
        return f"diffusion_model_output_blocks_{g[0]}_{g[1]}_{g[2]}"
    if _m(r"lora_unet_out_(\d+)_(.+)", key, g):
        return f"diffusion_model_out_{g[0]}_{g[1]}"
    if _m(r"lora_unet_conv_in(.*)", key, g):
        return f"diffusion_model_input_blocks_0_0{g[0]}"
    if _m(r"lora_unet_conv_out(.*)", key, g):
        return f"diffusion_model_out_2{g[0]}"
    if _m(r"lora_unet_time_embedding_linear_(\d+)(.*)", key, g):
        return f"diffusion_model_time_embed_{g[0]*2-2}{g[1]}"
    if _m(r"lora_unet_down_blocks_(\d+)_(attentions|resnets)_(\d+)_(.+)", key, g):
        sfx = _suffix_map.get(g[1], {}).get(g[3], g[3])
        return f"diffusion_model_input_blocks_{1 + g[0]*3 + g[2]}_{1 if g[1]=='attentions' else 0}_{sfx}"
    if _m(r"lora_unet_mid_block_(attentions|resnets)_(\d+)_(.+)", key, g):
        sfx = _suffix_map.get(g[0], {}).get(g[2], g[2])
        return f"diffusion_model_middle_block_{1 if g[0]=='attentions' else g[1]*2}_{sfx}"
    if _m(r"lora_unet_up_blocks_(\d+)_(attentions|resnets)_(\d+)_(.+)", key, g):
        sfx = _suffix_map.get(g[1], {}).get(g[3], g[3])
        return f"diffusion_model_output_blocks_{g[0]*3 + g[2]}_{1 if g[1]=='attentions' else 0}_{sfx}"
    if _m(r"lora_unet_down_blocks_(\d+)_downsamplers_0_conv", key, g):
        return f"diffusion_model_input_blocks_{3 + g[0]*3}_0_op"
    if _m(r"lora_unet_up_blocks_(\d+)_upsamplers_0_conv", key, g):
        return f"diffusion_model_output_blocks_{2 + g[0]*3}_{2 if g[0]>0 else 1}_conv"
    if _m(r"lora_unet_layers_(\d+)_(.+)", key, g):
        return f"diffusion_model_layers_{g[0]}_{g[1]}"
    if _m(r"lora_diffusion_model_layers_(\d+)_(.+)", key, g):
        return f"diffusion_model_layers_{g[0]}_{g[1]}"
    if _m(r"diffusion_model_layers_(\d+)_(.+)", key, g):
        return f"diffusion_model_layers_{g[0]}_{g[1]}"
    if _m(r"lora_unet_context_refiner_layers_(\d+)_(.+)", key, g):
        return f"diffusion_model_context_refiner_layers_{g[0]}_{g[1]}"
    if _m(r"lora_unet_noise_refiner_layers_(\d+)_(.+)", key, g):
        return f"diffusion_model_noise_refiner_layers_{g[0]}_{g[1]}"
    if _m(r"lora_te_text_model_encoder_layers_(\d+)_(.+)", key, g):
        if is_sd2:
            r = g[1].replace("mlp_fc1","mlp_c_fc").replace("mlp_fc2","mlp_c_proj").replace("self_attn","attn")
            return f"model_transformer_resblocks_{g[0]}_{r}"
        return f"transformer_text_model_encoder_layers_{g[0]}_{g[1]}"
    if _m(r"lora_te2_text_model_encoder_layers_(\d+)_(.+)", key, g):
        r = g[1].replace("mlp_fc1","mlp_c_fc").replace("mlp_fc2","mlp_c_proj").replace("self_attn","attn")
        return f"1_model_transformer_resblocks_{g[0]}_{r}"
    return key


_SDXL_TEXTENC_DIRECT_QKV_RE = re.compile(
    r"^text_encoders\.(clip_l|clip_g)\.transformer\.text_model\.encoder\.layers\.(\d+)\.self_attn\.([qkv])_proj\.lora_(?:A|down)\.weight$"
)


_SDXL_TEXTENC_DIRECT_OUT_RE = re.compile(
    r"^text_encoders\.(clip_l|clip_g)\.transformer\.text_model\.encoder\.layers\.(\d+)\.self_attn\.out_proj\.lora_(?:A|down)\.weight$"
)


_SDXL_TEXTENC_DIRECT_MLP_RE = re.compile(
    r"^text_encoders\.(clip_l|clip_g)\.transformer\.text_model\.encoder\.layers\.(\d+)\.mlp\.fc([12])\.lora_(?:A|down)\.weight$"
)


_SDXL_TEXTENC_DIRECT_LN_RE = re.compile(
    r"^text_encoders\.(clip_l|clip_g)\.transformer\.text_model\.encoder\.layers\.(\d+)\.layer_norm([12])\.lora_(?:A|down)\.weight$"
)


_SDXL_TEXTENC_DIRECT_POS_RE = re.compile(
    r"^text_encoders\.(clip_l|clip_g)\.transformer\.text_model\.embeddings\.position_embedding\.lora_(?:A|down)\.weight$"
)


_SDXL_TEXTENC_DIRECT_TOKEN_RE = re.compile(
    r"^text_encoders\.(clip_l|clip_g)\.transformer\.text_model\.embeddings\.token_embedding\.lora_(?:A|down)\.weight$"
)


_SDXL_TEXTENC_DIRECT_FINAL_RE = re.compile(
    r"^text_encoders\.(clip_l|clip_g)\.transformer\.text_model\.final_layer_norm\.lora_(?:A|down)\.weight$"
)


_SDXL_TEXTENC_DIRECT_TPROJ_RE = re.compile(
    r"^text_encoders\.(clip_l|clip_g)\.text_projection\.lora_(?:A|down)\.weight$"
)


_SDXL_ADD_EMB_RE = re.compile(r"^lora_unet_add_embedding_linear_(\d+)\.lora_(?:A|down)\.weight$")


_SDXL_UPSAMPLE_RE = re.compile(r"^lora_unet_up_blocks_(\d+)_upsamplers_0_conv\.lora_(?:A|down)\.weight$")


def _first_keymap_hit(keymap: dict, *cands: str):
    for c in cands:
        tgt = keymap.get(c)
        if tgt is not None:
            return tgt
    return None


def resolve_sdxl_special_unet_target_any(down_k: str, keymap: dict):
    """
    returns (target_key, part)
    part is always None here
    """
    m = _SDXL_ADD_EMB_RE.match(down_k)
    if m:
        idx = int(m.group(1))
        if idx == 1:
            # checkpoints differ here, so try multiple canonical candidates
            tgt = _first_keymap_hit(keymap,
                "diffusion_model_label_emb_0_0",
                "diffusion_model_label_emb_0",
                "diffusion_model_add_embedding_linear_1",
            )
            return tgt, None
        if idx == 2:
            tgt = _first_keymap_hit(keymap, 
                "diffusion_model_label_emb_0_2",
                "diffusion_model_label_emb_2",
                "diffusion_model_add_embedding_linear_2",
            )
            return tgt, None

    m = _SDXL_UPSAMPLE_RE.match(down_k)
    if m:
        bi = int(m.group(1))
        # SDXL / checkpoint variants differ in this sub-index, so try both
        tgt = _first_keymap_hit(keymap, 
            f"diffusion_model_output_blocks_{2 + bi*3}_2_conv",
            f"diffusion_model_output_blocks_{2 + bi*3}_1_conv",
            f"diffusion_model_output_blocks_{2 + bi*3}_conv",
        )
        return tgt, None

    return None, None


def resolve_sdxl_textenc_direct_target_any(down_k: str, keymap: dict):
    """
    Support direct diffusers-style SDXL text encoder LoRA keys:
      text_encoders.clip_l.transformer.text_model...
      text_encoders.clip_g.transformer.text_model...
    Returns (target_key, part) where part in {None,'q','k','v'}
    """

    m = _SDXL_TEXTENC_DIRECT_QKV_RE.match(down_k)
    if m:
        enc = m.group(1)
        li = int(m.group(2))
        part = m.group(3)

        if enc == "clip_l":
            tgt = _first_keymap_hit(
                keymap,
                f"clip_l_transformer_text_model_encoder_layers_{li}_self_attn_{part}_proj",
                f"0_transformer_text_model_encoder_layers_{li}_self_attn_{part}_proj",
            )
            return (tgt, None) if tgt is not None else (None, None)

        # clip_g
        tgt = _first_keymap_hit(
            keymap,
            f"clip_g_transformer_text_model_encoder_layers_{li}_self_attn_{part}_proj",
            f"1_model_text_model_encoder_layers_{li}_self_attn_{part}_proj",
        )
        if tgt is not None:
            return tgt, None

        tgt = _first_keymap_hit(
            keymap,
            f"1_model_transformer_resblocks_{li}_attn_in_proj",
        )
        if tgt is not None:
            return tgt, part

        return None, None

    m = _SDXL_TEXTENC_DIRECT_OUT_RE.match(down_k)
    if m:
        enc = m.group(1)
        li = int(m.group(2))

        if enc == "clip_l":
            tgt = _first_keymap_hit(
                keymap,
                f"clip_l_transformer_text_model_encoder_layers_{li}_self_attn_out_proj",
                f"0_transformer_text_model_encoder_layers_{li}_self_attn_out_proj",
            )
            return (tgt, None) if tgt is not None else (None, None)

        tgt = _first_keymap_hit(
            keymap,
            f"clip_g_transformer_text_model_encoder_layers_{li}_self_attn_out_proj",
            f"1_model_text_model_encoder_layers_{li}_self_attn_out_proj",
            f"1_model_transformer_resblocks_{li}_attn_out_proj",
        )
        return (tgt, None) if tgt is not None else (None, None)

    m = _SDXL_TEXTENC_DIRECT_MLP_RE.match(down_k)
    if m:
        enc = m.group(1)
        li = int(m.group(2))
        which = m.group(3)

        if enc == "clip_l":
            tgt = _first_keymap_hit(
                keymap,
                f"clip_l_transformer_text_model_encoder_layers_{li}_mlp_fc{which}",
                f"0_transformer_text_model_encoder_layers_{li}_mlp_fc{which}",
            )
            return (tgt, None) if tgt is not None else (None, None)

        # clip_g
        if which == "1":
            tgt = _first_keymap_hit(
                keymap,
                f"clip_g_transformer_text_model_encoder_layers_{li}_mlp_fc1",
                f"1_model_text_model_encoder_layers_{li}_mlp_fc1",
                f"1_model_transformer_resblocks_{li}_mlp_c_fc",
            )
        else:
            tgt = _first_keymap_hit(
                keymap,
                f"clip_g_transformer_text_model_encoder_layers_{li}_mlp_fc2",
                f"1_model_text_model_encoder_layers_{li}_mlp_fc2",
                f"1_model_transformer_resblocks_{li}_mlp_c_proj",
            )
        return (tgt, None) if tgt is not None else (None, None)

    m = _SDXL_TEXTENC_DIRECT_LN_RE.match(down_k)
    if m:
        enc = m.group(1)
        li = int(m.group(2))
        which = m.group(3)

        if enc == "clip_l":
            tgt = _first_keymap_hit(
                keymap,
                f"clip_l_transformer_text_model_encoder_layers_{li}_layer_norm{which}",
                f"0_transformer_text_model_encoder_layers_{li}_layer_norm{which}",
            )
            return (tgt, None) if tgt is not None else (None, None)

        tgt = _first_keymap_hit(
            keymap,
            f"clip_g_transformer_text_model_encoder_layers_{li}_layer_norm{which}",
            f"1_model_text_model_encoder_layers_{li}_layer_norm{which}",
            f"1_model_transformer_resblocks_{li}_ln_{which}",
        )
        return (tgt, None) if tgt is not None else (None, None)

    m = _SDXL_TEXTENC_DIRECT_POS_RE.match(down_k)
    if m:
        enc = m.group(1)
        if enc == "clip_l":
            tgt = _first_keymap_hit(
                keymap,
                "clip_l_transformer_text_model_embeddings_position_embedding",
                "0_transformer_text_model_embeddings_position_embedding",
            )
            return (tgt, None) if tgt is not None else (None, None)

        tgt = _first_keymap_hit(
            keymap,
            "clip_g_transformer_text_model_embeddings_position_embedding",
            "1_model_text_model_embeddings_position_embedding",
            "1_model_positional_embedding",
        )
        return (tgt, None) if tgt is not None else (None, None)

    m = _SDXL_TEXTENC_DIRECT_TOKEN_RE.match(down_k)
    if m:
        enc = m.group(1)
        if enc == "clip_l":
            tgt = _first_keymap_hit(
                keymap,
                "clip_l_transformer_text_model_embeddings_token_embedding",
                "0_transformer_text_model_embeddings_token_embedding",
            )
            return (tgt, None) if tgt is not None else (None, None)

        tgt = _first_keymap_hit(
            keymap,
            "clip_g_transformer_text_model_embeddings_token_embedding",
            "1_model_text_model_embeddings_token_embedding",
            "1_model_token_embedding",
        )
        return (tgt, None) if tgt is not None else (None, None)

    m = _SDXL_TEXTENC_DIRECT_FINAL_RE.match(down_k)
    if m:
        enc = m.group(1)
        if enc == "clip_l":
            tgt = _first_keymap_hit(
                keymap,
                "clip_l_transformer_text_model_final_layer_norm",
                "0_transformer_text_model_final_layer_norm",
            )
            return (tgt, None) if tgt is not None else (None, None)

        tgt = _first_keymap_hit(
            keymap,
            "clip_g_transformer_text_model_final_layer_norm",
            "1_model_text_model_final_layer_norm",
            "1_model_ln_final",
        )
        return (tgt, None) if tgt is not None else (None, None)

    m = _SDXL_TEXTENC_DIRECT_TPROJ_RE.match(down_k)
    if m:
        enc = m.group(1)
        if enc == "clip_l":
            tgt = _first_keymap_hit(
                keymap,
                "clip_l_text_projection",
                "0_text_projection",
            )
            return (tgt, None) if tgt is not None else (None, None)

        tgt = _first_keymap_hit(
            keymap,
            "clip_g_text_projection",
            "1_model_text_projection",
        )
        return (tgt, None) if tgt is not None else (None, None)

    return None, None
