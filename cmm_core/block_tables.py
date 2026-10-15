"""Block tables definitions."""
from __future__ import annotations

import re


NUM_INPUT_BLOCKS = 12


NUM_MID_BLOCK = 1


NUM_OUTPUT_BLOCKS = 12


NUM_TOTAL_BLOCKS = NUM_INPUT_BLOCKS + NUM_MID_BLOCK + NUM_OUTPUT_BLOCKS


BLOCKID = ["BASE"] + [f"IN{i:02}" for i in range(12)] + ["M00"] + [f"OUT{i:02}" for i in range(12)]


BLOCKIDXLL = ["BASE"] + [f"IN{i:02}" for i in range(9)] + ["M00"] + [f"OUT{i:02}" for i in range(9)] + ["VAE"]


BLOCKIDFLUX = ["CLIP", "T5", "IN"] + ["D{:002}".format(x) for x in range(19)] + ["S{:002}".format(x) for x in range(38)] + ["OUT"] # Len: 61


BLOCKIDZI = ["BASE","CONT","NOISE"] + [f"L{i:02}" for i in range(30)] + ["VAE"]


ANIMA_BASE_BLOCK_COUNT = 28


ANIMA29_BLOCK_COUNT = 40


ANIMA_KEY_PREFIXES = ("net.", "model.diffusion_model.")


ANIMA29_INSERTION_POSITIONS = (2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36)


ANIMA29_INSERTED_TO_SOURCE = {
    2: 1, 5: 3, 8: 5, 11: 7, 14: 9, 17: 11,
    21: 14, 24: 16, 27: 18, 30: 20, 33: 22, 36: 24,
}


ANIMA29_NATIVE_POSITIONS = tuple(i for i in range(ANIMA29_BLOCK_COUNT) if i not in ANIMA29_INSERTION_POSITIONS)


ANIMA28_TO_40 = {old: new for old, new in enumerate(ANIMA29_NATIVE_POSITIONS)}


ANIMA40_TO_28 = {new: old for old, new in ANIMA28_TO_40.items()}


BLOCKIDAM28 = ["BASE"] + [f"L{i:02}" for i in range(ANIMA_BASE_BLOCK_COUNT)] + ["VAE"]


BLOCKIDAM29 = ["BASE"] + [f"L{i:02}" for i in range(ANIMA29_BLOCK_COUNT)] + ["VAE"]


BLOCKIDAM = BLOCKIDAM29  # canonical Planner-facing Anima block set


MODEL_DETECTION_KEYS = {
    "Anima": (
        "llm_adapter.blocks.0.cross_attn.q_proj.weight",
        "x_embedder.proj.1.weight",
    ),
    "Anima-2.9B": (
        "llm_adapter.blocks.0.cross_attn.q_proj.weight",
        "blocks.39.self_attn.q_proj.weight",
    ),
    "Krea2": ("txtfusion.projector.weight", "first.weight"),
    "Flux": ("double_blocks.0.img_attn.norm.key_norm.weight", "img_in.weight"),
    "ZImage": ("cap_embedder.1.weight", "noise_refiner.0.attention.k_norm.weight"),
    "SD1.5": ("input_blocks.0.0.weight", "out.2.weight"),
    "SDXL": ("input_blocks.0.0.weight", "conditioner.embedders.1.model.transformer.resblocks.9.mlp.c_proj.weight"),
}


BLOCKIDK2 = ["BASE"] + [f"L{i:02}" for i in range(28)]


_re_inp = re.compile(r'\.input_blocks\.(\d+)\.')


_re_mid = re.compile(r'\.middle_block\.(\d+)\.')


_re_out = re.compile(r'\.output_blocks\.(\d+)\.')


_re_flux_any_num = re.compile(r'\.(\d+)\.')


_re_xl_tf = re.compile(r'transformer_blocks\.(\d+)\.')


COLS = [[-1, 1/3, 2/3], [1, 1, 0], [0, -1, -1], [1, 0, 1]]


COLSXL = [[0, 0, 1], [1, 0, 0], [-1, -1, 0], [-1, 1, 0]]


BNB = ".quant_state.bitsandbytes__"


QTYPES = ["fp4", "nf4"]


FINETUNES = [
    "model.diffusion_model.input_blocks.0.0.weight",
    "model.diffusion_model.input_blocks.0.0.bias",
    "model.diffusion_model.out.0.weight",
    "model.diffusion_model.out.0.bias",
    "model.diffusion_model.out.2.weight",
    "model.diffusion_model.out.2.bias",
]


def make_lblocks_sdxl():
    """
    Order aligns with BLOCKIDXLL:
      BASE, IN00..IN08, M00, OUT00..OUT08, VAE
    """
    lblocks = []

    # BASE (text/conditioner)
    lblocks.append([
        "conditioner.embedders.",     # SDXL conditioner
        "text_encoders.",             # diffusers packs
        "clip_l.", "clip_g.",         # alt roots
        "0_transformer_text_model_",  # your convert() output for te1
        "1_model_transformer_resblocks_",  # your convert() output for te2
    ])

    # IN00..IN08
    for i in range(9):
        lblocks.append([
            f"diffusion_model_input_blocks_{i}_",          # your convert() output
            f"model.diffusion_model.input_blocks.{i}.",    # raw checkpoint
        ])

    # M00
    lblocks.append([
        "diffusion_model_middle_block_",
        "model.diffusion_model.middle_block.",
    ])

    # OUT00..OUT08
    for i in range(9):
        lblocks.append([
            f"diffusion_model_output_blocks_{i}_",
            f"model.diffusion_model.output_blocks.{i}.",
        ])

    # SDXL has extra ".out." heads; fold them into OUT08 bucket
    lblocks[-1].extend([
        "diffusion_model_out_",
        "model.diffusion_model.out.",
    ])

    # VAE
    lblocks.append([
        "first_stage_model.",
        "vae.",
    ])

    return lblocks


def make_lblocks_flux():
    """
    Order aligns with BLOCKIDFLUX:
      CLIP, T5, IN, D00..D18, S00..S37, OUT
    """
    lblocks = []

    # CLIP
    lblocks.append([
        "text_encoders.clip", "clip.", "clip_l.", "clip_g.",
        "text_encoder.", "conditioner.embedders.",
    ])

    # T5
    lblocks.append([
        "t5xxl", "t5.", "text_encoders.t5", "text_encoder_2.",
    ])

    # IN (input projections / embeddings)
    lblocks.append([
        "img_in", "txt_in", "time_in", "vector_in",
        "x_embedder", "t_embedder",
    ])

    # D00..D18 (double blocks)
    for i in range(19):
        lblocks.append([f"double_blocks.{i}.", f"double_block.{i}."])

    # S00..S37 (single blocks)
    for i in range(38):
        lblocks.append([f"single_blocks.{i}.", f"single_block.{i}."])

    # OUT (final layer / heads)
    lblocks.append([
        "final_layer", "out.", "vector_out",
    ])

    return lblocks


def make_lblocks_zi():
    """
    Order aligns with BLOCKIDZI:
      BASE, CONT, NOISE, L00..L29, VAE
    """
    lblocks = []

    # BASE (text enc / caption embedder)
    lblocks.append([
        "text_encoders.qwen3_4b.", "qwen3_4b.",
        "model.diffusion_model.cap_embedder.", "cap_embedder.",
    ])

    # CONT / NOISE
    lblocks.append(["context_refiner", "diffusion_model.context_refiner"])
    lblocks.append(["noise_refiner",   "diffusion_model.noise_refiner"])

    # L00..L29
    for i in range(30):
        lblocks.append([
            f"diffusion_model.layers.{i}.",         # LoRA example (no 'model.' prefix)
            f"model.diffusion_model.layers.{i}.",   # model keys
            f"diffusion_model_layers_{i}_",         # if you ever convert to underscore form
        ])
        if i == 29:
            lblocks[-1].extend([
                "all_final_layer.", "diffusion_model.all_final_layer.",
                "model.diffusion_model.all_final_layer.",
                "final_layer.", "diffusion_model.final_layer.",
                "model.diffusion_model.final_layer.",
            ])

    # VAE
    lblocks.append([
        "vae.",
        "first_stage_model.",
    ])

    return lblocks


def make_lblocks_am(block_count: int = ANIMA29_BLOCK_COUNT):
    """
    Order aligns with canonical BLOCKIDAM:
      BASE, L00..L39, VAE

    L00..L27 cover Anima-base; L28..L39 are additionally available for
    Anima-2.9B.  Normal Anima/2.9B cross-merges are remapped to the output
    topology before block weighting, so the same family remains compatible.

    Supports checkpoint keys:
      - official:   net.* (then normalized)
      - unofficial: no net.
      - AIO:        cond_stage_model.qwen3_06b.* + model.diffusion_model.* + first_stage_model.*

    Supports LoRA keys (kohya-style):
      - TE:   lora_te_layers_{n}_...
      - UNet: lora_unet_blocks_{n}_...
      - VAE:  lora_vae_* or lora_first_stage_model_*
    """
    lblocks = []

    # -------------------------
    # BASE (text + adapters/embeds)
    # -------------------------
    lblocks.append([
        # ---- AIO text encoder (checkpoint) ----
        "cond_stage_model.qwen3_06b.",

        # ---- canonicalized text encoder (if you normalize AIO -> text_encoders.*) ----
        "text_encoders.qwen3_06b.", "text_encoders.qwen3_06b_base.",
        "qwen3_06b.", "qwen3_06b_base.",

        # ---- diffusion-side adapters / time/pos ----
        "model.diffusion_model.llm_adapter.", "diffusion_model.llm_adapter.", "llm_adapter.",
        "model_diffusion_model_llm_adapter_", "diffusion_model_llm_adapter_", "net_llm_adapter_",
        "model.diffusion_model.t_embedder.", "diffusion_model.t_embedder.", "t_embedder.",
        "model_diffusion_model_t_embedder_", "diffusion_model_t_embedder_", "net_t_embedder_",
        "model.diffusion_model.t_embedding_norm.", "diffusion_model.t_embedding_norm.", "t_embedding_norm.",
        "model.diffusion_model.pos_embedder.", "diffusion_model.pos_embedder.", "pos_embedder.",

        # ---- official may come as net.* ----
        "net.llm_adapter.", "net.t_embedder.", "net.t_embedding_norm.", "net.pos_embedder.",

        # ---- LoRA: TE side (all goes to BASE, like ZI) ----
        "lora_te_",                 # generic
        "lora_te_layers_",          # matches: lora_te_layers_7_...
        "lora_text_encoder_",       # some trainers use this

        # ---- LoRA: sometimes text is named as cond_stage_model in lora packs ----
        "lora_cond_stage_model_",   # just in case
    ])

    # -------------------------
    # L00..L39 (diffusion blocks; L28..L39 are Anima-2.9B-only natively)
    # -------------------------
    block_count = int(block_count)
    for i in range(block_count):
        lblocks.append([
            # checkpoint keys
            f"model.diffusion_model.blocks.{i}.",
            f"blocks.{i}.",
            f"net.blocks.{i}.",

            # LoRA keys (kohya-style + direct module-path style)
            f"lora_unet_blocks_{i}_",     # matches: lora_unet_blocks_0_self_attn_q_proj...
            f"lora_unet_blocks.{i}.",     # safety (rare)
            f"diffusion_model.blocks.{i}.",
            f"model.diffusion_model.blocks.{i}.",
            f"net.blocks.{i}.",
            f"diffusion_model_blocks_{i}_",       # convert_diffusers_name_to_compvis() direct-key form
            f"model_diffusion_model_blocks_{i}_",
            f"net_blocks_{i}_",
        ])

    # Add x_embedder into L00 bucket (input-like)
    lblocks[1].extend([
        "model.diffusion_model.x_embedder.", "diffusion_model.x_embedder.", "x_embedder.",
        "net.x_embedder.",
        "model_diffusion_model_x_embedder_", "diffusion_model_x_embedder_", "net_x_embedder_",
        "lora_unet_x_embedder", "lora_unet_x_embedder_",  # just in case
    ])

    # Add final_layer into L39 bucket (output-like canonical topology).
    # merge.py uses L27 instead when the output/base model is 28-block Anima.
    lblocks[block_count].extend([
        "model.diffusion_model.final_layer.", "diffusion_model.final_layer.", "final_layer.",
        "net.final_layer.",
        "model_diffusion_model_final_layer_", "diffusion_model_final_layer_", "net_final_layer_",
        "lora_unet_final_layer", "lora_unet_final_layer_",  # just in case
        "lora_unet_out", "lora_unet_out_",                  # some packs use out naming
    ])

    # -------------------------
    # VAE
    # -------------------------
    lblocks.append([
        "vae.",
        "first_stage_model.",

        # LoRA (if present)
        "lora_vae_", "lora_first_stage_model_", "lora_fs_", "lora_vae",
    ])

    return lblocks


def make_lblocks_k2():
    """Order aligns with BLOCKIDK2: BASE, L00..L27."""
    lblocks = [[
        "tmlp.", "tproj.", "txtmlp.", "txtfusion.",
        "model.diffusion_model.tmlp.", "model.diffusion_model.tproj.",
        "model.diffusion_model.txtmlp.", "model.diffusion_model.txtfusion.",
        "lora_transformer_tmlp_", "lora_transformer_tproj_",
        "lora_transformer_txtmlp_", "lora_transformer_txtfusion_",
    ]]
    for i in range(28):
        lblocks.append([
            f"blocks.{i}.", f"model.diffusion_model.blocks.{i}.",
            f"diffusion_model.blocks.{i}.", f"transformer.blocks.{i}.",
            f"lora_transformer_blocks_{i}_", f"lora_unet_blocks_{i}_",
            f"blocks_{i}_",
        ])
    lblocks[1].extend(["first.", "model.diffusion_model.first.", "diffusion_model.first.", "transformer.first.", "lora_transformer_first_"])
    lblocks[28].extend(["last.", "model.diffusion_model.last.", "diffusion_model.last.", "transformer.last.", "lora_transformer_last_"])
    return lblocks


LBLOCKS_SDXL = make_lblocks_sdxl()


LBLOCKS_FLUX = make_lblocks_flux()


LBLOCKS_ZI   = make_lblocks_zi()


LBLOCKS_AM28 = make_lblocks_am(ANIMA_BASE_BLOCK_COUNT)


LBLOCKS_AM29 = make_lblocks_am(ANIMA29_BLOCK_COUNT)


LBLOCKS_AM = LBLOCKS_AM29


LBLOCKS_K2 = make_lblocks_k2()


LBLOCKS26 = [
    "encoder",
    "diffusion_model_input_blocks_0_","diffusion_model_input_blocks_1_","diffusion_model_input_blocks_2_",
    "diffusion_model_input_blocks_3_","diffusion_model_input_blocks_4_","diffusion_model_input_blocks_5_",
    "diffusion_model_input_blocks_6_","diffusion_model_input_blocks_7_","diffusion_model_input_blocks_8_",
    "diffusion_model_input_blocks_9_","diffusion_model_input_blocks_10_","diffusion_model_input_blocks_11_",
    "diffusion_model_middle_block_",
    "diffusion_model_output_blocks_0_","diffusion_model_output_blocks_1_","diffusion_model_output_blocks_2_",
    "diffusion_model_output_blocks_3_","diffusion_model_output_blocks_4_","diffusion_model_output_blocks_5_",
    "diffusion_model_output_blocks_6_","diffusion_model_output_blocks_7_","diffusion_model_output_blocks_8_",
    "diffusion_model_output_blocks_9_","diffusion_model_output_blocks_10_","diffusion_model_output_blocks_11_",
    "embedders",
]


checkpoint_dict_replacements = {
    'cond_stage_model.transformer.embeddings.': 'cond_stage_model.transformer.text_model.embeddings.',
    'cond_stage_model.transformer.encoder.': 'cond_stage_model.transformer.text_model.encoder.',
    'cond_stage_model.transformer.final_layer_norm.': 'cond_stage_model.transformer.text_model.final_layer_norm.',
}


checkpoint_dict_skip_on_merge = set(["cond_stage_model.transformer.text_model.embeddings.position_ids"])


EXTRA_ELEM_TAGS = ("LABEL", "TIME", "OUT", "CLIP", "CLIP-L", "CLIP-G", "T5")
