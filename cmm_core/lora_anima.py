"""Lora anima services."""
from __future__ import annotations

from .block_tables import ANIMA28_TO_40
from .block_tables import ANIMA29_BLOCK_COUNT
from .block_tables import ANIMA29_INSERTED_TO_SOURCE
from .block_tables import ANIMA40_TO_28
from .block_tables import ANIMA_BASE_BLOCK_COUNT
from .anima_topology import detect_anima_block_count
import math
import re
import torch


_AM_UNET_BASE_RE = re.compile(r"^lora_unet_blocks_(\d+)_(.+)$")


_AM_UNET_DOT_BASE_RE = re.compile(
    r"^(?:(?:model\.)?diffusion_model\.|net\.)?blocks\.(\d+)\.(.+)$"
)


_AM_FINAL_LAYER_DOT_BASE_RE = re.compile(
    r"^(?:(?:model\.)?diffusion_model\.|net\.)?final_layer\.(.+)$"
)


_AM_LLM_ADAPTER_DOT_BASE_RE = re.compile(
    r"^(?:(?:model\.)?diffusion_model\.|net\.)?llm_adapter\.blocks\.(\d+)\.(.+)$"
)


_AM_LLM_ADAPTER_ROOT_DOT_BASE_RE = re.compile(
    r"^(?:(?:model\.)?diffusion_model\.|net\.)?llm_adapter\.(?!blocks\.)(.+)$"
)


_AM_T_EMBEDDER_DOT_BASE_RE = re.compile(
    r"^(?:(?:model\.)?diffusion_model\.|net\.)?t_embedder\.(.+)$"
)


_AM_X_EMBEDDER_DOT_BASE_RE = re.compile(
    r"^(?:(?:model\.)?diffusion_model\.|net\.)?x_embedder\.(.+)$"
)


_AM_DIFFUSERS_BLOCK_BASE_RE = re.compile(
    r"^(?:(?:base_model\.model\.)?)(?:(?:transformer\.)?core\.|transformer\.)?"
    r"transformer_blocks\.(\d+)\.(.+)$"
)


_AM_DIFFUSERS_ROOT_BASE_RE = re.compile(
    r"^(?:(?:base_model\.model\.)?)(?:(?:transformer\.)?core\.|transformer\.)?(.+)$"
)


_AM_DIFFUSERS_BLOCK_TO_NATIVE = {
    "attn1.to_q": "self_attn.q_proj",
    "attn1.to_k": "self_attn.k_proj",
    "attn1.to_v": "self_attn.v_proj",
    "attn1.to_out.0": "self_attn.output_proj",
    "attn1.norm_q": "self_attn.q_norm",
    "attn1.norm_k": "self_attn.k_norm",
    "attn2.to_q": "cross_attn.q_proj",
    "attn2.to_k": "cross_attn.k_proj",
    "attn2.to_v": "cross_attn.v_proj",
    "attn2.to_out.0": "cross_attn.output_proj",
    "attn2.norm_q": "cross_attn.q_norm",
    "attn2.norm_k": "cross_attn.k_norm",
    "ff.net.0.proj": "mlp.layer1",
    "ff.net.2": "mlp.layer2",
    "norm1.linear_1": "adaln_modulation_self_attn.1",
    "norm1.linear_2": "adaln_modulation_self_attn.2",
    "norm2.linear_1": "adaln_modulation_cross_attn.1",
    "norm2.linear_2": "adaln_modulation_cross_attn.2",
    "norm3.linear_1": "adaln_modulation_mlp.1",
    "norm3.linear_2": "adaln_modulation_mlp.2",
}


_AM_DIFFUSERS_ROOT_TO_NATIVE = {
    "patch_embed.proj": "x_embedder.proj.1",
    "time_embed.norm": "t_embedding_norm",
    "norm_out.linear_1": "final_layer.adaln_modulation.1",
    "norm_out.linear_2": "final_layer.adaln_modulation.2",
    "proj_out": "final_layer.linear",
}


_AM_TE_BASE_RE   = re.compile(r"^lora_te_layers_(\d+)_(.+)$")


_AM_VAE_BASE_RE  = re.compile(r"^(?:lora_vae|lora_first_stage_model)_(.+)$")


def _am_strip_lora_suffix(down_k: str) -> str | None:
    if down_k.endswith(".lora_down.weight"):
        return down_k[:-len(".lora_down.weight")]
    if down_k.endswith(".lora_A.weight"):
        return down_k[:-len(".lora_A.weight")]
    return None


def _am_merge_pairs(tokens: list[str]) -> list[str]:
    # q_proj, k_proj, v_proj, o_proj, out_proj, output_proj, *_norm >> single token
    out = []
    i = 0
    pair2 = {"proj", "norm"}
    head_ok = {"q","k","v","o","out","output"}
    while i < len(tokens):
        if (i + 1) < len(tokens) and (tokens[i] in head_ok) and (tokens[i+1] in pair2):
            out.append(tokens[i] + "_" + tokens[i+1])
            i += 2
            continue
        out.append(tokens[i])
        i += 1
    return out


def _am_tail_to_path(tail: str) -> list[str]:
    """
    Convert Anima kohya-style LoRA tail names to likely checkpoint module paths.

    Examples:
      self_attn_q_proj              -> self_attn.q_proj
      cross_attn_output_proj        -> cross_attn.output_proj / cross_attn.o_proj / cross_attn.out_proj
      mlp_layer1                    -> mlp.layer1
      lora_te_layers_*_mlp_gate_proj -> mlp.gate_proj
    """
    tail = str(tail or "").strip().strip("_")
    if not tail:
        return []

    # Explicit aliases for the exact Anima key families seen in CR.txt / GS.txt.
    explicit: dict[str, list[str]] = {}
    for attn in ("self_attn", "cross_attn"):
        explicit[f"{attn}_q_proj"] = [f"{attn}.q_proj", f"{attn}.to_q"]
        explicit[f"{attn}_k_proj"] = [f"{attn}.k_proj", f"{attn}.to_k"]
        explicit[f"{attn}_v_proj"] = [f"{attn}.v_proj", f"{attn}.to_v"]
        explicit[f"{attn}_o_proj"] = [
            f"{attn}.o_proj", f"{attn}.output_proj", f"{attn}.out_proj", f"{attn}.to_out.0", f"{attn}.to_out"
        ]
        explicit[f"{attn}_out_proj"] = [
            f"{attn}.out_proj", f"{attn}.o_proj", f"{attn}.output_proj", f"{attn}.to_out.0", f"{attn}.to_out"
        ]
        explicit[f"{attn}_output_proj"] = [
            f"{attn}.output_proj", f"{attn}.o_proj", f"{attn}.out_proj", f"{attn}.to_out.0", f"{attn}.to_out"
        ]

    explicit.update({
        "mlp_layer1": ["mlp.layer1", "mlp.fc1", "mlp.w1", "mlp.gate_proj"],
        "mlp_layer2": ["mlp.layer2", "mlp.fc2", "mlp.w2", "mlp.down_proj"],
        "mlp_gate_proj": ["mlp.gate_proj", "mlp.w1", "mlp.layer1"],
        "mlp_up_proj":   ["mlp.up_proj", "mlp.w3", "mlp.layer1"],
        "mlp_down_proj": ["mlp.down_proj", "mlp.w2", "mlp.layer2"],
        "input_layernorm": ["input_layernorm"],
        "post_attention_layernorm": ["post_attention_layernorm"],
        "final_layernorm": ["final_layernorm"],
    })

    paths = list(explicit.get(tail, []))

    groups = [
        "adaln_modulation_cross_attn",
        "adaln_modulation_self_attn",
        "adaln_modulation_mlp",
        "cross_attn",
        "self_attn",
        "mlp",
    ]
    grp = None
    rest = None
    for g in sorted(groups, key=len, reverse=True):
        if tail.startswith(g + "_"):
            grp = g
            rest = tail[len(g) + 1:]
            break

    if grp is None:
        paths.append(tail.replace("_", "."))
    elif rest and rest.isdigit():
        paths.append(f"{grp}.{rest}")
    elif rest:
        toks = _am_merge_pairs(rest.split("_"))
        sub = ".".join(toks)
        paths.append(f"{grp}.{sub}")

        if sub.endswith("o_proj"):
            base = sub[:-len("o_proj")]
            paths.extend([f"{grp}.{base}output_proj", f"{grp}.{base}out_proj"])
        if sub.endswith("output_proj"):
            base = sub[:-len("output_proj")]
            paths.extend([f"{grp}.{base}o_proj", f"{grp}.{base}out_proj"])
        if sub.endswith("out_proj"):
            base = sub[:-len("out_proj")]
            paths.extend([f"{grp}.{base}o_proj", f"{grp}.{base}output_proj"])

    # Delete duplicates while preserving order.
    seen = set()
    out = []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _am_existing_or_first(theta_0: dict, candidates: list[str]) -> str | None:
    for cand in candidates:
        if cand in theta_0:
            return cand
    return candidates[0] if candidates else None


def _am_weight_candidates(prefixes: list[str], idx: int, paths: list[str]) -> list[str]:
    out = []
    for pref in prefixes:
        for path in paths:
            out.append(f"{pref}{idx}.{path}.weight")
    return out


def _am_prefixed_weight_candidates(prefixes: list[str], paths: list[str]) -> list[str]:
    out = []
    for pref in prefixes:
        for path in paths:
            out.append(f"{pref}{path}.weight")
    return out


def _am_expand_numeric_mlp_tail(tail: str) -> list[str]:
    """Add common aliases for direct MLP numeric modules such as mlp.0 / mlp.2."""
    tail = str(tail or "").strip().strip(".")
    if tail == "mlp.0":
        return ["mlp.0", "mlp.layer1", "mlp.fc1", "mlp.gate_proj"]
    if tail == "mlp.2":
        return ["mlp.2", "mlp.layer2", "mlp.fc2", "mlp.down_proj"]
    if tail == "mlp.1":
        return ["mlp.1", "mlp.up_proj"]
    return [tail] if tail else []


def _am_dot_tail_to_paths(tail: str) -> list[str]:
    """
    Convert direct dotted Anima LoRA tails to checkpoint module paths.

    Examples from AB-style LoRAs:
      cross_attn.k_proj                  -> cross_attn.k_proj
      mlp.layer1                         -> mlp.layer1
      adaln_modulation_self_attn.1       -> adaln_modulation_self_attn.1
    """
    tail = str(tail or "").strip().strip(".")
    if not tail:
        return []

    paths = _am_expand_numeric_mlp_tail(tail)

    # Some Anima checkpoints/trainers differ only in output projection naming.
    # Handle both nested tails (cross_attn.o_proj) and root tails (out_proj).
    if tail in {"o_proj", "out_proj", "output_proj"}:
        paths.extend(["o_proj", "out_proj", "output_proj"])
    if tail.endswith(".o_proj"):
        root = tail[:-len(".o_proj")]
        paths.extend([root + ".output_proj", root + ".out_proj"])
    if tail.endswith(".output_proj"):
        root = tail[:-len(".output_proj")]
        paths.extend([root + ".o_proj", root + ".out_proj"])
    if tail.endswith(".out_proj"):
        root = tail[:-len(".out_proj")]
        paths.extend([root + ".o_proj", root + ".output_proj"])

    # Direct files may include a shortened diffusion root in the LoRA key,
    # but the actual checkpoint usually stores model.diffusion_model.*.
    seen = set()
    out = []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def anima_target_candidates_from_lora_down(down_k: str) -> list[str]:
    """Return candidate checkpoint weight keys for an Anima LoRA down key."""
    base = _am_strip_lora_suffix(down_k)
    if base is None:
        return []

    # --- DiT side: Diffusers/PEFT Anima keys ---
    #   transformer.core.transformer_blocks.0.attn1.to_k.lora_A.weight
    #   transformer.core.transformer_blocks.0.norm1.linear_1.lora_A.weight
    #
    # These are the Diffusers CosmosTransformer3DModel names used by the Anima
    # pipeline.  Convert them back to the native Anima checkpoint module names.
    m = _AM_DIFFUSERS_BLOCK_BASE_RE.match(base)
    if m:
        bi = int(m.group(1))
        diffusers_tail = m.group(2)
        native_tail = _AM_DIFFUSERS_BLOCK_TO_NATIVE.get(diffusers_tail)
        if native_tail is not None:
            return _am_weight_candidates([
                "model.diffusion_model.blocks.",
                "net.blocks.",
                "blocks.",
                "diffusion_model.blocks.",
            ], bi, [native_tail])

    # --- Diffusers/PEFT Anima root modules (optional LoRA targets) ---
    # Supports the common transformer.core.* wrapper while leaving unknown
    # roots untouched so they can be handled by later resolvers.
    mr = _AM_DIFFUSERS_ROOT_BASE_RE.match(base)
    if mr:
        diffusers_root = mr.group(1)
        native_root = _AM_DIFFUSERS_ROOT_TO_NATIVE.get(diffusers_root)
        if native_root is not None:
            return _am_prefixed_weight_candidates([
                "model.diffusion_model.",
                "net.",
                "",
                "diffusion_model.",
            ], [native_root])

        # Diffusers time embedding maps to native t_embedder; the official
        # Anima checkpoints normally use index 1, but accept nearby wrappers.
        mt = re.match(r"^time_embed\.t_embedder\.(linear_[12])$", diffusers_root)
        if mt:
            leaf = mt.group(1)
            out = []
            for pref in ("model.diffusion_model.", "net.", "", "diffusion_model."):
                for idx in (1, 0, 2):
                    out.append(f"{pref}t_embedder.{idx}.{leaf}.weight")
            return out

    # --- DiT side: kohya-style Anima keys ---
    #   lora_unet_blocks_0_cross_attn_k_proj.lora_A.weight
    m = _AM_UNET_BASE_RE.match(base)
    if m:
        bi = int(m.group(1))
        tail = m.group(2)
        paths = _am_tail_to_path(tail)
        return _am_weight_candidates([
            "model.diffusion_model.blocks.",
            "net.blocks.",
            "blocks.",
            "diffusion_model.blocks.",
        ], bi, paths)

    # --- DiT side: direct module-path Anima keys ---
    #   diffusion_model.blocks.0.cross_attn.k_proj.lora_A.weight
    #   model.diffusion_model.blocks.0.adaln_modulation_mlp.1.lora_down.weight
    m = _AM_UNET_DOT_BASE_RE.match(base)
    if m:
        bi = int(m.group(1))
        tail = m.group(2)
        paths = _am_dot_tail_to_paths(tail)
        return _am_weight_candidates([
            "model.diffusion_model.blocks.",
            "net.blocks.",
            "blocks.",
            "diffusion_model.blocks.",
        ], bi, paths)

    # --- DiT final layer: direct module-path Anima keys ---
    #   diffusion_model.final_layer.linear.lora_down.weight
    #   diffusion_model.final_layer.adaln_modulation.1.lora_down.weight
    m = _AM_FINAL_LAYER_DOT_BASE_RE.match(base)
    if m:
        tail = m.group(1)
        paths = _am_dot_tail_to_paths(tail)
        return _am_prefixed_weight_candidates([
            "model.diffusion_model.final_layer.",
            "net.final_layer.",
            "final_layer.",
            "diffusion_model.final_layer.",
        ], paths)

    # --- LLM adapter blocks: direct module-path Anima keys ---
    #   diffusion_model.llm_adapter.blocks.0.cross_attn.q_proj.lora_down.weight
    #   diffusion_model.llm_adapter.blocks.0.mlp.0.lora_down.weight
    m = _AM_LLM_ADAPTER_DOT_BASE_RE.match(base)
    if m:
        bi = int(m.group(1))
        tail = m.group(2)
        paths = _am_dot_tail_to_paths(tail)
        return _am_weight_candidates([
            "model.diffusion_model.llm_adapter.blocks.",
            "net.llm_adapter.blocks.",
            "llm_adapter.blocks.",
            "diffusion_model.llm_adapter.blocks.",
        ], bi, paths)

    # --- LLM adapter root: direct module-path Anima keys ---
    #   diffusion_model.llm_adapter.embed.lora_down.weight
    #   diffusion_model.llm_adapter.out_proj.lora_down.weight
    m = _AM_LLM_ADAPTER_ROOT_DOT_BASE_RE.match(base)
    if m:
        tail = m.group(1)
        paths = _am_dot_tail_to_paths(tail)
        return _am_prefixed_weight_candidates([
            "model.diffusion_model.llm_adapter.",
            "net.llm_adapter.",
            "llm_adapter.",
            "diffusion_model.llm_adapter.",
        ], paths)

    # --- Time embedder: direct module-path Anima keys ---
    #   diffusion_model.t_embedder.1.linear_1.lora_down.weight
    #   diffusion_model.t_embedder.1.linear_2.lora_down.weight
    m = _AM_T_EMBEDDER_DOT_BASE_RE.match(base)
    if m:
        tail = m.group(1)
        paths = _am_dot_tail_to_paths(tail)
        return _am_prefixed_weight_candidates([
            "model.diffusion_model.t_embedder.",
            "net.t_embedder.",
            "t_embedder.",
            "diffusion_model.t_embedder.",
        ], paths)

    # --- Input embedder: direct module-path Anima keys ---
    #   diffusion_model.x_embedder.proj.1.lora_down.weight
    m = _AM_X_EMBEDDER_DOT_BASE_RE.match(base)
    if m:
        tail = m.group(1)
        paths = _am_dot_tail_to_paths(tail)
        return _am_prefixed_weight_candidates([
            "model.diffusion_model.x_embedder.",
            "net.x_embedder.",
            "x_embedder.",
            "diffusion_model.x_embedder.",
        ], paths)

    # --- Text encoder side (Qwen3-0.6B) ---
    m = _AM_TE_BASE_RE.match(base)
    if m:
        li = int(m.group(1))
        tail = m.group(2)
        paths = _am_tail_to_path(tail)
        return _am_weight_candidates([
            "cond_stage_model.qwen3_06b.transformer.model.layers.",
            "cond_stage_model.qwen3_06b_base.transformer.model.layers.",
            "cond_stage_model.qwen3_06b.model.layers.",
            "cond_stage_model.qwen3_06b_base.model.layers.",
            "text_encoders.qwen3_06b.transformer.model.layers.",
            "text_encoders.qwen3_06b_base.transformer.model.layers.",
            "text_encoders.qwen3_06b.model.layers.",
            "text_encoders.qwen3_06b_base.model.layers.",
            "qwen3_06b.transformer.model.layers.",
            "qwen3_06b_base.transformer.model.layers.",
            "qwen3_06b.model.layers.",
            "qwen3_06b_base.model.layers.",
        ], li, paths)

    # --- VAE side (optional) ---
    mv = _AM_VAE_BASE_RE.match(base)
    if mv:
        tail = mv.group(1)
        dotted = tail.replace("_", ".")
        return [
            f"first_stage_model.{dotted}.weight",
            f"vae.{dotted}.weight",
            f"model.first_stage_model.{dotted}.weight",
        ]

    return []


_ANIMA_LORA_BLOCK_PATTERNS = (
    re.compile(r"^(?:base_model\.model\.)?(?:(?:transformer\.)?core\.|transformer\.)?transformer_blocks\.(\d+)\."),
    re.compile(r"^lora_(?:unet|transformer)_blocks_(\d+)_"),
    re.compile(r"^(?:model\.)?diffusion_model\.blocks\.(\d+)\."),
    re.compile(r"^(?:net\.)?blocks\.(\d+)\."),
)


_ANIMA_WEIGHT_BLOCK_RE = re.compile(
    r"^((?:(?:model\.)?diffusion_model\.|net\.)?blocks\.)(\d+)(\..+)$"
)


def _anima_lora_block_index(key: str) -> int | None:
    base = _am_strip_lora_suffix(key)
    if base is None:
        return None
    for pat in _ANIMA_LORA_BLOCK_PATTERNS:
        match = pat.match(base)
        if match:
            return int(match.group(1))
    return None


def _anima_metadata_depth(meta: dict) -> tuple[int | None, str]:
    # Explicit author-supplied numeric tags take precedence. Do not interpret
    # generic LoRA rank, alpha, step-count or model title as a depth marker.
    for key in ("anima_lora_source_blocks", "anima_source_blocks", "source_anima_blocks"):
        value = meta.get(key)
        if value is not None and str(value).strip():
            try:
                depth = int(str(value).strip())
            except (ValueError, TypeError):
                raise ValueError(f"Invalid Anima depth metadata {key}={value!r}")
            if depth not in (28, 40):
                raise ValueError(f"Unsupported Anima source depth in {key}: {depth}")
            return depth, f"metadata:{key}"
    for key in ("ss_sd_model_name", "ss_base_model_version", "modelspec.architecture", "source_model", "base_model"):
        value = meta.get(key)
        if not isinstance(value, str):
            continue
        label = value.lower()
        if re.search(r"anima[ _.-]*(?:2[._-]?9b|29b|2[._-]?9[ _-]?b|40[ _-]?blocks?)", label):
            return 40, f"metadata:{key}"
        if re.search(r"anima[ _.-]*(?:base|28[ _-]?blocks?)", label):
            return 28, f"metadata:{key}"
    return None, ""


def detect_anima_lora_source_depth(keys, meta: dict | None = None, *, requested: str = "auto") -> tuple[int | None, str]:
    """Conservative source-depth inference. None means root-only LoRA (no main blocks).

    With sparse/partial block-only LoRAs, 28 and 40 may be indistinguishable.
    In auto mode such cases are deliberately rejected, not silently mixed.
    """
    indices = {i for key in keys if (i := _anima_lora_block_index(str(key))) is not None}
    if any(i >= 40 for i in indices):
        raise ValueError(f"Anima LoRA block index exceeds 39: {max(indices)}")
    md, md_source = _anima_metadata_depth(meta or {})
    selected = str(requested or "auto").strip().lower()
    if selected not in {"auto", "28", "40"}:
        raise ValueError(f"Invalid --anima_lora_source: {selected!r}")
    if selected != "auto":
        depth = int(selected)
        if indices and max(indices) >= depth:
            raise ValueError(f"LoRA block index {max(indices)} out of range for forced {depth}-block source")
        if md is not None and md != depth:
            raise ValueError(f"Forced Anima source {depth} conflicts with metadata {md} ({md_source})")
        return depth, "user override"
    if not indices:
        return None, "root-only LoRA (no main blocks)"
    if max(indices) >= 28:
        if md is not None and md != 40:
            raise ValueError(f"LoRA keys indicate 40 blocks, but {md_source} indicates {md}")
        return 40, "keys: block index >= 28"
    if md is not None:
        return md, md_source
    if 27 in indices and len(indices) >= 22:
        return 28, f"keys: {len(indices)}/28 blocks including L27 (high-confidence heuristic)"
    raise ValueError(
        f"Ambiguous Anima LoRA depth (observed {len(indices)} blocks, indices "
        f"{min(indices)}..{max(indices)}). Supply --anima_lora_source 28 or 40, "
        "or add safetensors metadata anima_lora_source_blocks=28/40."
    )


def prepare_anima_bake_compat(lora_sd: dict, meta: dict, checkpoint_sd: dict, *, source: str = "auto",
                                inserted: str = "original", inserted_scale: float = 1.0) -> dict:
    target = detect_anima_block_count(checkpoint_sd)
    if target not in (ANIMA_BASE_BLOCK_COUNT, ANIMA29_BLOCK_COUNT):
        raise ValueError(f"Anima checkpoint requires a complete 28- or 40-block topology (detected {target})")
    src, reason = detect_anima_lora_source_depth(lora_sd.keys(), meta, requested=source)
    inserted = str(inserted or "original").lower()
    if inserted not in {"original", "expanded"}:
        raise ValueError(f"Invalid Anima insertion mode: {inserted!r}")
    inserted_scale = float(inserted_scale)
    if not math.isfinite(inserted_scale) or inserted_scale < 0:
        raise ValueError("--anima_inserted_scale must be finite and >= 0")
    print(f"[anima-bake] source={src or 'root-only'} target={target} reason={reason}; "
          f"mode={inserted} inserted_scale={inserted_scale:g}")
    return {"source": src or target, "target": target, "inserted": inserted,
            "inserted_scale": inserted_scale, "reason": reason}


def anima_resolve_targets_compatible(down_key: str, checkpoint_sd: dict, compat: dict) -> list[tuple[str, float]]:
    """Return checkpoint key/strength pairs. No fallback to same-index on mismatch."""
    src, dst = compat["source"], compat["target"]
    candidates = anima_target_candidates_from_lora_down(down_key)
    if not candidates:
        return []
    original_index = _anima_lora_block_index(down_key)
    targets: list[tuple[int | None, float]]
    if original_index is None or src == dst:
        targets = [(original_index, 1.0)]
    elif src == 28 and dst == 40:
        if original_index not in ANIMA28_TO_40:
            return []
        targets = [(ANIMA28_TO_40[original_index], 1.0)]
        if compat["inserted"] == "expanded" and compat["inserted_scale"] > 0:
            targets.extend((i, compat["inserted_scale"]) for i, source in
                           ANIMA29_INSERTED_TO_SOURCE.items() if source == original_index)
    elif src == 40 and dst == 28:
        if original_index not in ANIMA40_TO_28:
            return []  # inserted 2.9B layers have no 28-block counterpart
        targets = [(ANIMA40_TO_28[original_index], 1.0)]
    else:
        raise ValueError(f"Unsupported Anima topology conversion: {src}->{dst}")
    resolved = []
    for dest_idx, strength in targets:
        for candidate in candidates:
            if original_index is not None:
                match = _ANIMA_WEIGHT_BLOCK_RE.match(candidate)
                if not match:
                    continue
                candidate = f"{match.group(1)}{dest_idx}{match.group(3)}"
            if candidate in checkpoint_sd:
                resolved.append((candidate, float(strength)))
                break
    return resolved


def validate_anima_bake_shapes(entries, lora_sd: dict, checkpoint_sd: dict) -> None:
    """Check every resolved LoRA matrix pair before modifying the checkpoint.

    Accepts (target,down,up) triples; avoids constructing large U@D tensors.
    """
    errors = []
    for target, down_k, up_k in entries:
        W = checkpoint_sd.get(target)
        down, up = lora_sd.get(down_k), lora_sd.get(up_k)
        if not all(isinstance(t, torch.Tensor) for t in (W, down, up)):
            errors.append(f"{down_k} -> {target}: missing tensor")
            continue
        try:
            if up.ndim == 2 and down.ndim == 2 and W.ndim == 2:
                ok = up.shape[1] == down.shape[0] and (up.shape[0], down.shape[1]) == tuple(W.shape)
            elif up.ndim == 4 and down.ndim == 4 and W.ndim == 4:
                ok = (up.shape[1] == down.shape[0] and up.shape[2:] == (1, 1)
                      and (up.shape[0], down.shape[1], down.shape[2], down.shape[3]) == tuple(W.shape))
            else:
                ok = False
        except (ValueError, IndexError):
            ok = False
        if not ok:
            errors.append(f"{down_k} {tuple(down.shape)}/{tuple(up.shape)} -> "
                          f"{target} {tuple(W.shape)}")
        if len(errors) >= 8:
            break
    if errors:
        raise ValueError("Anima Bake tensor shape mismatch; aborting before applying LoRA:\n  " +
                         "\n  ".join(errors))


def anima_resolve_target_any(down_k: str, theta_0: dict) -> str | None:
    """AM LoRA down key -> existing checkpoint weight key when possible."""
    return _am_existing_or_first(theta_0, anima_target_candidates_from_lora_down(down_k))
