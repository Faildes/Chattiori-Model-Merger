"""Merge support services."""
from __future__ import annotations

from .finetune import _finetune_inplace
from .model import UnifiedModel
from .text_encoder import _clip_tier_for_flux
from .text_encoder import _clip_tier_for_xl
from .text_encoder import _clip_tier_for_zi
from .text_encoder import _clipxor_semi_hard_blend
from .text_encoder import _collect_clip_pairs_by_suffix
from .text_encoder import _collect_clipxor_targets
from tqdm.auto import tqdm
import os
import torch


_LEGACY_MODE_ALIASES = {
    "CLIPXOR": ("NoIn", True),
    "XDARE": ("DARE", True),
}


_COMPONENT_SYNONYMS = {
    "u": "unet", "unet": "unet",
    "v": "vae", "vae": "vae",
    "clip": "clip", "te": "clip",
    "clip-l": "clip-l", "clipl": "clip-l", "clip_l": "clip-l", "l": "clip-l", "text-l": "clip-l",
    "clip-g": "clip-g", "clipg": "clip-g", "clip_g": "clip-g", "g": "clip-g", "text-g": "clip-g",
    "denoiser": "transformer", "denoise": "transformer", "transformer": "transformer", "mmdit": "transformer",
    "t5": "text", "t5-xxl": "text", "text": "text", "text1": "text", "text2": "text2",
    "all": "all",
}


_ALL_COMPONENTS = {"unet", "vae", "clip-l", "clip-g", "clip", "transformer", "text", "text2"}


def _parse_save_component_values(values) -> set[str]:
    """Parse repeatable --save-component values without silently accepting typos."""
    if not values:
        return set()
    tokens = []
    for value in values:
        tokens.extend(t.strip().lower() for t in str(value).replace(";", ",").split(",") if t.strip())
    unknown = sorted({t for t in tokens if t not in _COMPONENT_SYNONYMS})
    if unknown:
        raise ValueError(
            "Unknown --save-component value(s): " + ", ".join(unknown) +
            ". Supported values: unet, vae, clip, clip-l, clip-g, transformer, text, text2, all."
        )
    mapped = {_COMPONENT_SYNONYMS[t] for t in tokens}
    return set(_ALL_COMPONENTS) if "all" in mapped else mapped


@torch.inference_mode()
def _apply_clipxor_inplace(model0: UnifiedModel, model1: UnifiedModel, *, fine=None, arch=None) -> int:
    """Apply the former CLIPXOR mode as a pre-merge option."""
    base_hardness = 0.70
    hard_l = base_hardness
    hard_g = base_hardness
    hard_t5 = 0.60
    hard_clip = base_hardness

    arch_a = model0.arch
    arch_b = model1.arch
    targets = _collect_clipxor_targets(model0.theta, model1.theta, arch=arch_a)

    suffix_pairs = []
    if not targets:
        suffix_pairs = _collect_clip_pairs_by_suffix(model0.theta, model1.theta, arch_a, arch_b)
        targets = [ka for (_, ka, _) in suffix_pairs]

    if not targets:
        print(
            "[CLIPXOR] No eligible CLIP keys to merge (even after suffix matching).\n"
            "Architectures may be incompatible or shapes differ."
        )
        return 0

    suffix_to_kb = {ka: kb for (_, ka, kb) in suffix_pairs} if suffix_pairs else {}
    if arch_a.get("XL", False) or arch_b.get("XL", False):
        tier_fn = _clip_tier_for_xl
    elif arch_a.get("FLUX", False) or arch_b.get("FLUX", False):
        tier_fn = _clip_tier_for_flux
    elif arch_a.get("ZI", False) or arch_b.get("ZI", False):
        tier_fn = _clip_tier_for_zi
    else:
        tier_fn = None

    merged_count = 0
    for key_a in tqdm(targets, desc="CLIPXOR pre-merge...", total=len(targets)):
        key_b = key_a if key_a in model1.theta else suffix_to_kb.get(key_a)
        if key_b is None:
            continue
        a = model0.theta.get(key_a)
        b = model1.theta.get(key_b)
        if a is None or b is None:
            continue

        hardness = base_hardness
        if tier_fn is not None:
            tier = tier_fn(key_a)
            if tier == "clip-l":
                hardness = hard_l
            elif tier == "clip-g":
                hardness = hard_g
            elif tier in {"t5", "qwen3_4b"}:
                hardness = hard_t5
            elif tier in {"clip", "cap_embedder"}:
                hardness = hard_clip

        merged = _clipxor_semi_hard_blend(
            a, b, hardness=float(hardness), use_cosine_gate=True, keep_stats=True
        )
        if fine:
            merged = _finetune_inplace(key_a, merged, fine, arch=arch or arch_a)
        model0.theta[key_a] = merged
        merged_count += 1

    print(f"[CLIPXOR] pre-merged {merged_count} text-encoder tensors")
    return merged_count


def _safe_thread_default() -> int:
    raw = os.environ.get("CHATTIORI_CPU_THREADS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    cpus = os.cpu_count() or 4
    return max(1, min(8, max(1, cpus // 2)))


def _configure_cpu_threads(cpu_threads: int, interop_threads: int) -> None:
    cpu_threads = max(1, int(cpu_threads))
    interop_threads = max(1, int(interop_threads))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = str(cpu_threads)
    try:
        torch.set_num_threads(cpu_threads)
    except Exception as exc:
        print(f"[resource] torch.set_num_threads({cpu_threads}) failed: {exc}")
    try:
        torch.set_num_interop_threads(interop_threads)
    except RuntimeError:
        # PyTorch permits setting this only before inter-op work starts.
        pass
    print(f"[resource] CPU threads={cpu_threads}, interop={interop_threads}")
