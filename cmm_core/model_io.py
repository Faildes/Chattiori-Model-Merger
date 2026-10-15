"""Model io services."""
from __future__ import annotations

from .cache import normalize_path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import UnifiedModel
    from .model_info import ModelInfo

import os


def _model_path(root: str, name: str | None) -> str | None:
    return None if name is None else normalize_path(os.path.join(root, name))


def _model_stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def _load_umodel(path: str, *, name: str | None = None, device: str = "cpu", model_type: str = "checkpoint", verify_hash: bool = True, cache_path: str | None = None, int8_compute_dtype=None) -> UnifiedModel:
    from .model import UnifiedModel
    return UnifiedModel.from_file(
        path, name=name, device=device, model_type=model_type, verify_hash=verify_hash,
        cache_path=cache_path, int8_compute_dtype=int8_compute_dtype
    )


def _clone_info(src: UnifiedModel | None, *, name: str | None = None, path: str | None = None) -> ModelInfo:
    from .model_info import ModelInfo
    info = src.info.clone() if src is not None else ModelInfo(model_type="checkpoint")
    if name is not None:
        info.name = name
    if path is not None:
        info.path = path
    return info


def _build_output_path(args) -> tuple[str, str, str]:
    fmt = "safetensors" if args.save_safetensors else "ckpt"
    output_name = args.output
    output_file = f"{output_name}.{fmt}"
    output_path = normalize_path(os.path.join(args.model_path, output_file))

    if os.path.isfile(output_path):
        if args.force:
            print(f"[force] Overwriting existing file: {output_path}")
            # Keep the previous file until UnifiedModel.save atomically replaces it.
        else:
            i = 0
            while os.path.isfile(output_path):
                output_name = f"{args.output}_{i:02}"
                output_file = f"{output_name}.{fmt}"
                output_path = normalize_path(os.path.join(args.model_path, output_file))
                i += 1
            print(f"Assigned result checkpoint name as {output_file}\n")

    return output_name, output_file, output_path


def _save_umodel(model: UnifiedModel, path: str, *, args, metadata: dict | None = None) -> None:
    if metadata:
        model.info.metadata.update(metadata)
    model.save(
        path,
        no_metadata=bool(args.no_metadata),
        save_half=bool(args.save_half),
        save_quarter=bool(args.save_quarter),
        save_bhalf=bool(args.save_bhalf),
        save_int8=bool(getattr(args, "save_int8", False)),
        prune=bool(args.prune),
        args=args,
    )


def _register_merge_parents(dst: UnifiedModel, *parents: UnifiedModel | None) -> None:
    for i, p in enumerate(parents):
        if p is not None:
            dst.register_parent(p, role=f"model_{i}")
