# Chattiori Model Merger architecture

## Compatibility entry points

`merge.py`, `lora_bake.py`, `model.py`, and `Utils.py` preserve existing launch and import paths. Edit services in `cmm_core` for implementation changes. `merge_modes.py` contains the mode equations and scratch buffers.

## Dependency direction

CLI -> engine -> key resolution / ratios / arithmetic / model IO.

The following module paths are relative to `cmm_core/`:

- `merge_cli.py`, `lora_cli.py`: argument definitions and dispatch.
- `merge_runtime.py`: checkpoint merge orchestration and tensor ownership.
- `merge_metadata.py`, `merge_cosine.py`, `merge_filters.py`, `merge_validation.py`: stateless support routines.
- `block_tables.py`: block lists and Anima mappings, importable with only the standard library.
- `anima_topology.py`: Anima 28/40 key and ratio conversion.
- `architecture.py`: family detection and key-to-block mapping.
- `lora_anima.py`, `lora_sd.py`, `lora_zimage.py`, `lora_krea2.py`: architecture-specific LoRA resolution.
- `lora_spec.py`, `lora_plan.py`, `lora_budget.py`: LoRA specifications, application plans, and update budgets.
- `lora_engine.py`: standard and DARE Bake.
- `lora_tensor.py`, `lora_merge.py`: matrix arithmetic, rank compression, and LoRA merging.
- `bake_options.py`: per-operation options.
- `model.py`, `model_info.py`, `model_tensors.py`, `model_detection.py`: model objects, metadata, tensor preparation, and detection.
- `model_io.py`, `lora_io.py`, `precision.py`, `cache.py`: loading, saving, quantization, and caches.
- `atomic_io.py`: same-directory temporary serialization followed by atomic replacement. A failed serializer leaves the previous output intact.
- `ratios.py`, `components.py`, `text_encoder.py`, `finetune.py`, `saturation.py`, `permutation.py`: individual merge features.
- `turbo.py`: explicit delta transfer and compatibility dispatch.
- `turbo_legacy.py`: the historical affine conversion, available only by explicit selection.

## Python usage

```python
from cmm_core.bake_options import BakeOptions
from cmm_core.lora_engine import pluslora

options = BakeOptions(
    anima_lora_source="auto",
    anima_inserted="original",
    bake_norm="none",
)
pluslora(
    [("style.safetensors", "1.0")],
    "base.safetensors", "output.safetensors", "/models",
    device="cpu", options=options,
)
```

Use explicit `options` in new Python code. The root compatibility facade still accepts legacy `lora_bake.args = namespace` calls. Existing options are retained; the intentional Turbo semantic/default changes are documented in `TURBO.md`.

Distribute the complete package together with its root presets and permutation JSON files.
