"""Per-operation options, independent of CLI parsing and module globals."""
from dataclasses import dataclass


@dataclass
class BakeOptions:
    """Defaults shared by programmatic Bake and LoRA Merge calls.

    CLI argparse.Namespace objects are also accepted by the engines.
    Create one instance for each operation; no shared mutable options exist.
    """

    no_metadata: bool = False
    memo: str | None = None
    prune: bool = False
    keep_ema: bool = False
    save_half: bool = False
    save_bhalf: bool = False
    save_quarter: bool = False
    save_int8: bool = False
    save_precision: str = "fp32"
    bake_norm: str = "sqrt"
    bake_scale: float = 1.0
    bake_clip_scale: float = 1.0
    bake_unet_only: bool = False
    bake_rank_cap: int = 0
    bake_clamp_q: float = 0.0
    bake_delta_cap: float = 0.0
    bake_fp32: bool = False
    bake_guard: str = "auto"
    bake_guard_cap: float = 0.05
    bake_guard_skip: float = 0.25
    bake_budget: str = ""
    bake_budget_report: bool = False
    anima_lora_source: str = "auto"
    anima_inserted: str = "original"
    anima_inserted_scale: float = 1.0
