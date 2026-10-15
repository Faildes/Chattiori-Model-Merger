"""LoRA CLI parser and dispatch; all numerical code is in the services."""
from __future__ import annotations
import argparse
import os
from .precision import configure_save_precision
from .cache import normalize_path
from .lora_spec import get_loralist, _resolve_lora_path
from .lora_tensor import CLAMP_QUANTILE_DEFAULT
from .lora_engine import pluslora, darelora
from .lora_merge import merge_loras_only

def build_parser():
    parser = argparse.ArgumentParser(description="Merge several loras to checkpoint")
    parser.add_argument("model_path", type=str, help="Path to models")
    parser.add_argument("checkpoint", type=str, nargs="?", help="Name of the checkpoint", default=None)
    parser.add_argument("loras", type=str, nargs="?", help="Path and alpha of LoRAs eg.)\"Path:alpha,Path:alpha, ...\"", default=None)
    parser.add_argument(
        "--save_precision", "--save-precision",
        dest="save_precision", default="fp32", metavar="PRECISION",
        help=("Output precision. Canonical values: fp32, fp16, bf16, fp8, int8. "
              "Aliases such as full/float32, half/float16, bhalf/bfloat16, "
              "quarter/float8, and i8 are accepted."),
    )
    parser.add_argument("--prune", action="store_true", help="Prune Model", required=False)
    parser.add_argument("--keep_ema", action="store_true", help="Keep ema", required=False)
    parser.add_argument("--dare", action="store_true", help="Use DARE Merge")
    parser.add_argument("--anima_lora_source", choices=["auto", "28", "40"], default="auto",
                        help="Anima LoRA training topology. Auto uses metadata / visible layer indices; ambiguous partial LoRAs stop safely.")
    parser.add_argument("--anima_inserted", choices=["original", "expanded"], default="original",
                        help="28->40 Bake: original maps to the native spine; expanded also updates inserted 12 blocks.")
    parser.add_argument("--anima_inserted_scale", type=float, default=1.0,
                        help="Additional 40-block inserted-layer strength when --anima_inserted expanded (>=0).")
    parser.add_argument("--merge_loras", action="store_true",
                        help="Merge multiple LoRAs into a single LoRA (does NOT bake into checkpoint)")
    parser.add_argument("--merge_rank", type=int, default=64,
                        help="Rank cap for merged LoRA. 0 means unlimited (exact concat; can get huge). Default=64")
    parser.add_argument("--merge_arch", type=str, default="auto",
                        choices=["auto", "sd", "sdxl", "flux", "zi", "am", "k2", "krea2"],
                        help="Architecture for ratio/block mapping in merge mode. Default=auto")
    parser.add_argument("--merge_norm", type=str, default="none",
                    choices=["none","sqrt","mean"],
                    help="Global normalization for merging many LoRAs. mean=1/N, sqrt=1/sqrt(N).")
    parser.add_argument("--merge_scale", type=float, default=1.0,
                        help="Extra global scale multiplier applied after merge_norm.")
    parser.add_argument("--merge_unet_only", action="store_true",
                        help="Only merge UNet LoRA modules (skip text encoders).")
    parser.add_argument("--merge_clamp_q", type=float, default=CLAMP_QUANTILE_DEFAULT,
                        help="Quantile clamp applied to merged LoRA factors before save. Default=0.99")
    parser.add_argument("--merge_intermediate_mult", type=int, default=4,
                        help="Temporary rank multiplier before final compression. Default=4")
    parser.add_argument("--bake_clip_scale", type=float, default=1.0,
                    help="Global scale multiplier for text encoder LoRA modules when baking into checkpoint. Default=1.0 (no extra scaling).")
    parser.add_argument("--bake_unet_only", action="store_true",
                    help="Bake only UNet/DiT modules (skip text encoder LoRA modules).")
    parser.add_argument("--bake_norm", type=str, default="sqrt", choices=["none","sqrt","mean"],
                        help="Global normalization when baking many LoRAs. sqrt=1/sqrt(N), mean=1/N.")
    parser.add_argument("--bake_scale", type=float, default=1.0,
                        help="Extra global multiplier applied after bake_norm.")
    parser.add_argument("--bake_rank_cap", type=int, default=0,
                        help="Per-module rank cap before applying. 0 disables.")
    parser.add_argument("--bake_clamp_q", type=float, default=0.0,
                        help="Quantile clamp for up/down weights (0 disables). Suggested 0.995~0.999.")
    parser.add_argument("--bake_delta_cap", type=float, default=0.0,
                        help="Per-module cap: ||ΔW||_F <= cap * ||W||_F (0 disables). Suggested 0.02~0.10.")
    parser.add_argument("--bake_fp32", action="store_true",
                        help="Accumulate LoRA deltas in fp32 then cast back to original dtype.")
    parser.add_argument("--bake_guard", type=str, default="auto",
                        choices=["none", "auto", "cap"],
                        help="Safety guard for baking. auto: enable cap when baking many LoRAs and bake_delta_cap<=0. cap: force bake_guard_cap. none: disable.")
    parser.add_argument("--bake_guard_cap", type=float, default=0.05,
                        help="Cap for relative update: ||ΔW||_F <= cap * ||W||_F (used by bake_guard). Suggested 0.02~0.10.")
    parser.add_argument("--bake_guard_skip", type=float, default=0.25,
                        help="Skip module if estimated ||ΔW||_F / ||W||_F exceeds this. 0 disables. Suggested 0.15~0.50.")
    parser.add_argument("--bake_budget_report", action="store_true",
        help="Print budget scaling report (top targets by shrink).")
    parser.add_argument("--no_metadata", action="store_true", help="Save without metadata")
    parser.add_argument("--memo",   type=str,   help="Additional info bake in metadata", default=None)
    parser.add_argument("--save_safetensors", action="store_true", help="Save as .safetensors", required=False)
    parser.add_argument("--output", type=str, help="Output file name, without extension", default="merged", required=False)
    parser.add_argument("--device", type=str, help="Device to use, defaults to cpu", default="cpu", required=False)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        configure_save_precision(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.model_path = normalize_path(args.model_path)

    ll = get_loralist(args.loras, model_path=args.model_path)
    if not ll:
        parser.error("At least one LoRA is required")
    out = normalize_path(os.path.join(args.model_path, f"{args.output}.{'safetensors' if args.save_safetensors else 'ckpt'}"))

    # --- LoRA merge only mode (no checkpoint bake) ---
    if getattr(args, "merge_loras", False):
        out_lora = normalize_path(os.path.join(
            args.model_path,
            f"{args.output}.safetensors"
        ))
        merge_loras_only(
            ll,
            out_lora,
            args.model_path,
            args.device,
            merge_rank=int(getattr(args, "merge_rank", 64)),
            arch_set=str(getattr(args, "merge_arch", "auto")),
            merge_norm=str(getattr(args, "merge_norm","none")), 
            merge_scale=float(getattr(args, "merge_scale", 1.0)), 
            unet_only=getattr(args, "merge_unet_only", False),
            clamp_quantile=float(getattr(args, "merge_clamp_q", CLAMP_QUANTILE_DEFAULT)),
            intermediate_mult=int(getattr(args, "merge_intermediate_mult", 4)),
            options=args,
        )
        raise SystemExit(0)
    else:
        if args.checkpoint is None:
            raise ValueError("checkpoint is None")
    
    if args.dare:
        mainlora = _resolve_lora_path(ll[0][0], args.model_path)
        darelora(mainlora, ll, args.checkpoint, out, args.model_path, args.device, options=args)
    else:
        pluslora(ll, args.checkpoint, out, args.model_path, args.device, options=args)
