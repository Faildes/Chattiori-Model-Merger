"""Merge cli services."""
from __future__ import annotations

from .merge_support import _LEGACY_MODE_ALIASES, _safe_thread_default
from merge_modes import theta_funcs
import argparse
import os


def build_parser():
    parser = argparse.ArgumentParser(description="Merge two or three models")

    parser.add_argument(
        "mode",
        choices=list(theta_funcs.keys()) + list(_LEGACY_MODE_ALIASES.keys()),
        help="Merging mode. CLIPXOR/XDARE are accepted only as deprecated compatibility aliases.",
    )
    parser.add_argument("model_path",   type=str,                           help="Path to models")
    parser.add_argument("model_0",      type=str,                           help="Name of model 0")
    parser.add_argument("model_1",      type=str,                nargs="?", help="Optional, Name of model 1", default=None)
    parser.add_argument("model_2",      type=str,                nargs="?", help="Optional, Name of model 2", default=None)

    for i in range(3):
        parser.add_argument(f"--m{i}_name", type=str, help=f"Custom name of model {i}", default=None, required=False)

    for dif in ["10","20","21"]:
        parser.add_argument(f"--use_dif_{dif}", action="store_true", help=f"Use the difference of model {dif[0]} and model {dif[1]} as model {max(int(dif[0]), int(dif[1]))}", required=False)

    for p in ["alpha","beta"]:
        parser.add_argument(f"--{p}", default=None if p == "alpha" else 0.0,
                            help=("Alpha strength: defaults to 1 for turbo/deturbo, 0 otherwise; explicit 0 is preserved."
                                  if p == "alpha" else "Beta strength; defaults to 0."))
        parser.add_argument(f"--rand_{p}", type=str, help=f"Random {p.capitalize()} value, optional", default=None, required=False)

    for flag, helpmsg in {
        "cosine0":          "Favor model 0's structure with details from the others (two/three models)",
        "cosine1":          "Favor model 1's structure with details from the others (two/three models)",
        "cosine2":          "Favor model 2's structure with details from the others (three models only)",
        "clipxor":          "Apply CLIPXOR to text-encoder tensors before the selected merge mode",
        "save_safetensors": "Save as .safetensors",
        "keep_ema":         "Keep ema",
        "delete_source":    "Delete the source checkpoint file",
        "no_metadata":      "Save without metadata",
        "prune":            "Prune Model",
        "force":            "Overwrite output if exists",
        "turbo":            "Apply delta (model_1 turbo, model_2 base) to model_0",
        "deturbo":          "Remove turbo delta (model_1 turbo, model_2 base) from model_0",
    }.items():
        parser.add_argument(f"--{flag}", action="store_true", help=helpmsg, required=False)

    parser.add_argument("--turbo_method", "--turbo-method", choices=["delta", "legacy"], default="delta",
                        help="Turbo conversion: delta uses A +/- alpha*(B-C); legacy reproduces the earlier affine heuristic.")

    parser.add_argument(
        "--save_precision", "--save-precision",
        dest="save_precision", default="fp32", metavar="PRECISION",
        help=("Output precision. Canonical values: fp32, fp16, bf16, fp8, int8. "
              "Aliases such as full/float32, half/float16, bhalf/bfloat16, "
              "quarter/float8, and i8 are accepted."),
    )
    parser.add_argument(
        "--save-component", "--save_component",
        dest="save_component", action="append", default=[], metavar="COMPONENTS",
        help="Save only the selected component(s). Repeat or use a comma-separated list: unet, vae, clip, clip-l, clip-g, transformer, text, text2, all.",
    )
    parser.add_argument("--seed",   type=int,   help="Random seed for stochastic modes (e.g., DARE)", default=None)
    parser.add_argument("--rebasin",   type=int,   help="ReBasin iterations", default=None)
    parser.add_argument("--vae",    type=str,   help="Path of VAE", default=None, required=False)
    parser.add_argument("--memo",   type=str,   help="Additional info bake in metadata", default=None)
    parser.add_argument("--fine",   type=str,   help="Finetune the given keys on model 0", default=None, required=False)
    parser.add_argument("--fine_sat", type=float, default=1.0,
        help="Direct saturation factor for finetune/tone pass. 1.0=off, 0.75=desaturate 25%%. Works with Anima/AM; also used for VAE conv_out when --vae_sat is 1.0.")
    parser.add_argument("--output",             help="Output file name without extension", default="merged", required=False)
    parser.add_argument("--device", type=str,   help="Device to use, defaults to cpu", default="cpu", required=False)
    parser.add_argument(
        "--cpu-threads", "--cpu_threads", type=int, default=_safe_thread_default(),
        help="Limit PyTorch/BLAS CPU worker threads. Default: CHATTIORI_CPU_THREADS or half the logical CPUs, capped at 8.",
    )
    parser.add_argument(
        "--interop-threads", "--interop_threads", type=int, default=1,
        help="Limit PyTorch inter-op threads. Default: 1.",
    )
    parser.add_argument(
        "--int8-compute-precision", "--int8_compute_precision",
        default=os.environ.get("CHATTIORI_INT8_COMPUTE_DTYPE", "fp16"),
        metavar="PRECISION",
        help="Temporary dtype when loading Chattiori int8 checkpoints: fp16 (default), bf16, or fp32.",
    )
    parser.add_argument("--cfg_sens", type=float, default=1.0,
        help="(SDXL) Post-scale UNet cross-attention (attn2) projections to make CFG more sensitive. 1.0=off. Suggested range: 1.05-1.15")

    parser.add_argument("--cfg_sens_targets", type=str, default="kv,out",
        help="Which attn2 projections to scale: q,k,v,out,kv,qkv,all. Default: kv,out")

    parser.add_argument("--sat_boost", type=float, default=1.0,
        help="(SDXL) Multiply merge strength for saturation-related layers. 1.0=off. Use 2.0 to double.")

    parser.add_argument("--sat_boost_side", choices=["alpha", "beta", "both"], default="alpha",
        help="Apply sat_boost to alpha/beta/both. Default: alpha")

    parser.add_argument("--sat_boost_tags", type=str, default=None,
        help="Comma-separated XL block tags to treat as saturation-related (e.g. IN00,IN01,IN02,IN03,M00). If omitted, heuristic is used.")

    parser.add_argument("--sat_profile", choices=["legacy", "safe_attn2_out"], default="legacy",
        help="How sat_boost is applied. legacy=old behavior. safe_attn2_out=only OUT-block attn2.to_v/to_out + capped delta.")

    parser.add_argument("--sat_delta_cap_pct", type=float, default=0.0,
        help="Cap the per-tensor delta magnitude by percentile (e.g. 99.5). 0=off. Helps prevent geometry break.")

    parser.add_argument("--sat_boost_mix", type=float, default=1.0,
        help="Blend between normal and boosted result on sat targets. 1.0=fully boosted, 0.0=no effect. Suggest 0.3-0.8.")

    parser.add_argument("--boost_clamp", choices=["auto", "clamp01", "none"], default="auto",
        help="Clamp boosted strengths for unstable modes. auto clamps for WS/TRS/ST/TS/DARE/CHAN/FREQ/SPRSE/MD/SIM etc.")

    parser.add_argument("--vae_sat", type=float, default=1.0,
        help="Apply RGB saturation scaling inside VAE output (decoder.conv_out). 1.0=off. >1 more saturation, <1 less. Does not require --vae if checkpoint already contains VAE.")
    return parser
