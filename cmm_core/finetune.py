"""Finetune services."""
from __future__ import annotations

from .block_tables import FINETUNES
from .architecture import blockfromkey
from .saturation import _rgb_sat_matrix
import torch
import torch.nn.functional as F


def _hp_kernel_inplace(w: torch.Tensor, strength: float) -> torch.Tensor:
    if w.ndim != 4:
        return w
    kh, kw = w.shape[-2], w.shape[-1]
    if kh < 3 or kw < 3:
        return w
    x = w.float()
    C = x.shape[0] * x.shape[1]
    x2 = x.reshape(1, C, kh, kw)
    blur = F.avg_pool2d(x2, kernel_size=3, stride=1, padding=1)
    hp = x2 - blur
    x3 = x2 + (strength * hp)
    return x3.reshape_as(x).to(dtype=w.dtype)


def _detail_kernel_inplace(w: torch.Tensor, strength: float) -> torch.Tensor:
    if w.ndim != 4:
        return w
    kh, kw = w.shape[-2], w.shape[-1]
    if kh < 3 or kw < 3:
        return w

    x = w.float()
    C = x.shape[0] * x.shape[1]
    x2 = x.reshape(1, C, kh, kw)
    blur = F.avg_pool2d(x2, kernel_size=3, stride=1, padding=1)
    hp = x2 - blur

    if strength >= 0:
        y = x2 + strength * hp
    else:
        amt = min(abs(float(strength)), 1.0) * 0.22
        y = torch.lerp(x2, blur, amt)

    return y.reshape_as(x).to(dtype=w.dtype)


def _is_conv_weight(key: str, tens: torch.Tensor) -> bool:
    return tens.ndim == 4 and (key.endswith(".weight") or ".weight" in key)


def _is_bias(key: str, tens: torch.Tensor) -> bool:
    return tens.ndim == 1 and (key.endswith(".bias") or ".bias" in key)


def _is_weight_like(key: str, tens: torch.Tensor) -> bool:
    return tens.ndim >= 2 and (key.endswith(".weight") or ".weight" in key)


def _is_norm_key(key: str) -> bool:
    kl = key.lower()
    if not (key.endswith(".weight") or key.endswith(".bias") or ".weight" in key or ".bias" in key):
        return False
    return ("norm" in kl) or (".ln" in kl) or (".bn" in kl)


def _is_attn1_vout(key: str) -> bool:
    kl = key.lower()
    return (
        "attn1.to_v" in kl or
        "attn1.to_out" in kl or
        "self_attn.v_proj" in kl or
        "self_attn.out_proj" in kl
    )


def _is_resnetish(key: str) -> bool:
    return ("resnets" in key) or ("in_layers" in key) or ("out_layers" in key) or (".conv1." in key) or (".conv2." in key)


def _is_proj_ff(key: str) -> bool:
    return ("proj_in" in key) or ("proj_out" in key) or ("ff.net" in key)


def _is_unet_out(key: str) -> bool:
    kl = key.lower()
    return (
        ("model.diffusion_model.out.0." in kl) or
        ("model.diffusion_model.out.2." in kl) or
        # Anima / DiT-like final RGB head
        ("model.diffusion_model.final_layer." in kl) or
        kl.startswith("final_layer.") or
        kl.startswith("net.final_layer.")
    )


def _is_vae_rgb(key: str) -> bool:
    kl = key.lower()
    return (
        ("first_stage_model.decoder.conv_out." in kl) or
        ("vae.decoder.conv_out." in kl) or
        ("model.vae.decoder.conv_out." in kl) or
        ("model.first_stage_model.decoder.conv_out." in kl)
    )


def _am_block_band(blk: str) -> float:
    """Broad tone weighting for Anima L00-L27 blocks."""
    if not isinstance(blk, str) or not blk.startswith("L"):
        return 0.0
    try:
        n = int(blk[1:])
    except Exception:
        return 0.0
    if 20 <= n <= 27:
        return 1.20
    if 12 <= n <= 19:
        return 1.00
    if 8 <= n <= 11:
        return 0.75
    if 4 <= n <= 7:
        return 0.55
    return 0.35


def _am_saturation_finetune_tensor(key: str, tens: torch.Tensor, blk: str, sat: float):
    """
    Gentle diffusion-side tone correction for Anima.

    Real RGB saturation is handled by VAE conv_out via
    apply_vae_saturation_inplace(). This only damp/boosts AM color/tone
    sensitive transformer tensors so NoIn/merge fine passes have AM coverage.
    """
    if not isinstance(tens, torch.Tensor) or (not tens.is_floating_point()):
        return tens

    band = _am_block_band(blk)
    if band <= 0:
        return tens

    kl = key.lower()
    down = max(0.0, 1.0 - float(sat))
    up = max(0.0, float(sat) - 1.0)
    if down == 0.0 and up == 0.0:
        return tens

    coeff = 0.0
    if ("mlp.layer1" in kl) or ("mlp.layer2" in kl) or ("adaln_modulation_mlp" in kl):
        coeff = 0.10
    elif (("v_proj" in kl) or ("output_proj" in kl)) and (("self_attn" in kl) or ("cross_attn" in kl)):
        coeff = 0.07
    elif ("q_norm" in kl) or ("k_norm" in kl) or ("t_embedding_norm" in kl):
        coeff = 0.04
    elif ("adaln_modulation_self_attn" in kl) or ("adaln_modulation_cross_attn" in kl):
        coeff = 0.035

    if coeff <= 0.0:
        return tens

    scale = 1.0 - (down * coeff * band) + (up * coeff * band)
    scale = max(0.70, min(1.30, scale))
    return (tens.float() * scale).to(dtype=tens.dtype)


def _finetune_inplace(key, tens, fine, arch: dict):
    if fine == "" or fine is None:
        return tens
    
    if isinstance(fine, (list, tuple)) and len(fine) >= 8:
        fine = {
            "mode": "image_tone_v2",
            "noise1": float(fine[0]),
            "noise2": float(fine[1]),
            "noise3": float(fine[2]),
            "contrast": float(fine[3]),
            "brightness": float(fine[4]),
            "r": float(fine[5]),
            "g": float(fine[6]),
            "b": float(fine[7]),
            "saturation": float(fine[8]) if len(fine) > 8 else 1.0,
        }

    if isinstance(fine, dict):
        if fine.get("mode") == "image_tone_v2":
            dn1 = float(fine.get("noise1", 0.0))
            dn2 = float(fine.get("noise2", 0.0))
            dn3 = float(fine.get("noise3", 0.0))
            ct  = float(fine.get("contrast", 0.0))
            br  = float(fine.get("brightness", 0.0))
            rr  = float(fine.get("r", 0.0))
            gg  = float(fine.get("g", 0.0))
            bb  = float(fine.get("b", 0.0))
            sat = float(fine.get("saturation", 1.0))

            # detail / clarity band controls
            dn1_k = dn1 * 0.06
            dn2_k = dn2 * 0.05
            dn3_k = dn3 * 0.04

            # signed tone controls
            soft = max(-ct, 0.0)   # contrast down / black lift up
            hard = max(ct, 0.0)    # contrast up / black deepen

            ct_scale_out   = 1.0 - soft * 0.018 + hard * 0.03
            ct_scale_out08 = 1.0 - soft * 0.015 + hard * 0.025
            bright_add     = br * 0.008
            black_lift     = soft * (4.0 / 255.0) - hard * (3.0 / 255.0)
            gamma_soft     = 1.0 + soft * 0.018 - hard * 0.02

            r_k = 1.0 + rr * 0.05
            g_k = 1.0 + gg * 0.05
            b_k = 1.0 + bb * 0.05

            left, right = blockfromkey(key, arch)
            blk = right

            # --- VAE RGB / small brightness carry / direct saturation ---
            if _is_vae_rgb(key):
                if _is_conv_weight(key, tens) and tens.shape[0] >= 3:
                    w = tens.float()
                    if abs(sat - 1.0) >= 1e-6:
                        A = _rgb_sat_matrix(sat, w.device, torch.float32)
                        w[:3] = torch.einsum("ij,jchw->ichw", A, w[:3])
                    w[0] *= r_k
                    w[1] *= g_k
                    w[2] *= b_k
                    # w *= (1.0 + ct * 0.01)
                    return w.to(dtype=tens.dtype)

                if _is_bias(key, tens) and tens.shape[0] >= 3:
                    b = tens.float()
                    if abs(sat - 1.0) >= 1e-6:
                        A = _rgb_sat_matrix(sat, b.device, torch.float32)
                        b[:3] = torch.einsum("ij,j->i", A, b[:3])
                    base_add = bright_add + black_lift
                    b[0] = b[0] * r_k + base_add
                    b[1] = b[1] * g_k + base_add
                    b[2] = b[2] * b_k + base_add
                    return b.to(dtype=tens.dtype)

                return tens

            # --- Anima diffusion-side saturation/tone support ---
            if arch.get("AM", False) and abs(sat - 1.0) >= 1e-6:
                tuned = _am_saturation_finetune_tensor(key, tens, blk, sat)
                if tuned is not tens:
                    return tuned

            # --- UNet final out: primary global contrast / black point ---
            if _is_unet_out(key):
                if _is_weight_like(key, tens):
                    scale = ct_scale_out * gamma_soft
                    return (tens.float() * scale).to(dtype=tens.dtype)
                if _is_bias(key, tens):
                    # add = bright_add + black_lift + shadow_lift * 0.5
                    # return (tens.float() + add).to(dtype=tens.dtype)
                    return tens

            # --- tone shaping on norm blocks ---
            if _is_norm_key(key) and blk in ("IN00", "OUT00", "OUT01", "OUT02", "OUT08"):
                if key.endswith(".weight") or ".weight" in key:
                    scale = 1.0 - soft * 0.015 + hard * 0.02
                    if blk == "OUT08":
                        scale += (-soft * 0.01 + hard * 0.01)
                    return (tens.float() * scale).to(dtype=tens.dtype)

                if key.endswith(".bias") or ".bias" in key:
                    # add = bright_add * 0.35
                    # add += shadow_lift * (0.35 if blk in ("OUT00", "OUT01", "OUT02") else 0.2)
                    # if blk == "OUT08":
                    #     add += black_lift * 0.5
                    # elif blk == "IN00":
                    #     add += black_lift * 0.2
                    # return (tens.float() + add).to(dtype=tens.dtype)
                    return tens

            # --- OUT08 proj/ff: gamma / black rolloff ---
            if blk == "OUT08" and _is_proj_ff(key) and _is_weight_like(key, tens):
                scale = ct_scale_out08
                return (tens.float() * scale).to(dtype=tens.dtype)

            # --- OUT07/OUT08 attn1 v/out: lighting / perceived contrast ---
            if blk == "OUT07" and hard > 0 and _is_attn1_vout(key) and _is_weight_like(key, tens):
                scale = 1.0 + hard * 0.01
                return (tens.float() * scale).to(dtype=tens.dtype)

            # --- detail / local contrast / clarity ---
            if not _is_conv_weight(key, tens):
                return tens

            if not _is_resnetish(key):
                return tens

            strength = 0.0
            # NOISE1: OUT07-OUT08
            if blk == "OUT08":
                strength = dn1_k
            # NOISE2: OUT05-OUT07
            elif blk in ("OUT05", "OUT06"):
                strength = dn2_k
            # NOISE3: OUT03-OUT05 + IN00
            elif blk in ("OUT03", "OUT04", "IN00"):
                strength = dn3_k

            if strength != 0.0:
                return _detail_kernel_inplace(tens, strength)

            return tens

        mul = fine.get("mul", {}) or {}
        m = 1.0

        if any(s in key for s in ("double_block", "double_blocks", "db.")):
            m *= float(mul.get("double_block", 1.0))
        if any(s in key for s in (".img_in", "image_in", "image_proj")):
            m *= float(mul.get("img_in", 1.0))
        if any(s in key for s in (".txt_in", "context_in", "text_in", "clip_proj")):
            m *= float(mul.get("txt_in", 1.0))
        if any(s in key for s in ("time_in", "time_embed", "timestep", "vector_in")):
            m *= float(mul.get("time", 1.0))
        if any(s in key for s in (".out.", "final_layer", "vector_out")) or key.endswith(".out"):
            m *= float(mul.get("out", 1.0))

        if m != 1.0:
            tens = tens * torch.as_tensor(m, device=tens.device, dtype=tens.dtype)

        add = float(fine.get("add", 0.0) or 0.0)
        if add and (key.endswith(".bias") or ".bias" in key):
            tens = tens + torch.as_tensor(add, device=tens.device, dtype=tens.dtype)

        return tens

    # ---- list mode ----
    if isinstance(fine, list):
        # ===== NEW: 8 sliders for SDXL/SD15 =====
        if len(fine) >= 8:
            dn1, dn2, dn3, ct, br, rr, gg, bb = [float(x) for x in fine[:8]]
            sat = float(fine[8]) if len(fine) > 8 else 1.0
            
            dn1_k = dn1 * 0.12
            dn2_k = dn2 * 0.10
            dn3_k = dn3 * 0.08
            ct_k  = 1.0 + ct * 0.06
            br_k  = br * 0.02
            r_k, g_k, b_k = (1.0 + rr * 0.05, 1.0 + gg * 0.05, 1.0 + bb * 0.05)

            # --- VAE: Brightness / RGB / direct saturation ---
            if _is_vae_rgb(key):
                if _is_conv_weight(key, tens) and tens.shape[0] >= 3:
                    w = tens.float()
                    if abs(sat - 1.0) >= 1e-6:
                        A = _rgb_sat_matrix(sat, w.device, torch.float32)
                        w[:3] = torch.einsum("ij,jchw->ichw", A, w[:3])
                    w[0] *= r_k
                    w[1] *= g_k
                    w[2] *= b_k
                    return w.to(dtype=tens.dtype)
                if _is_bias(key, tens) and tens.shape[0] >= 3:
                    b = tens.float()
                    if abs(sat - 1.0) >= 1e-6:
                        A = _rgb_sat_matrix(sat, b.device, torch.float32)
                        b[:3] = torch.einsum("ij,j->i", A, b[:3])
                    b[0] = b[0] * r_k + br_k
                    b[1] = b[1] * g_k + br_k
                    b[2] = b[2] * b_k + br_k
                    return b.to(dtype=tens.dtype)
                return tens

            # --- Anima diffusion-side saturation/tone support ---
            left, right = blockfromkey(key, arch)
            blk = right
            if arch.get("AM", False) and abs(sat - 1.0) >= 1e-6:
                tuned = _am_saturation_finetune_tensor(key, tens, blk, sat)
                if tuned is not tens:
                    return tuned

            # --- UNet Contrast / Brightness ---
            if _is_unet_out(key):
                if _is_conv_weight(key, tens):
                    return (tens.float() * ct_k).to(dtype=tens.dtype)
                if _is_bias(key, tens):
                    return (tens.float() + br_k).to(dtype=tens.dtype)

            # --- Detail/Noise ---
            left, right = blockfromkey(key, arch)
            blk = right

            if not _is_conv_weight(key, tens):
                return tens

            if not (_is_resnetish(key) or _is_proj_ff(key)):
                return tens

            strength = 0.0
            # DN1: OUT07-OUT08
            if blk in ("OUT07", "OUT08"):
                strength = dn1_k
            # DN2: OUT05-OUT07
            elif blk in ("OUT05", "OUT06", "OUT07"):
                strength = dn2_k
            # DN3: OUT03-OUT05 + IN00
            elif blk in ("OUT03", "OUT04", "OUT05", "IN00"):
                strength = dn3_k

            if strength != 0.0:
                return _hp_kernel_inplace(tens, strength)

            return tens

        # ===== OLD: keep existing behavior (FINETUNES 6 keys) =====
        idx = next((i for i, pat in enumerate(FINETUNES) if pat in key), -1)
        if idx == -1:
            return tens

        if idx < 5:
            return tens * torch.as_tensor(fine[idx], device=tens.device, dtype=tens.dtype)
        else:
            try:
                add = torch.as_tensor(fine[5], device=tens.device, dtype=tens.dtype)
                return tens + add
            except Exception:
                if isinstance(fine[5], (list, tuple)) and len(fine[5]) > 0:
                    add = torch.as_tensor(fine[5][0], device=tens.device, dtype=tens.dtype)
                    return tens + add
                else:
                    add = torch.as_tensor(float(fine[5]) if fine[5] is not None else 0.0,
                                          device=tens.device, dtype=tens.dtype)
                    return tens + add

    return tens


def trim_delta(delta: torch.Tensor, percentile: float = 0.5) -> torch.Tensor:
    if delta.dim() == 4 and min(delta.shape[-2:]) > 2:
        blurred = F.avg_pool2d(delta, kernel_size=3, stride=1, padding=1)
        delta = delta * (1 - percentile) + blurred * percentile
    return delta


def prune_extras_vs_model1(theta_base, theta_ref):
    to_delete = []
    for k in theta_base.keys():
        if ("model" not in k) and ("text_encoders" not in k):
            continue
        if k not in theta_ref:
            to_delete.append(k)

    for k in to_delete:
        del theta_base[k]

    if to_delete:
        print(f"[TF] Pruned {len(to_delete)} keys that were not present in model_1")

    return theta_base
