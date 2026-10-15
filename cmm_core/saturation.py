"""Saturation services."""
from __future__ import annotations

import torch


def _rgb_sat_matrix(s: float, device, dtype):
    s = float(s)
    m = (1.0 - s) / 3.0
    A = torch.tensor([
        [s + m,     m,     m],
        [    m, s + m,     m],
        [    m,     m, s + m],
    ], device=device, dtype=dtype)
    return A


@torch.inference_mode()
def apply_vae_saturation_inplace(sd: dict, vae_key: str, sat: float):
    if abs(float(sat) - 1.0) < 1e-12:
        return sd

    weight_suffixes = (
        "decoder.conv_out.weight",
        "decoder.conv_out.0.weight",
    )
    bias_suffixes = (
        "decoder.conv_out.bias",
        "decoder.conv_out.0.bias",
    )

    w_keys = [k for k in sd.keys() if any(k.endswith(suf) for suf in weight_suffixes)]
    b_keys = [k for k in sd.keys() if any(k.endswith(suf) for suf in bias_suffixes)]

    nW = nB = 0
    for k in w_keys:
        W = sd.get(k, None)
        if not isinstance(W, torch.Tensor) or (not W.is_floating_point()):
            continue
        if W.dim() != 4 or W.shape[0] != 3:  # out_ch must be RGB=3
            continue
        A = _rgb_sat_matrix(sat, W.device, torch.float32)
        W32 = W.detach().to(torch.float32)
        # W' = A @ W   (mix output RGB channels)
        W2 = torch.einsum("ij,jchw->ichw", A, W32)
        sd[k] = W2.to(W.dtype)
        nW += 1

    for k in b_keys:
        b = sd.get(k, None)
        if not isinstance(b, torch.Tensor) or (not b.is_floating_point()):
            continue
        if b.dim() != 1 or b.shape[0] != 3:
            continue
        A = _rgb_sat_matrix(sat, b.device, torch.float32)
        b32 = b.detach().to(torch.float32)
        b2 = torch.einsum("ij,j->i", A, b32)
        sd[k] = b2.to(b.dtype)
        nB += 1

    print(f"[vae_sat] applied sat={sat} to VAE conv_out: weights={nW}, bias={nB}")
    return sd
