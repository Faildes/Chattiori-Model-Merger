"""Tensor math services."""
from __future__ import annotations

from tqdm.auto import tqdm
import torch


def diff_inplace(dst, src, func, desc):
    for k in tqdm(dst.keys(), desc=desc, total=len(dst)):
        if ("model" not in k) and ("text_encoders" not in k):
            continue
        v2 = src.get(k)
        if v2 is None:
            dst[k] = torch.zeros_like(dst[k])
        else:
            dst[k] = func(dst[k], v2)
