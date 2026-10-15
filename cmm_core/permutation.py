"""Permutation services."""
from __future__ import annotations

from .cache import base_path
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
from tqdm.auto import tqdm
from typing import NamedTuple
import json
import random
import torch


class PermutationSpec(NamedTuple):
    perm_to_axes: dict   # {perm_name: [(weight_key, axis), ...]}
    axes_to_perm: dict   # {weight_key: (perm_for_axis0, perm_for_axis1, ...)}


def permutation_spec_from_axes_to_perm(axes_to_perm: dict) -> PermutationSpec:
    perm_to_axes = defaultdict(list)
    for wk, axis_perms in axes_to_perm.items():
        for axis, perm in enumerate(axis_perms):
            if perm is not None:
                perm_to_axes[perm].append((wk, axis))
    return PermutationSpec(perm_to_axes=dict(perm_to_axes), axes_to_perm=axes_to_perm)


def unet_permutation_spec(isxl: bool) -> PermutationSpec:
    def conv(name: str, p_in, p_out):
        # weight: (out, in), bias: (out,)
        return {
            f"{name}.weight": (p_out, p_in),
            f"{name}.bias":   (p_out,),
        }

    def norm(name: str, p):
        # weight/bias: (p,)
        return {
            f"{name}.weight": (p,),
            f"{name}.bias":   (p,),
        }

    def dense(name: str, p_in, p_out, bias: bool = True):
        d = {f"{name}.weight": (p_out, p_in)}
        if bias:
            d[f"{name}.bias"] = (p_out,)
        return d

    def easyblock(name: str, p_in, p_out):
        p_inner  = f"P_{name}_inner"
        p_inner2 = f"P_{name}_inner2"
        p_inner3 = f"P_{name}_inner3"
        p_inner4 = f"P_{name}_inner4"
        return {
            **norm(f"{name}.in_layers.0", p_in),
            **conv(f"{name}.in_layers.2", p_in, p_inner),
            **dense(f"{name}.emb_layers.1", p_inner2, p_inner3, bias=True),
            **norm(f"{name}.out_layers.0", p_inner4),
            **conv(f"{name}.out_layers.3", p_inner4, p_out),
        }

    filename = "sdxl_perm.json" if isxl else "sd_perm.json"
    with open(base_path(filename), "r", encoding="utf-8") as f:
        spec = json.load(f)

    axes_to_perm = {}
    def bg(idx: int):
        return None if idx < 0 else f"P_bg{idx}"

    for key, value in spec.items():
        if "skip" in value:
            axes_to_perm[key] = (None, None, None, None)
            continue

        if "conv" in value:
            i = int(value["conv"])
            axes_to_perm.update(conv(key, bg(i), f"P_bg{i + 1}"))
        elif "norm" in value:
            i = int(value["norm"])
            axes_to_perm.update(norm(key, bg(i)))
        elif "dense" in value:
            i = int(value["dense"])
            axes_to_perm.update(
                dense(key, bg(i), f"P_bg{i + 1}", bool(value.get("bias", True)))
            )
        elif "eb" in value:
            i = int(value["eb"])
            axes_to_perm.update(easyblock(key, bg(i), f"P_bg{i + 1}"))
            
    return permutation_spec_from_axes_to_perm(axes_to_perm)


def get_permuted_param(ps: PermutationSpec, perm, k: str, params, except_axis=None):
    w = params[k]

    for axis, p in enumerate(ps.axes_to_perm.get(k, [])):
        if axis == except_axis:
            continue

        if not p:
            continue
        
        if p not in perm:
            idx = torch.arange(w.shape[axis], device=w.device)
            perm[p] = idx
        else:
            idx = perm[p].to(w.device).long()

        axis_dim = w.shape[axis]

        if (
            idx.numel() != axis_dim
            or idx.min().item() < 0
            or idx.max().item() >= axis_dim
        ):
            idx = torch.arange(axis_dim, device=w.device)
            perm[p] = idx

        w = torch.index_select(w, axis, idx)

    return w


def apply_permutation(ps: PermutationSpec, perm: dict, params: dict) -> dict:
    return {k: get_permuted_param(ps, perm, k, params) for k in params}


def inner_matching(
    n: int,
    ps: PermutationSpec,
    p: str,
    params_a: dict,
    params_b: dict,
    usefp16: bool,
    progress: bool,
    number: int,
    linear_sum: float,
    perm: dict,
    device,
):
    dtype = torch.float16 if usefp16 else torch.float32
    A = torch.zeros((n, n), dtype=dtype, device=device)

    for wk, axis in ps.perm_to_axes.get(p, []):
        if wk not in params_a or wk not in params_b:
            continue

        w_a = params_a[wk]
        w_b = get_permuted_param(ps, perm, wk, params_b, except_axis=axis)

        w_a = torch.moveaxis(w_a, axis, 0).reshape(n, -1).to(device)
        w_b = torch.moveaxis(w_b, axis, 0).reshape(n, -1).T.to(device)

        if usefp16:
            w_a = w_a.half()
            w_b = w_b.half()

        try:
            A = A + (w_a @ w_b)
        except RuntimeError:
            A = A + (torch.dequantize(w_a) @ torch.dequantize(w_b))

    # Hungarian
    A_cpu = A.detach().cpu()
    ri, ci = linear_sum_assignment(A_cpu.numpy(), maximize=True)
    ri = torch.as_tensor(ri)
    ci = torch.as_tensor(ci)

    assert torch.equal(ri, torch.arange(len(ri))), "Unexpected row indices"

    eye = torch.eye(n, device=device)
    A_flat = A.flatten().float()

    oldL = torch.vdot(A_flat, eye[perm[p].long()].flatten())
    newL = torch.vdot(A_flat, eye[ci.long(), :].flatten())

    if usefp16:
        oldL = oldL.half()
        newL = newL.half()

    if (newL - oldL) != 0:
        linear_sum += float(abs(newL - oldL))
        number += 1

    improved = bool(newL > oldL + 1e-12)
    progress = progress or improved

    perm[p] = ci.to(device).float()

    return linear_sum, number, perm, progress


def weight_matching(
    ps: PermutationSpec,
    params_a: dict,
    params_b: dict,
    max_iter: int = 1,
    init_perm: dict | None = None,
    usefp16: bool = False,
    device: str | torch.device = "cpu",
    groups: list[str] | None = None,
):
    perm_sizes = {
        p: params_a[axes[0][0]].shape[axes[0][1]]
        for p, axes in ps.perm_to_axes.items()
        if axes and axes[0][0] in params_a
    }

    if init_perm is None:
        perm = {p: torch.arange(n, device=device) for p, n in perm_sizes.items()}
    else:
        perm = {p: v.to(device).long() for p, v in init_perm.items()}
    for p, axes in ps.perm_to_axes.items():
        if not axes:
            continue

        size = None
        for tensor_name, axis in axes:
            t = params_a.get(tensor_name)
            if t is None:
                t = params_b.get(tensor_name)
            if t is not None:
                size = t.shape[axis]
                break

        if size is not None:
            perm_sizes[p] = size

    if init_perm is None:
        perm = {
            p: torch.arange(n, device=device).float()
            for p, n in perm_sizes.items()
        }
    else:
        perm = {p: v.to(device).float() for p, v in init_perm.items()}

    special_layers = ["P_bg324"]
    target_groups = groups if groups is not None else special_layers
    target_groups = [g for g in target_groups if g in perm_sizes]

    linear_sum: float = 0.0
    number: int = 0

    if not target_groups or max_iter <= 0:
        return perm, 0.0

    for _ in tqdm(range(max_iter), desc="Weight matching"):
        random.shuffle(target_groups)
        progress = False

        for p in target_groups:
            n = perm_sizes[p]
            linear_sum, number, perm, progress = inner_matching(
                n,
                ps,
                p,
                params_a,
                params_b,
                usefp16,
                progress,
                number,
                linear_sum,
                perm,
                device,
            )

        if not progress:
            break

    average = float(linear_sum) / float(number) if number > 0 else 0.0
    return perm, average
