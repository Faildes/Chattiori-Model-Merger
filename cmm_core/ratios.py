"""Ratios services."""
from __future__ import annotations

from .block_tables import BLOCKID
from .block_tables import COLS
from .block_tables import COLSXL
from .architecture import _extend_blockids_for_elementals
from .architecture import blocker
from .architecture import extra_tag_for_key
from .cache import _SPLIT
from .cache import weights_presets_list
from typing import List
from typing import Tuple
import numpy as np
import random


def _split(s:str):
    return [t.strip() for t in _SPLIT.split(s) if t.strip()]


def _get_cast(xs, i, cast, default):
    try: return cast(xs[i])
    except (IndexError, ValueError): return default


def wgt(x, dp):
    useblocks = False
    if isinstance(x, (int, float)):return float(x), dp, useblocks
    useblocks = True
    nums, rest = deepblock(x if isinstance(x, list) else [x])
    return (nums[0] if len(nums) == 1 else nums), rest, useblocks


def deepblock(items:List[str])->Tuple[List[float],List[str]]:
    nums:List[float]=[];rest:List[str]=[];stack=list(items)
    while stack:
        s = stack.pop()
        src = weights_presets_list.get(s, s)
        for t in _split(src):
            if t in weights_presets_list: stack.append(t); continue
            try: nums.append(float(t))
            except ValueError: rest.append(t)
    return nums, rest


def rinfo(s:str,seed:int)->str:
    core, _, rest=s.replace(" ", "").partition("[")
    fe = rest[:-1] if rest.endswith("]") else None
    toks = _split(core)
    rmin = _get_cast(toks, 0, float, 0.0)
    rmax = _get_cast(toks, 1, float, 1.0)
    get =  _get_cast(toks, 2, int,  seed)
    return f"({rmin},{rmax},{get},[{fe}])"


def roundeep(term):
    if not term: return None
    out=[]
    for d in term:
        try:
            a, b, c = d.split(":", 2)
            out.append(f"{a}:{b}:{round(float(c), 3)}")
        except ValueError: out.append(d)
    return out


def rand_ratio(s:str):
    core, _, rest = s.partition("[")
    deep = _split(rest[:-1]) if rest.endswith("]") else []
    toks = _split(core.replace(" ",""))
    rmin = _get_cast(toks, 0, float, 0.0)
    rmax = _get_cast(toks, 1, float, 1.0)
    seed = _get_cast(toks, 2, int,   random.randint(1, 4294967295))

    np.random.seed(seed)
    ratios = np.random.uniform(rmin, rmax, 26).tolist()
    deep_res = []

    for d in deep:
        if "PRESET" in d:
            try:
                _, pack = d.split(":",1)
                name, drat_s = pack.split("(")
                base_vals = [float(x) for x in _split(weights_presets_list[name])]
                drat = float(drat_s.rstrip(")"))
                ratios = [r * (1 - drat) + b * drat for r, b in zip(ratios, base_vals)]
            except Exception:
                pass
            continue

        if d.count(":") != 2: continue
        dbs_s, dws, dr_s = d.split(":", 2)
        dbs = dbs_s.split()
        if "(" in dr_s:
            v, drat_s = dr_s.split("(")
            v = float(v)
            drat = float(drat_s.rstrip(")"))
            if dws == "ALL":
                for db in dbs:
                    i = BLOCKID.index(db)
                    ratios[i] = ratios[i] * (1 - drat) + v * drat
            else:
                for db in dbs:
                    cur = ratios[BLOCKID.index(db)]
                    deep_res.append(f"{db}:{dws}:{cur * (1 - drat) + v * drat}")
        else:
            v = float(dr_s)
            if dws == "ALL":
                for db in dbs: ratios[BLOCKID.index(db)] = v
            else:
                for db in dbs: deep_res.append(f"{db}:{dws}:{v}")

    info = rinfo(core, seed)
    ratios, deep_res = wgt(ratios, deep_res)
    return ratios, seed, deep_res, info


def colorcalc(cols, isxl):
    M = COLSXL if isxl else COLS
    return [0.02 * sum(v * cols[i] for i, v in enumerate(col)) for col in zip(*M)]


def fineman(fine, arch):
    if arch.get("FLUX", False):
        mul = {
            "double_block": 1.0 + (fine[0] * 0.01) if len(fine) > 0 else 1.0,
            "img_in":       1.0 + (fine[1] * 0.01) if len(fine) > 1 else 1.0,
            "txt_in":       1.0 + (fine[2] * 0.01) if len(fine) > 2 else 1.0,
            "time":         1.0 + (fine[3] * 0.01) if len(fine) > 3 else 1.0,
            "out":          1.0 + (fine[4] * 0.01) if len(fine) > 4 else 1.0,
        }
        add = (fine[5] * 0.02) if len(fine) > 5 else 0.0
        return {"mul": mul, "add": add}
    
    if isinstance(fine, (list, tuple, np.ndarray)) and len(fine) >= 8:
        return {
            "mode": "image_tone_v2",
            "noise1": float(fine[0]),
            "noise2": float(fine[1]),
            "noise3": float(fine[2]),
            "contrast": float(fine[3]),
            "brightness": float(fine[4]),
            "r": float(fine[5]),
            "g": float(fine[6]),
            "b": float(fine[7]),
            # Optional 9th value: direct saturation factor.
            # 1.0 = off, 0.75 = 25% desaturate, 1.15 = boost.
            "saturation": float(fine[8]) if len(fine) > 8 else 1.0,
        }

    r = [
        1 - fine[0] * 0.01,
        1 + fine[0] * 0.02,
        1 - fine[1] * 0.01,
        1 + fine[1] * 0.02,
        1 - fine[2] * 0.01,
        [fine[3] * 0.02] + colorcalc(fine[4:8], arch.get("XL", False))
        ]
    return r


def weighttoxl(weight):
    return weight[:9] + weight[12:22] +[0]


def parse_ratio(ratios, info, dp):
    if isinstance(ratios, list):
        ratio, *weights = ratios
        rounded = [round(a, 3) for a in weights]
        round_deep = roundeep(dp)
        prefix = f"preset:[{info}]," if info else ""
        info = f"{prefix}{round(ratio,3)},[{rounded},[{round_deep}]]"
    else:
        ratio, weights, info = ratios, [ratios]*34, f"{round(ratios,3)}"
    return weights, ratio, info


def elementals2(
    key: str,
    weight_index: int,
    deep: list[str],
    current_alpha: float,
    *,
    blockids=BLOCKID,
    arch: dict,
) -> float:
    """
    elementals() compatible, but:
      - works even when weight_index < 0 ("Not Merge") if extra_tag_for_key() returns a pseudo tag.
      - appends BOTH (block tag) and (extra tag) to the match key, so deep rules can target:
          CLIP / CLIP-L / CLIP-G / LABEL / TIME / OUT
    """
    if not deep:
        return current_alpha

    block_tag = blockids[weight_index] if (0 <= weight_index < len(blockids)) else ""
    extra_tag = extra_tag_for_key(key, arch=arch)

    # matching string (case-sensitive tags are uppercase; keys are usually lowercase)
    skey = f"{key}|{block_tag}|{extra_tag or ''}"

    blockids_ex = _extend_blockids_for_elementals(list(blockids))

    def _neg(tokens: list[str]):
        return (True, tokens[1:]) if tokens and tokens[0] == "NOT" else (False, tokens)

    for d in deep:
        if d.count(":") != 2:
            continue
        dbs_s, dws_s, dr_s = d.split(":", 2)

        # allow ranges for normal blocks; LABEL/TIME/OUT/CLIP are also accepted
        dbs = blocker(dbs_s, blockids_ex).split()
        dws = dws_s.split()
        dbn, dbs = _neg(dbs)
        dwn, dws = _neg(dws)

        ok = (any(db in skey for db in dbs) ^ dbn)
        if ok:
            ok = (any(dw in skey for dw in dws) ^ dwn)
        if ok:
            current_alpha = float(dr_s)

    return current_alpha
