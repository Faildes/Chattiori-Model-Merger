"""Lora spec services."""
from __future__ import annotations

from .cache import normalize_path
import os
import re


def _split_top_level(s: str, sep: str = ",") -> list[str]:
    # split by sep, but ignore seps inside (), [], {}, and quotes
    opens = {"(": ")", "[": "]", "{": "}"}
    stack = []
    out = []
    buf = []
    quote = None
    escape = False
    for ch in s:
        if quote is not None:
            buf.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                quote = None
            continue

        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            continue
        if ch in opens:
            stack.append(opens[ch])
        elif stack and ch == stack[-1]:
            stack.pop()
        elif (ch == sep) and (not stack):
            part = "".join(buf).strip()
            if part:
                out.append(part)
            buf = []
            continue
        buf.append(ch)
    part = "".join(buf).strip()
    if part:
        out.append(part)
    return out


_WINDOWS_DRIVE_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")


_UNC_PATH_RE = re.compile(r"^(?:\\\\|//)[^\\/]+[\\/][^\\/]+")


_LORA_FILE_EXTS = (
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
)


def _strip_outer_quotes(s: str) -> str:
    s = str(s or "").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1].strip()
    return s


def _is_windows_drive_colon(s: str, i: int) -> bool:
    return (
        i == 1
        and len(s) >= 3
        and s[0].isalpha()
        and s[1] == ":"
        and s[2] in ("/", "\\")
    )


def _is_absish_path(path: str) -> bool:
    p = _strip_outer_quotes(path)
    return bool(os.path.isabs(p) or _WINDOWS_DRIVE_PATH_RE.match(p) or _UNC_PATH_RE.match(p))


def _has_lora_file_ext(path: str) -> bool:
    return _strip_outer_quotes(path).lower().endswith(_LORA_FILE_EXTS)


def _resolve_lora_path(path: str, model_path: str) -> str:
    """
    Resolve LoRA path while preserving absolute Windows paths such as X:/... and X:\\...
    even when this script is executed from a non-Windows-compatible pathlib/os.path context.
    """
    p = _strip_outer_quotes(path)
    if _is_absish_path(p):
        return normalize_path(p)
    return normalize_path(os.path.join(model_path, p))


def _top_level_colon_positions(s: str) -> list[int]:
    opens = {"(": ")", "[": "]", "{": "}"}
    stack = []
    positions = []
    quote = None
    escape = False
    for i, ch in enumerate(s):
        if quote is not None:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                quote = None
            continue

        if ch in ("'", '"'):
            quote = ch
            continue
        if ch in opens:
            stack.append(opens[ch])
            continue
        if stack and ch == stack[-1]:
            stack.pop()
            continue
        if ch == ":" and not stack:
            if _is_windows_drive_colon(s, i):
                continue
            positions.append(i)
    return positions


def _candidate_lora_path_exists(path: str, model_path: str | None) -> bool:
    p = _strip_outer_quotes(path)
    candidates = []
    if _is_absish_path(p):
        candidates.append(normalize_path(p))
    elif model_path:
        candidates.append(normalize_path(os.path.join(model_path, p)))
    else:
        candidates.append(normalize_path(p))

    expanded = []
    for c in candidates:
        expanded.append(c)
        if not os.path.splitext(c)[1]:
            expanded.extend(c + ext for ext in _LORA_FILE_EXTS)
    return any(os.path.exists(c) for c in expanded)


def _split_lora_spec(item: str, *, model_path: str | None = None) -> tuple[str, str]:
    """
    Split one LoRA spec into (path, ratio) without confusing:
      - Windows drive prefixes: X:/foo/bar.safetensors
      - Elemental/deep ratio expressions that contain ':'

    Preferred delimiter is the first top-level ':' immediately after a known LoRA
    file extension, e.g. X:/a/b.safetensors:[IN04:attn:0.5].
    If no extension boundary is present, fall back to an existing resolved path,
    then finally to the first non-drive top-level colon for legacy name:ratio.
    """
    s = _strip_outer_quotes(item)
    if not s:
        return "", "1.0"

    positions = _top_level_colon_positions(s)
    if not positions:
        return s.strip(), "1.0"

    # Strongest signal: path with a LoRA/checkpoint extension before delimiter.
    for pos in positions:
        left = s[:pos].strip()
        right = s[pos + 1:].strip()
        if left and right and _has_lora_file_ext(left):
            return _strip_outer_quotes(left), right

    # Next: choose the delimiter where left resolves to an existing file.
    for pos in positions:
        left = s[:pos].strip()
        right = s[pos + 1:].strip()
        if left and right and _candidate_lora_path_exists(left, model_path):
            return _strip_outer_quotes(left), right

    # Legacy fallback: name:ratio.  This intentionally keeps additional ':' in ratio.
    pos = positions[0]
    left = s[:pos].strip()
    right = s[pos + 1:].strip()
    return _strip_outer_quotes(left), (right or "1.0")


def get_loralist(arg: str, model_path: str | None = None):
    parts = _split_top_level(str(arg or ""), ",")
    out = []
    for x in parts:
        p, r = _split_lora_spec(x, model_path=model_path)
        if p:
            out.append([p.strip(), (r or "1.0").strip()])
    return out


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except Exception:
        return False


def _strip_quotes(s: str) -> str:
    s = s.strip()
    if (len(s) >= 2) and ((s[0] == s[-1]) and s[0] in ("'", '"')):
        return s[1:-1].strip()
    return s


def _split_rules(s: str) -> list[str]:
    if not s:
        return []
    buf = s.strip()
    if (buf.startswith("[") and buf.endswith("]")) or (buf.startswith("{") and buf.endswith("}")):
        buf = buf[1:-1].strip()

    parts = _split_top_level(buf, ",")
    if len(parts) == 1:
        parts = []
        for x in re.split(r"[;\n]+", buf):
            x = x.strip()
            if x:
                parts.append(x)

    out = []
    for p in parts:
        p = _strip_quotes(p.strip())
        if p:
            out.append(p)
    return out


def _parse_float_list(s: str) -> list[float]:
    t = s.strip()
    if t.startswith("[") and t.endswith("]"):
        t = t[1:-1].strip()
    if t == "":
        return []
    xs = [x.strip() for x in _split_top_level(t, ",")]
    out = []
    for x in xs:
        x = _strip_quotes(x)
        if x == "":
            continue
        out.append(float(x))
    return out


def _consume_one_bracket_group(s: str, open_ch: str = "[", close_ch: str = "]"):
    if not s.startswith(open_ch):
        return None, s
    depth = 0
    for i, ch in enumerate(s):
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return s[: i + 1], s[i + 1 :].lstrip()
    return None, s


def parse_ratio_spec(ratio_str: str, nblocks: int):
    """
    backward compatible + elementals
      "1.0"                         -> g=1.0, weights=[1.0], deep=[]
      "0.8,0.8,0.8"                 -> g=1.0, weights=[0.8,0.8,0.8], deep=[]
      "[...]"                       -> g=1.0, weights=[...], deep=[]
      "g,[weights]"                 -> g=g, weights=[...], deep=[]
      "g,[[weights],[deep...]]"     -> g=g, weights=[...], deep=[...]
      "[weights][deep...]"          -> g=1.0, weights=[...], deep=[...]
      "{deep...}" / "[deep...]"     -> g=1.0, weights=[1.0], deep=[...]
    """
    s = (ratio_str or "").strip()
    if s == "":
        return 1.0, [1.0], []

    g = 1.0
    parts = _split_top_level(s, ",")
    if len(parts) >= 2 and _is_float(parts[0]) and parts[1].lstrip().startswith(("[", "{")):
        g = float(parts[0])
        rest = s[len(parts[0]):].lstrip()
        if rest.startswith(","):
            rest = rest[1:].lstrip()
    else:
        rest = s

    weights: list[float] = []
    deep: list[str] = []

    if rest.lstrip().startswith("["):
        rest = rest.lstrip()
        g1, tail = _consume_one_bracket_group(rest, "[", "]")
        if g1 is not None:
            tail2 = tail.lstrip()
            g2 = None
            if tail2.startswith("["):
                g2, tail3 = _consume_one_bracket_group(tail2, "[", "]")
            elif tail2.startswith("{"):
                g2, tail3 = _consume_one_bracket_group(tail2, "{", "}")

            inner = g1[1:-1].strip()
            inner_parts = _split_top_level(inner, ",")
            if (len(inner_parts) >= 2) and inner_parts[0].lstrip().startswith("[") and inner_parts[1].lstrip().startswith("["):
                weights = _parse_float_list(inner_parts[0])
                deep = _split_rules(inner_parts[1])
            else:
                try:
                    weights = _parse_float_list(g1)
                    if len(weights) == 0:
                        deep = _split_rules(g1)
                        weights = [1.0]
                except Exception:
                    deep = _split_rules(g1)
                    weights = [1.0]

            if g2 is not None:
                deep2 = _split_rules(g2)
                if deep2:
                    deep.extend(deep2)

            if not weights:
                weights = [1.0]

            return g, weights, deep

    if rest.lstrip().startswith("{") and rest.rstrip().endswith("}"):
        deep = _split_rules(rest)
        return g, [1.0], deep

    try:
        weights = _parse_float_list(rest)
        if not weights:
            weights = [float(rest)]
    except Exception:
        weights = [1.0]

    return g, weights, deep
