"""Cache services."""
from __future__ import annotations

from .paths import RESOURCE_ROOT
from pathlib import Path
from tqdm.auto import tqdm
import filelock
import hashlib
import json
import os
import re
import shutil


def normalize_path(path: str) -> str:
    path = os.path.abspath(path)
    if os.name == "nt":
        if not path.startswith("\\\\?\\"):
            path = "\\\\?\\" + path
    return str(Path(path).expanduser().resolve())


def tagdict(presets: str) -> dict:
    """Parse presets text into a dict if value part has exactly 26 items."""
    wdict = {}
    for line in presets.splitlines():
        parts = re.split(r'[:\t]', line, maxsplit=1)
        if len(parts) == 2:
            key, w = parts
            if len(w.split(",")) == 26:
                wdict[key.strip()] = w.strip()
    return wdict


def base_path(path: str=None) -> str:
    if path is None:
        return os.path.dirname(os.path.realpath(str(RESOURCE_ROOT / "Utils.py")))
    return os.path.join(os.path.dirname(os.path.realpath(str(RESOURCE_ROOT / "Utils.py"))), path)


file_path = base_path("mbwpresets.txt")


if not os.path.isfile(file_path):
    shutil.copyfile(base_path("mbwpresets_master.txt"), file_path)


weights_presets_list = tagdict(open(file_path).read())


_SPLIT = re.compile(r"[,\n]+")


def _safe_load_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        return {}


def merge_cache_json(cache_path, model_path):
    model_cache_path = os.path.join(model_path, "cache.json")
    base = _safe_load_json(cache_path if os.path.exists(cache_path) else model_cache_path)
    update = _safe_load_json(model_cache_path) if os.path.exists(model_cache_path) else {}

    if isinstance(base, dict) and isinstance(update, dict):
        base.update(update)
    elif isinstance(base, list) and isinstance(update, list):
        base.extend(update)

    with filelock.FileLock(f"{cache_path}.lock"):
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(base, f, ensure_ascii=False, indent=2)


def dump_cache(cache_data, cache_path=None):
    with filelock.FileLock(f"{cache_path}.lock"):
        with open(cache_path, "w", encoding="utf8") as f:
            json.dump(cache_data or {}, f, indent=4)


def cache(subsection, cache_data, cache_path=None):
    if cache_data is None:
        with filelock.FileLock(f"{cache_path}.lock"):
            cache_data = _safe_load_json(cache_path)
    if subsection not in cache_data or not isinstance(cache_data.get(subsection), dict):
        cache_data[subsection] = {}
        dump_cache(cache_data, cache_path)
    return cache_data


def model_hash(filename: str) -> str:
    try:
        with open(filename, "rb") as f:
            f.seek(0x100000)
            return hashlib.sha256(f.read(0x10000)).hexdigest()[:8]
    except FileNotFoundError:
        return "NOFILE"


def sha256_from_cache(filename: str, title: str, cache_data, cache_path=None):
    cache_data = cache("hashes", cache_data, cache_path)
    hsect = cache_data.get("hashes", {})
    h = hsect.get(title)
    if not h:
        return None, None, cache_data

    cur_mtime = os.path.getmtime(filename) if os.path.exists(filename) else None
    if h.get("mtime") != cur_mtime:
        return None, None, cache_data

    return h.get("sha256"), h.get("model_hash"), cache_data


def calculate_sha256(filename: str, chunk_size: int = 8 * 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with open(filename, "rb") as f:
        for chunk in tqdm(iter(lambda: f.read(chunk_size), b""), desc="Hashing", unit="MB", unit_scale=chunk_size / (1024 * 1024)):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256(filename: str, title: str, cache_path: str | None) -> str:
    cache_data = cache("hashes", None, cache_path)
    s256_cached, _, cache_data = sha256_from_cache(filename, title, cache_data)
    if s256_cached:
        return s256_cached

    print(f"Calculating sha256 for {filename}: ", end="")
    sha_val = calculate_sha256(filename)
    mhash = model_hash(filename)
    print(sha_val)

    cache_data["hashes"][title] = {
        "mtime": os.path.getmtime(filename) if os.path.exists(filename) else None,
        "sha256": sha_val,
        "model_hash": mhash,
    }
    dump_cache(cache_data, cache_path)
    return sha_val


def read_metadata_from_safetensors(filename):
    with open(filename, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        start = f.read(2)
        assert size > 2 and start in (b'{"', b"{'"), f"{filename} is not a safetensors file"
        meta = json.loads(start + f.read(size - 2))

    res = {}
    for k, v in meta.get("__metadata__", {}).items():
        if isinstance(v, str) and v.startswith("{"):
            try: v = json.loads(v)
            except: pass
        res[k] = v
    return res
