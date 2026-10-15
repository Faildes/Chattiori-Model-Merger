"""Compatibility facade. Edit implementation in cmm_core; keep this import path stable."""
from __future__ import annotations

from cmm_core.merge_runtime import main
from cmm_core.merge_support import _ALL_COMPONENTS, _COMPONENT_SYNONYMS, _LEGACY_MODE_ALIASES, _apply_clipxor_inplace, _configure_cpu_threads, _parse_save_component_values, _safe_thread_default

if __name__ == "__main__":
    main()
