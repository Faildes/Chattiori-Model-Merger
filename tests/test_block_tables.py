import subprocess
import sys
from pathlib import Path

def test_block_tables_import_without_torch():
    tables=Path(__file__).resolve().parents[1]/'cmm_core/block_tables.py'
    code="""
import importlib.util,sys
spec=importlib.util.spec_from_file_location('tables',sys.argv[1])
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert len(module.BLOCKIDAM28)==30
assert len(module.BLOCKIDAM29)==42
assert module.ANIMA28_TO_40[27]==39
assert 'torch' not in sys.modules
assert 'scipy' not in sys.modules
"""
    subprocess.run([sys.executable,'-c',code,str(tables)],check=True,timeout=15)
