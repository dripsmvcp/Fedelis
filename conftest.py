import sys
from pathlib import Path

# The repo layout is flat (docs/DESIGN.md): `spec`, `score`, `gen` are top-level
# packages and are importable only if the repo root is on sys.path. pytest's
# rootdir insertion depends on the import mode, so state it rather than rely on it.
_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
