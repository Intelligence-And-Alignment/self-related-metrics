"""Self-model battery: one protocol across open model size ladders."""
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# SMB_DATA lets git worktrees share one (gitignored) data directory.
DATA = Path(os.environ.get("SMB_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("SMB_RESULTS", ROOT / "results"))
# One local GPU: every HF backend holds this OS-level lock while its model is loaded.
GPU_LOCK = Path(os.environ.get("SMB_GPU_LOCK", Path(tempfile.gettempdir()) / "smbattery_gpu.lock"))
