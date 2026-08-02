"""Load configs/default.json, log seeds/hparams, run synthetic smoke demo."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protoir import run_smoke_demo  # noqa: E402


if __name__ == "__main__":
    run_smoke_demo()
