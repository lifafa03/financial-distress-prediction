"""Read-only access to the frozen research code and artifacts (used only when building the data mart).
Nothing in the research project is written: bytecode writing is disabled before importing src."""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]          # research project root
DASH = Path(__file__).resolve().parents[1]          # dashboard/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PRIMARY_RUN = (ROOT / "results/runs/LATEST_lag1.txt").read_text().strip()
RUN_DIR = ROOT / "results/runs" / PRIMARY_RUN
