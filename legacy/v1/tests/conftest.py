"""The archived v1 stack uses top-level imports rooted at legacy/v1/."""

import sys
from pathlib import Path

V1_ROOT = Path(__file__).resolve().parents[1]
if str(V1_ROOT) not in sys.path:
    sys.path.insert(0, str(V1_ROOT))
