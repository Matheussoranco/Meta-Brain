"""Local/remote CLI for the same restartable experiment shipped in the Colab notebook.

Thin wrapper kept for the documented command path; the single source of
truth is the root-level meta_brain_cli.py (the active V3 pipeline).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meta_brain_cli import main  # noqa: E402

if __name__ == "__main__":
    main()
