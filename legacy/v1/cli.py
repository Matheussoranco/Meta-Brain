#!/usr/bin/env python3
"""Archived v1 entry point (MAML/Reptile on a differentiable connectome SNN).

This is the pipeline the old root-level meta_brain_cli.py used to expose. It is
kept for history only; see ../../README.md for the active pipeline.

Usage from the repository root:
    python legacy/v1/cli.py --help
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from training.train import main  # noqa: E402  (path bootstrap must run first)

if __name__ == "__main__":
    main()
