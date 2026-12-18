#!/usr/bin/env python3
"""Meta-Brain CLI: trainable full-connectome Mario PPO (V3).

This is the active pipeline: a connectome-constrained recurrent policy
trained with PPO, as described in README.md and the Colab guide. The
archived v1 MAML/Reptile/SNN stack lives under legacy/v1/ (see
legacy/README.md); it is not reachable from this CLI.

Examples:
  python meta_brain_cli.py --help
  python meta_brain_cli.py --download --updates 10000 --hours 3
  python meta_brain_cli.py --vision zero --seed 7 --out-dir results/blind
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from meta_brain.colab_mario import fetch_data, launch  # noqa: E402
from meta_brain.mario_trainable import FullBrainConfig  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/connectome")
    parser.add_argument("--out-dir", default="results/full_brain_mario_v3/real_seed123")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--updates", type=int, default=10_000)
    parser.add_argument("--hours", type=float, default=3)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--bptt", type=int, default=16)
    parser.add_argument("--vision", choices=("real", "zero", "clock"), default="real")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="cuda by default; cpu is only for debugging small graphs")
    args = parser.parse_args()
    if args.download:
        fetch_data(args.data_dir)
    cfg = FullBrainConfig(updates=args.updates, max_hours=args.hours, n_envs=args.envs,
                          bptt=args.bptt, vision=args.vision, seed=args.seed)
    results = launch(args.data_dir, str(Path(args.data_dir) / "cache"), args.out_dir, cfg,
                     device=args.device)
    print(results["claim_status"])


if __name__ == "__main__":
    main()
