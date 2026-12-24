"""Paired graph ablation CLI: real connectome vs null graphs (matched parameters).

Trains one V3 model per arm with the same config and seed and writes
``ablation_results.json`` with the real-minus-null gaps. Use several seeds
before drawing conclusions; one run only smoke-tests the harness.

Examples:
  python scripts/run_ablation.py --download --updates 300
  python scripts/run_ablation.py --arms real,random_sparse_graph --updates 100
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from meta_brain.ablation import ABLATION_ARMS, run_paired_ablation  # noqa: E402
from meta_brain.colab_mario import fetch_data  # noqa: E402
from meta_brain.graph import load_connectome  # noqa: E402
from meta_brain.mario_trainable import FullBrainConfig  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/connectome")
    parser.add_argument("--out-dir", default="results/ablation")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--hours", type=float, default=1)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--bptt", type=int, default=16)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--arms", default=",".join(ABLATION_ARMS))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--min-neurons", type=int, default=100_000)
    parser.add_argument("--min-edges", type=int, default=5_000_000)
    args = parser.parse_args()

    arms = tuple(arm.strip() for arm in args.arms.split(",") if arm.strip())
    unknown = [arm for arm in arms if arm not in ABLATION_ARMS]
    if unknown:
        parser.error(f"unknown arms {unknown}; expected a subset of {list(ABLATION_ARMS)}")

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu" and args.min_neurons >= 100_000:
        print(
            "WARNING: full-scale ablation on CPU will be extremely slow; "
            "use --device cuda or lower --min-neurons for synthetic data.",
            flush=True,
        )
    if args.download:
        fetch_data(args.data_dir)
    graph = load_connectome(args.data_dir)
    if graph.n < args.min_neurons or graph.e < args.min_edges:
        raise RuntimeError(
            f"Full-scale guard failed: {graph.n:,} neurons and {graph.e:,} edges "
            f"(need {args.min_neurons:,}/{args.min_edges:,}; lower --min-neurons/--min-edges "
            f"for synthetic data)"
        )
    from meta_brain.mario_rl import make_mario_env

    probe, actions = make_mario_env()
    probe.close()
    cfg = FullBrainConfig(updates=args.updates, max_hours=args.hours, n_envs=args.envs, bptt=args.bptt, seed=args.seed)
    summary = run_paired_ablation(
        graph,
        cfg,
        lambda: make_mario_env()[0],
        args.out_dir,
        arms=arms,
        n_actions=len(actions),
        device=device,
        log=print,
    )
    print(
        json.dumps(
            {"matched_parameters": summary["matched_parameters"], "arms": summary["arms"]}, indent=2, default=float
        )
    )


if __name__ == "__main__":
    main()
