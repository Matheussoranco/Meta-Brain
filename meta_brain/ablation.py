"""Paired graph ablations for the V3 trainable pipeline.

Tests whether the connectome topology carries task-relevant information by
training identical models on the real graph and on null graphs that share the
neuron set, cell types, sensory/motor indices and trainable-parameter count:

- ``type_preserving_shuffle``: rewires post targets by swaps inside
  (pre-type, post-type) blocks, preserving the type-to-type connectivity
  table and per-neuron degrees.
- ``random_sparse_graph``: random wiring with the same number of edges and
  the same multiset of synapse counts.

Each arm trains with the same config and seed through ``run_full_brain``;
the comparison JSON records the real-minus-null gaps. One seed is a smoke
test of the harness, not evidence: conclusions need multiple seeds.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .graph import ConnectomeArrays
from .mario_trainable import (
    FullBrainConfig,
    TrainableBrain,
    atomic_json,
    graph_fingerprint,
    reservoir_weights,
    run_full_brain,
)
from .shuffle import random_sparse_graph, type_preserving_shuffle
from .sparse_ops import SparseStructure

ABLATION_ARMS = ("real", "type_preserving_shuffle", "random_sparse_graph")


def build_arm(graph: ConnectomeArrays, arm: str, seed: int = 0) -> tuple[ConnectomeArrays, dict]:
    """Return the graph for one ablation arm plus accounting info."""
    if arm == "real":
        return graph, {"arm": arm, "edges": graph.e, "note": "unmodified connectome"}
    if arm == "type_preserving_shuffle":
        (pre, post, count), report = type_preserving_shuffle(
            graph.pre, graph.post, graph.count, graph.n, graph.cell_type, seed=seed)
    elif arm == "random_sparse_graph":
        (pre, post, count), report = random_sparse_graph(graph.n, graph.e, graph.count, seed=seed)
    else:
        raise ValueError(f"unknown ablation arm {arm!r}; expected one of {ABLATION_ARMS}")
    arm_graph = graph.replace_edges(pre, post, count)
    return arm_graph, {"arm": arm, "edges": arm_graph.e, "shuffle": asdict(report)}


def trainable_parameter_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def compare_arms(results: dict[str, dict], param_counts: dict[str, int]) -> dict:
    rows, metrics = [], {}
    for arm, result in results.items():
        post, sampled = result["post_eval"], result["post_eval_sampled"]
        tail = [h["mean_max_x"] for h in result["history"][-max(1, len(result["history"]) // 10):]
                if h["mean_max_x"] is not None]
        greedy_x, sampled_x = float(post["max_x_mean"]), float(sampled["max_x_mean"])
        metrics[arm] = {"post_greedy_mean_x": greedy_x, "post_sampled_mean_x": sampled_x}
        rows.append({
            "arm": arm,
            "trainable_parameters": param_counts[arm],
            "edges": result["ablation_info"]["edges"],
            "completed_updates": result["completed_updates"],
            "post_greedy_mean_x": greedy_x,
            "post_greedy_success_rate": post["success_rate"],
            "post_sampled_mean_x": sampled_x,
            "post_sampled_success_rate": sampled["success_rate"],
            "train_final_mean_x": float(np.mean(tail)) if tail else None,
            "claim_status": result["claim_status"],
        })
    summary = {
        "experiment": "Meta-Brain V3 paired graph ablation",
        "arms": rows,
        "trainable_parameters": param_counts,
        "matched_parameters": len(set(param_counts.values())) == 1,
        "single_seed": True,
        "note": ("Same config/seed across arms; null graphs share the neuron set, cell types and "
                 "sensory/motor indices, so trainable-parameter counts match by construction and "
                 "are verified before training starts."),
    }
    real = metrics.get("real")
    if real is not None:
        for arm, metric in metrics.items():
            if arm == "real":
                continue
            for key in ("post_greedy_mean_x", "post_sampled_mean_x"):
                summary[f"real_minus_{arm}_{key}"] = round(real[key] - metric[key], 2)
    return summary


def run_paired_ablation(graph: ConnectomeArrays, cfg: FullBrainConfig, factory: Callable,
                        out_dir: str | Path, arms: Sequence[str] = ABLATION_ARMS,
                        n_actions: int = 3, device: torch.device | str = "cpu",
                        log: Callable[[str], None] = print) -> dict:
    """Train one V3 model per arm and write a comparison JSON.

    Every arm sees the same config, seed, visual sensory indices and motor
    indices; only the wiring differs. Arm artifacts land in ``out_dir/<arm>/``
    and the summary in ``out_dir/ablation_results.json``.
    """
    cfg.validate()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    visual = np.flatnonzero(graph.superclass_mask(("ol_sensory", "olsn")))
    motor = graph.motor_indices()
    if not len(visual):
        raise ValueError("No optic sensory cells found; cannot run the ablation")
    if not len(motor):
        raise ValueError("No motor neurons found; cannot run the ablation")

    results, param_counts = {}, {}
    for arm in arms:
        arm_graph, arm_info = build_arm(graph, arm, seed=cfg.seed)
        weights = reservoir_weights(arm_graph)
        structure = SparseStructure.from_edges(arm_graph.pre, arm_graph.post, arm_graph.n,
                                               device=device, index_dtype=torch.int32)
        torch.manual_seed(cfg.seed)
        model = TrainableBrain(structure, weights, visual, motor, arm_graph.cell_type,
                               n_actions, cfg)
        param_counts[arm] = trainable_parameter_count(model)
        graph_id = f"{graph_fingerprint(arm_graph)}:{arm}"
        log(f"arm {arm}: neurons={arm_graph.n:,} edges={arm_graph.e:,} "
            f"trainable_parameters={param_counts[arm]:,}")
        result = run_full_brain(model, factory, cfg, out / arm, graph_id, log=log)
        result["ablation_arm"] = arm
        result["ablation_info"] = arm_info
        results[arm] = result
        del model, structure, weights, arm_graph
        gc.collect()

    if len(set(param_counts.values())) != 1:
        raise RuntimeError(f"Parameter counts do not match across arms: {param_counts}")
    summary = compare_arms(results, param_counts)
    atomic_json(out / "ablation_results.json", summary)
    return summary
