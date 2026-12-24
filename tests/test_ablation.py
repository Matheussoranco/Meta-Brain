import json

import numpy as np
import pytest
import torch
from test_colab_notebook import write_small_release
from test_mario_rl import FakeMario

from meta_brain.ablation import ABLATION_ARMS, build_arm, run_paired_ablation
from meta_brain.graph import load_connectome
from meta_brain.mario_trainable import (
    FullBrainConfig,
    TrainableBrain,
    reservoir_weights,
)
from meta_brain.sparse_ops import SparseStructure


@pytest.fixture(scope="module")
def small_release(tmp_path_factory):
    data = tmp_path_factory.mktemp("ablation_data")
    write_small_release(data)
    return load_connectome(data, verbose=False)


def tiny_cfg(**overrides):
    return FullBrainConfig(
        n_envs=2,
        rollout=8,
        bptt=4,
        micro_steps=2,
        epochs=2,
        updates=1,
        max_hours=0,
        max_steps=12,
        noop_max=0,
        eval_every=1,
        checkpoint_every=1,
        validation_episodes=1,
        final_episodes=1,
        latent=8,
        hidden=16,
        **overrides,
    )


def test_null_arms_keep_neuron_set_and_match_parameter_counts(small_release):
    graph = small_release
    cfg = tiny_cfg()
    visual = np.flatnonzero(graph.superclass_mask(("ol_sensory", "olsn")))
    motor = graph.motor_indices()
    assert len(visual) and len(motor)
    counts = {}
    for arm in ABLATION_ARMS:
        arm_graph, info = build_arm(graph, arm, seed=cfg.seed)
        assert arm_graph.n == graph.n
        assert arm_graph.cell_type.tolist() == graph.cell_type.tolist()
        assert info["edges"] > 0
        torch.manual_seed(cfg.seed)
        structure = SparseStructure.from_edges(arm_graph.pre, arm_graph.post, arm_graph.n)
        model = TrainableBrain(structure, reservoir_weights(arm_graph), visual, motor, arm_graph.cell_type, 3, cfg)
        counts[arm] = sum(p.numel() for p in model.parameters())
    assert len(set(counts.values())) == 1, counts


def test_null_arms_change_the_wiring(small_release):
    graph = small_release
    for arm in ("type_preserving_shuffle", "random_sparse_graph"):
        arm_graph, _ = build_arm(graph, arm, seed=11)
        assert not (np.array_equal(arm_graph.pre, graph.pre) and np.array_equal(arm_graph.post, graph.post)), arm


def test_unknown_arm_rejected(small_release):
    with pytest.raises(ValueError, match="unknown ablation arm"):
        build_arm(small_release, "degree_preserving_shuffle", seed=0)


def test_paired_ablation_runs_end_to_end(small_release, tmp_path):
    cfg = tiny_cfg()
    out = tmp_path / "ablation"
    summary = run_paired_ablation(
        small_release,
        cfg,
        lambda: FakeMario(wall=10_000, die_at=60),
        out,
        n_actions=3,
        device="cpu",
        log=lambda _: None,
    )
    assert summary["matched_parameters"]
    assert len(set(summary["trainable_parameters"].values())) == 1
    assert [row["arm"] for row in summary["arms"]] == list(ABLATION_ARMS)
    for arm in ABLATION_ARMS:
        assert (out / arm / "results.json").exists()
        assert (out / arm / "latest.pt").exists()
    data = json.loads((out / "ablation_results.json").read_text(encoding="utf-8"))
    assert data == summary
    assert "real_minus_type_preserving_shuffle_post_greedy_mean_x" in data
    assert "real_minus_random_sparse_graph_post_sampled_mean_x" in data
