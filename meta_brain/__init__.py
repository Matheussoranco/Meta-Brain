from importlib import import_module

__version__ = "0.1.0"
__author__ = "Matheus Soranço"

# Lazy re-exports of the active pipeline (V2 frozen readout / V3 trainable
# connectome-constrained PPO). The archived v1 MAML/Reptile/SNN stack lives
# under legacy/v1/ and is deliberately not importable from this package.
_LAZY = {
    # graph loading, auditing and null-model controls
    "ConnectomeArrays": "meta_brain.graph",
    "LoadReport": "meta_brain.graph",
    "load_connectome": "meta_brain.graph",
    "build_connectome": "meta_brain.graph",
    "degree_preserving_shuffle": "meta_brain.shuffle",
    "type_preserving_shuffle": "meta_brain.shuffle",
    "random_sparse_graph": "meta_brain.shuffle",
    # sparse propagation
    "SparseStructure": "meta_brain.sparse_ops",
    "sparse_propagate": "meta_brain.sparse_ops",
    "propagate": "meta_brain.sparse_ops",
    # Mario RL (V2: frozen connectome, trainable readout)
    "make_mario_env": "meta_brain.mario_rl",
    "MarioRunner": "meta_brain.mario_rl",
    "ConnectomeReservoir": "meta_brain.mario_rl",
    "ReadoutPolicy": "meta_brain.mario_rl",
    "run_experiment": "meta_brain.mario_rl",
    # V3: trainable full-connectome recurrent PPO
    "FullBrainConfig": "meta_brain.mario_trainable",
    "TrainableBrain": "meta_brain.mario_trainable",
    "run_full_brain": "meta_brain.mario_trainable",
    "save_checkpoint": "meta_brain.mario_trainable",
    "load_checkpoint": "meta_brain.mario_trainable",
    # paired graph ablations (real vs null graphs, matched parameters)
    "ABLATION_ARMS": "meta_brain.ablation",
    "build_arm": "meta_brain.ablation",
    "run_paired_ablation": "meta_brain.ablation",
    # Colab/self-contained runtime helpers
    "fetch_data": "meta_brain.colab_mario",
    "prepare_brain": "meta_brain.colab_mario",
    "launch": "meta_brain.colab_mario",
}


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'meta_brain' has no attribute {name!r}")
    return getattr(import_module(module), name)


__all__ = list(_LAZY)
