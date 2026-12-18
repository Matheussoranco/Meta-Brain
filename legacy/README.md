# Legacy code

Archived code kept for history and reproducibility of older results. Nothing here
is installed, linted with the project ruleset, or covered by the main CI test run;
the v1 tests run separately (`pytest legacy/v1/tests`).

## `v1/` — the original MAML/Reptile/SNN stack (2026-09)

This was the project's first pipeline: a differentiable spiking network built from
the MaleCNS connectome, trained with MAML/Reptile/ANIL-style meta-learning
(`metalearning/algorithms.py`), driven by `training/train.py` and exposed through
the old `meta_brain_cli.py`.

It was archived because it never worked as advertised and is not the project's
current identity. The active pipeline is the connectome-constrained recurrent PPO
in `meta_brain/` (V2 frozen readout, V3 trainable). Known defects at archive time:

- `_generate_task_data` in `training/train.py` trained MAML on pure Gaussian noise
  (`torch.randn`), not on any task or connectome signal.
- `_apply_neuromodulation` was an empty `pass`.
- `load_checkpoint` ran before the models were instantiated, silently discarding
  the saved weights. Fixed on archive: the checkpoint now loads after setup
  (`run_full_pipeline(..., checkpoint=...)`).
- `DifferentiableSNN` negated both `default_threshold` and `default_reset` from
  the config, which made reset (+65 mV in the negated convention) exceed the
  threshold (+50 mV): spiking neurons latched at maximum firing. Fixed on archive:
  the negation is gone, so reset sits below threshold.
- `surrogate_spike` returned a plain sigmoid instead of a surrogate gradient.
  Fixed on archive: hard threshold in the forward pass, logistic surrogate
  derivative through straight-through estimation.
- `torch.load` was called without `weights_only=True`. Fixed on archive.

The rest (rate-coded brian2 simulation, neuPrint loading, the Mario gym wrapper in
`environment/`) is likewise archived; the current stack uses `meta_brain/graph.py`
and `meta_brain/mario_rl.py` instead.

## Running the archived code

The v1 stack uses top-level absolute imports rooted at `legacy/v1/`:

```bash
# archived CLI (old MAML/Reptile pipeline)
python legacy/v1/cli.py --help

# archived tests
python -m pytest legacy/v1/tests -q
```

Dependencies beyond the core (`brian2`, `neuprint-python`, `gcsfs`) are not
installed by `pip install -e .`; add them manually only if you need them.
