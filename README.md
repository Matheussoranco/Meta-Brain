# Meta-Brain

## What this project is

**Meta-Brain trains policies constrained by a biological connectome. It is not a meta-learning project and not a spiking-network simulator.** The active pipeline maps Mario frames onto neurons of the *Drosophila* male CNS connectome, propagates activity through the fixed signed wiring, and trains everything downstream of the synapses — visual encoder, per-cell-type recurrent gains, motor heads — with PPO (V2 trains only the readout; V3 trains the encoder, dynamics parameters and heads). The name is historical: the original v1 ambition (MAML/Reptile meta-learning on a differentiable SNN) never trained on task data and is archived under [`legacy/v1/`](legacy/README.md). Whether the project should be renamed to match what the code does is an open decision for the maintainer.

## Start here: trainable full-connectome Mario on Colab Pro (V3)

Upload **[`notebooks/colab_full_brain_mario_v3.ipynb`](notebooks/colab_full_brain_mario_v3.ipynb)** to [Google Colab](https://colab.research.google.com/), select a GPU runtime (high RAM if available), and run its cells in order. It is self-contained and does not require a repository clone or a local GPU. Authorize Google Drive to preserve data, graph cache, checkpoints and results between sessions.

V3 addresses the frozen-learning bottleneck in V2: PPO now trains a small CNN visual encoder, recurrent/input gains, biases and decay constants shared by cell type, and nonlinear motor policy/value heads. The signed connectome edges remain fixed. Every action is decoded from motor neurons after full-graph propagation; there is no image-to-policy bypass. This is trainable connectome-constrained dynamics, **not** independent training of every synapse or MAML.

- Full `Traced` graph, with a guard of at least 100,000 neurons and 5 million edges; visual input is restricted to optic sensory cells.
- Recurrent PPO differentiates through contiguous sequences with bounded BPTT, rather than reusing frozen motor features.
- A real full-graph forward/backward/Adam preflight measures GPU memory and verifies visual gradients. On a new run, it reduces batch size/BPTT on CUDA OOM without shrinking the graph.
- `latest.pt` saves weights, optimizer, RNG state, configuration, history and update count every 10 updates; `best.pt` uses fixed validation starts. Restarting the notebook resumes training with fresh emulator episodes. Graph and configuration checks prevent loading incompatible checkpoints.
- Default target: 10,000 updates; session training budget: 3 hours, then independent final evaluation. Data preparation/evaluation take additional time. Re-running extends toward the target; increase it to continue beyond that target.
- Before/after validation uses matched seeds; final deterministic and sampled evaluations use separate seeds. Finite no-op offsets can overlap: this tests the same stage, not held-out-level generalization. Both success rates and all episode outcomes are reported. A best-episode video is not a success-rate estimate.
- `real`, `zero`, and `clock` are independent training conditions in separate folders. Use matching seeds, batch sizes and completed update counts for comparisons. No claim about connectome advantage is made from one run.
- Emulator pins: `gym-super-mario-bros==9.1.0`, `nes-py==9.0.1`, Gymnasium 1.x. Keep Colab's CUDA PyTorch and NumPy; do not install the complete local requirements over Colab's preinstalled stack.

**Validation boundary:** V3 is covered by software tests, notebook execution on a small synthetic graph, and a short real-NES train/resume/video smoke test. Full MaleCNS CUDA training and reliable World 1-1 completion must still be measured on Colab. No winning checkpoint is bundled.

See the [Portuguese Colab guide](docs/COLAB_MARIO_V3.md). To regenerate the notebook after editing the package:

```bash
python scripts/build_colab_mario_v3_notebook.py
```

The same experiment has a remote/local CUDA CLI:

```bash
python meta_brain_cli.py --download --updates 10000 --hours 3
```

## V2 background and historical results

## Full-connectome-inspired reinforcement learning with the *Drosophila melanogaster* connectome

Meta-Brain is an experimental framework for using the male *Drosophila melanogaster* central nervous system connectome as a sparse recurrent computational substrate for embodied learning.

The project maps visual game observations into sensory neurons, propagates activity through a connectome-derived network, and decodes motor activity into discrete actions. The current demonstration uses Super Mario Bros. and reinforcement learning.

This project does not claim to reproduce the human brain, consciousness, or general intelligence. It tests a narrower and measurable question:

> Can a digitally instantiated biological connectome support task-specific adaptive behavior?

## Current status

The project has two experimental tracks:

1. **Corridor control**
   - Sensorimotor connectome subgraph.
   - 40,000 neurons.
   - 1,199,959 synaptic edges.
   - Closed-loop reinforcement learning.
   - Reward improved from `-2.08` before training to `7.13` after training.
   - Post-training success rate: `25%`.

2. **Full-connectome Mario control**
   - MaleCNS metadata loaded with `211,577` neurons.
   - Full-scale sparse recurrent execution on CUDA.
   - Visual input from game frames.
   - Motor readout trained with reinforcement learning (PPO since the October 2026 rework).
   - Some training episodes reached approximately `x=1,800` in World 1-1.
   - Final deterministic evaluation reached approximately `x=314` on average.
   - Final evaluation did not yet reach the flag: `success_rate=0`, `flag_get=false`, and all five evaluation episodes ended in death.

The Mario result should therefore be described as successful partial behavioral learning, not yet as robust level completion.

> **These Mario numbers need to be regenerated.** They cannot be reproduced from the repository: the artifacts below were never committed, and the notebook as previously committed did not match the real MaleCNS v1.0 files. It looked for the wrong edge columns, ignored the neurotransmitter table (so every synapse was excitatory), and did not filter `Traced` bodies (211,577 annotated bodies instead of 165,122). The notebook and `scripts/full_brain_mario_v2.py` now use the `meta_brain.graph` loader. Rerun the notebook before citing any Mario result.

## Demonstration artifacts

A run of the notebook produces the following artifacts (copy them into `assets/` to publish them; none are committed yet):

- `assets/full_brain_mario_v2_pre.mp4`
- `assets/full_brain_mario_v2_post.mp4`
- `assets/full_brain_mario_v2_curves.png`
- `assets/full_brain_mario_v2_training.csv`
- `assets/full_brain_mario_v2_results.json`
- `assets/full_brain_mario_v2_readout.pt`
- [Self-contained Colab notebook](notebooks/colab_full_brain_mario_v2.ipynb)

The videos show the best recorded evaluation episode, selected by:

1. successful completion without death;
2. greatest horizontal progress;
3. highest reward.

## System architecture

```text
+---------------------------+
| Super Mario Bros.         |
| RGB game frames           |
+-------------+-------------+
              |
              v
+---------------------------+
| Visual encoding           |
| 32x32 grayscale playfield |
| + frame difference        |
| 2048-dimensional code     |
+-------------+-------------+
              |
              v
+---------------------------+
| Connectome input mapping  |
| Fixed projection into     |
| identified sensory cells |
+-------------+-------------+
              |
              v
+---------------------------+
| Sparse recurrent brain    |
| Connectome-derived graph  |
| Leaky nonlinear dynamics  |
| CUDA sparse propagation   |
+-------------+-------------+
              |
              v
+---------------------------+
| Motor readout             |
| Descending / motor cells  |
| Trainable policy + value  |
+-------------+-------------+
              |
              v
+---------------------------+
| Discrete Mario actions    |
| RIGHT_ONLY action space   |
+---------------------------+
```

## Connectome representation

The MaleCNS data is represented as:

- neuron metadata;
- presynaptic neuron indices;
- postsynaptic neuron indices;
- weighted synaptic connections;
- sensory neuron index set;
- motor neuron index set.

The model keeps the connectome sparse. It does not create a dense matrix with shape `N x N`.

For each decision step:

```text
sensory drive -> sparse recurrent propagation -> motor activity -> action logits
```

Synaptic weights are log-transformed and normalized by incoming connection energy to keep the full graph numerically stable.

The connectome structure and sensory projection are frozen during the Mario experiment. The trainable component is the motor readout.

## Learning procedure

The Mario experiment trains the motor readout with PPO (`meta_brain/mario_rl.py`).

1. Eight emulators run in lockstep. Each agent step repeats the chosen action for 4 NES frames, so jumps can be held.
2. Every step, the current frame (32x32 grayscale playfield) and its frame difference drive the sensory neurons through a fixed random projection. The connectome dynamics then advance 2 micro-steps, with recurrent gain 0.5.

   The gain was 1.6 until October 2026. At that value, linear probes (`meta_brain/mario_probe.py`) showed the network saturating: up to 45% of central-brain units had |state| > 0.9. The screen was no longer decodable past the first optic-lobe synapse, and a blind "clock" input trained as well as the real screen. At gain 0.5 the Goomba distance is decodable from the motor neurons with R² 0.91 using the real screen, against 0.78 for the blind clock.
3. Motor-neuron activity is standardized with statistics from a random-action warm-up. Linear policy and value heads read it.
4. After 128 steps per emulator, PPO (GAE, clipped ratio, entropy bonus) updates the two heads. Because the reservoir is frozen, the stored features are reused across epochs.
5. An episode ends when Mario dies, reaches the flag, or makes no progress for 60 agent steps. Random no-op starts make episodes differ.
6. Evaluation runs 10 greedy episodes before and after training. Videos of the best ones are encoded as H.264.

The first full run with the previous setup did not learn: the reward curve was flat and post-training evaluation died at the first Goomba. That setup changed the action every frame and used one-episode REINFORCE without a baseline, and its `mp4v` videos did not play in browsers.

The current experiment is therefore best described as:

> Frozen connectome reservoir + trainable motor readout + visual reinforcement learning.

It is not a meta-learning experiment. The original MAML/Reptile/SNN components are archived under `legacy/v1/` (they never trained on task data); the Mario result is driven by reinforcement learning of the readout only.

## Reproducing the self-contained Colab experiment

Open:

```text
notebooks/colab_full_brain_mario_v2.ipynb
```

The notebook:

1. Installs the required packages.
2. Downloads the MaleCNS v1.0 files.
3. Verifies the loaded graph scale.
4. Loads the full sparse network.
5. Creates the Gym-style Mario environment.
6. Runs pre-training evaluation.
7. Trains the motor readout with reinforcement learning.
8. Runs post-training evaluation.
9. Generates videos, plots, CSV metrics, JSON results and a checkpoint.

The experiment requires:

- CUDA-enabled GPU;
- sufficient GPU memory;
- MaleCNS v1.0 data;
- `gym-super-mario-bros`;
- the required game ROM/environment assets;
- several gigabytes of storage for the connectome files.

## Installation

Python 3.13 or newer is required: the pinned Mario emulator packages do not
install on older versions.

```bash
git clone https://github.com/Matheussoranco/Meta-Brain.git
cd Meta-Brain

python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install the package (dependencies and extras are declared in `pyproject.toml`):

```bash
pip install -e ".[dev]"
```

The core dependencies already include the full experiment stack (torch, the
MaleCNS data readers and the pinned Mario emulator). Extras: `dev` adds
pytest/ruff/ipython, `video` adds the OpenCV `save_video` fallback for hosts
without ffmpeg, `notebooks` adds Jupyter for running the Colab notebooks
locally. The CLI trains the active V3 pipeline (connectome-constrained
recurrent PPO):

```bash
python meta_brain_cli.py --help
```

The archived v1 MAML/Reptile/SNN stack lives under `legacy/v1/`
(`python legacy/v1/cli.py --help`); see [`legacy/README.md`](legacy/README.md).

## Project structure

```text
Meta-Brain/
├── meta_brain/               # installed package
│   ├── graph.py              # MaleCNS loader, audit report, cache
│   ├── shuffle.py            # null-model controls (degree/type-preserving, random sparse)
│   ├── sparse_ops.py         # sparse propagation with a custom backward
│   ├── mario_rl.py           # V2: frozen connectome + trainable readout
│   ├── mario_trainable.py    # V3: trainable full-connectome recurrent PPO
│   ├── ablation.py           # paired real-vs-null graph ablation
│   ├── colab_mario.py        # self-contained Colab runtime
│   └── mario_probe.py        # linear-probe diagnostics
├── meta_brain_cli.py         # CLI: V3 training (see --help)
├── legacy/
│   ├── README.md             # what is archived and why
│   └── v1/                   # archived MAML/Reptile/SNN stack (own CLI + tests)
├── notebooks/                # generated, self-contained Colab notebooks
├── scripts/
│   ├── download_data.py
│   ├── run_ablation.py       # paired ablation CLI
│   ├── full_brain_mario_v2.py
│   └── build_colab_*.py      # notebook generators
├── data/connectome/
├── tests/                    # main suite (legacy tests: legacy/v1/tests)
├── pyproject.toml            # metadata, dependencies, extras, ruff/pytest config
└── README.md
```

## Connectome-constrained training infrastructure

Groundwork for training cell-type parameters through the full connectome:

- `meta_brain/graph.py`: vectorized MaleCNS v1.0 loader for the three flat-connectome files. It keeps `Traced` bodies, joins the neurotransmitter table, streams the ~152M-row weights table by Arrow record batch, remaps body ids with NumPy, sums any repeated pairs (none in v1.0) and caches the result under `data/connectome/cache/`. A `LoadReport` accounts for every edge row (retained, dropped or merged), and cell-type and type-pair indices come with the graph.
- `meta_brain/shuffle.py`: null-model controls. Includes a degree-preserving shuffle, a type-preserving shuffle (keeps the type-to-type connectivity table and per-block degrees) and a random sparse graph of matching size.
- `meta_brain/ablation.py`: paired graph ablation for the V3 pipeline. Trains the same model on the real graph and on null graphs (type-preserving shuffle, random sparse) with identical seed, config, sensory/motor indices and verified-equal trainable-parameter counts; `scripts/run_ablation.py` writes `ablation_results.json` with the real-minus-null gaps. One seed smoke-tests the harness; conclusions need multiple seeds.
- `meta_brain/sparse_ops.py`: `sparse_propagate`, a CSR propagation with a custom backward. It saves only the `N x B` activation per call instead of an `E x B` edge tensor, so BPTT over many micro-steps fits in memory.

```bash
python scripts/build_graph_cache.py --data-dir data/connectome
python scripts/benchmark_sparse_propagate.py --sweep --frames 4 --micro-steps 8 --batch 8
```

[`notebooks/colab_m0_m1_infrastructure.ipynb`](notebooks/colab_m0_m1_infrastructure.ipynb) runs all of this on Colab without cloning the repository: it downloads MaleCNS v1.0, builds and audits the graph, generates and checks the controls, verifies and benchmarks `sparse_propagate` on the full graph, and saves plots, CSVs and `m0_m1_results.json`. The library code in it is generated from `meta_brain/`; after changing those modules, run `python scripts/build_colab_m0_m1_notebook.py`.

## Research questions

Meta-Brain is intended as an experimental platform for studying:

- whether connectome topology constrains learnable behavior;
- how biological graph structure compares with shuffled or artificial graphs;
- whether sensorimotor pathways support visual control;
- how neuromodulatory plasticity can be incorporated into connectome-based models;
- whether full-connectome execution provides measurable benefits over sensorimotor subgraphs;
- how biologically inspired architectures compare with conventional neural networks.

## Required next experiments

The current Mario result is promising but not conclusive. The next validation steps are:

- fix and verify the reported retained edge count;
- run multiple random seeds;
- compare against a random-readout baseline;
- compare against a shuffled-connectome control;
- compare full-connectome and sensorimotor-subgraph variants;
- evaluate on held-out levels;
- report confidence intervals over episode success;
- train until stable flag completion;
- publish all configuration files and checkpoints.

## Scientific limitations

This project should not be interpreted as:

- a simulation of the human brain;
- a complete biological simulation of every neuron and synapse;
- evidence of consciousness;
- evidence of human-level general intelligence;
- proof that biological and digital intelligence are identical.

The scientific claim is narrower:

> A large biological connectome can be represented digitally as a sparse recurrent network and can support measurable task-specific adaptive behavior.

## Citation

If you use this project or its experiments, please cite the repository and the underlying connectome work.

```bibtex
@software{metabrain2026,
  title        = {Meta-Brain: Full-connectome-inspired reinforcement learning with the Drosophila connectome},
  author       = {Soranço, Matheus},
  year         = {2026},
  url          = {https://github.com/Matheussoranco/Meta-Brain}
}
```

```bibtex
@article{berg2026malecns,
  title   = {Sexual dimorphism in the complete Drosophila male central nervous system connectome},
  journal = {Cell},
  year    = {2026},
  doi     = {10.1016/j.cell.2026.08.015}
}
```

## License

MIT License.

## Acknowledgements

- Janelia FlyEM Team
- MaleCNS connectome project
- neuPrint and FlyWire communities
- Researchers developing Gym, reinforcement learning and spiking neural network tooling

---

Built with I.S.A.A.C. — Intelligent Synthetic Autonomous Agent Companion.
