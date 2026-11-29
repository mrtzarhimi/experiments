# 🧪 experiment

A personal research & experimentation repository — where I explore, reproduce, and extend ideas from papers I read.  
This space serves as a living lab for testing algorithms, implementing small prototypes, and documenting insights along the way.

---

## 📘 Overview

This repository collects:
- 🔬 **Paper reproductions** — faithful or modified implementations of research works.  
- 🧩 **Experiments** — independent ideas, ablations, or small studies derived from literature.  
- 💡 **Insights** — theoretical or practical notes, comparisons, and reflections on results.

Each experiment lives in its own folder.

## Synthetic Jango force-latent comparison

The [full synthetic study](reports/jango-force-latent-synthetic.md) reports held-out latent and force R², spike Poisson NLL, and expected-count RMSE for ridge and a one-hidden-layer MLP. The public fixture contains 14 synthetic XDS recordings in one Git LFS archive. The experiment runs on CPU with the public `spike-datasets` checkout pinned to the study revision.

From a fresh terminal on Linux or macOS with Git LFS and Python 3.10+ installed:

```sh
git lfs install
git clone --branch codex/jango-rnn-latents https://github.com/mrtzarhimi/experiments.git
git clone https://github.com/mrtzarhimi/spike-datasets.git
git -C spike-datasets checkout --detach 6c92c162a609bf1676dd7340cdca874cfd69c5b9
cd experiments
git lfs pull
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-jango.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m jango_rnn.synthetic_force_latent \
  --profile smoke --output-dir runs/force-latent-smoke
```

In a fresh Google Colab notebook, run this setup cell:

```bash
%%bash
set -euo pipefail
cd /content
if ! git lfs version >/dev/null 2>&1; then
  apt-get -qq update
  apt-get -qq install -y git-lfs
fi
git lfs install
git clone --branch codex/jango-rnn-latents https://github.com/mrtzarhimi/experiments.git
git clone https://github.com/mrtzarhimi/spike-datasets.git
git -C spike-datasets checkout --detach 6c92c162a609bf1676dd7340cdca874cfd69c5b9
cd /content/experiments
git lfs pull
python -m pip install -r requirements-jango.txt
```

Run the experiment in a separate Colab cell:

```bash
%%bash
set -euo pipefail
cd /content/experiments
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m jango_rnn.synthetic_force_latent \
  --profile smoke --output-dir runs/force-latent-smoke
```

Use `--profile full --output-dir runs/force-latent-full` for all widths (4, 8, 16), five training seeds (42, 7, 135, 2026, 1010), and three outer folds. Each command requires a fresh output directory. It writes a top-level `summary.json` and each control's `comparison/scores.json` under that directory. The full study uses 100 candidate epochs for the encoders and MLP, with held-out scoring after the inner selections and refits. The smoke profile exercises the workflow with one cell per control and two candidate epochs.

## Jango RNN experiment

Run the Phase 1 metadata and held-in preflight with the verified CPU Python:

```sh
SPIKE_DATASETS_PATH=/mnt/projects/second_stunt/spike_datasets \
JANGO_DATA_ROOT=/mnt/projects/second_stunt/spike_datasets/data/real/jango \
/mnt/projects/second_stunt/gpfa-from-scratch/.venv/bin/python -m jango_rnn
```

The command writes `runs/phase1/preflight.json` (ignored by Git). Override paths with `--spike-datasets`, `--data-root`, and `--run-dir`. It plans 20 ms trial bins and grouped 3×2 nested folds with split seed 42 and no augmentation; preflight reads only inner held-in data.

Run the Phase 2 Day-0 nested fit with defaults of all three outer folds, widths 4/8/16, five seeds, both arms, and 100 candidate epochs:

```sh
/mnt/projects/second_stunt/gpfa-from-scratch/.venv/bin/python -m jango_rnn.training
```

It reads `runs/phase1/preflight.json` and writes checkpoints plus a completed manifest under ignored `runs/phase2-day0/`. For a reduced two-epoch smoke run covering both inner folds and refitting both arms:

```sh
/mnt/projects/second_stunt/gpfa-from-scratch/.venv/bin/python -m jango_rnn.training \
  --outer-folds 0 --widths 4 --seeds 42 --candidate-epochs 2 \
  --run-dir runs/phase2-nested-smoke
```

Checkpoint loading uses `TrialRNN(input_size, bottleneck_width, output_size)` followed by `load_state_dict(torch.load(path, map_location="cpu", weights_only=True))`; call `encode(x, lengths)` to obtain the bottleneck sequence.

Run the Phase 3 frozen-encoder readouts for all six Day-K sessions:

```sh
/mnt/projects/second_stunt/gpfa-from-scratch/.venv/bin/python -m jango_rnn.phase3 \
  --preflight runs/phase1/preflight.json \
  --day0-manifest runs/phase2-day0/manifest.json \
  --output-dir runs/phase3
```

Use `--sessions Jango_20151102_001` for a single-session smoke run. The CLI validates the Phase 2 cells and checkpoints, fits Day-0 readouts and spike baselines, saves zero-shot and 30-epoch held-in calibrated readouts plus bidirectional latent probes, then writes `manifest.json` when all requested cells finish. Experiment artifacts stay under ignored `runs/`.

Score a completed Phase 3 study using the saved encoders, readouts, and probes only:

```sh
/mnt/projects/second_stunt/gpfa-from-scratch/.venv/bin/python -m jango_rnn.scoring \
  --phase3-manifest runs/phase3/manifest.json \
  --output-dir runs/phase4
```

The scorer validates the manifests, recording hashes, split identities, checkpoints, and fit artifacts before requesting held-out bins through `Experiment.score`. It writes one Day-0 row per saved cell and Day-K rows per session to `folds.csv` and `folds.json`, plus pooled and equal-session estimates in `summary.json` and `study.md`. Both files include bidirectional latent scores and the reconstruction Poisson comparison for each day. For a smoke label, add `--label smoke`; use `--data-root` or `--spike-datasets` to override the default local paths.

Run force-latent prediction on outer held-in trials (CPU by default):

```sh
/mnt/projects/second_stunt/gpfa-from-scratch/.venv/bin/python -m jango_rnn.force_latent \
  --preflight runs/phase1/preflight.json \
  --day0-manifest runs/phase2-day0/manifest.json \
  --data-root /mnt/projects/second_stunt/spike_datasets/data/real/jango \
  --spike-datasets /mnt/projects/second_stunt/spike_datasets \
  --output-dir runs/force-latent
```

Ridge strength is selected by mean R² across the two inner validation folds. Each fold fits its standardizer and four-component force PCA on training trials only; the selected mapper and transform are then refit on outer held-in trials. Each cell writes `artifacts.npz`, `row_ids.npz`, and `provenance.json` under ignored `runs/force-latent/`. This phase does not access outer holdout rows.

Add `--compare` and use a fresh output directory to fit the 32-unit tanh MLP alongside ridge. Set the inner-selection budget with `--mlp-epochs`. After fitting, the command scores both mappers on the same held-out Day-0 and zero-shot Day-K rows through `Experiment.score`. The comparison writes `scores.json` and the paired score row IDs. It includes latent and current-bin force R², the force PCA reference, and spike reconstruction NLL and RMSE.
