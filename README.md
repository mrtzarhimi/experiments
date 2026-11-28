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

## Jango RNN experiment

Run the Phase 1 metadata and held-in preflight with the verified CPU Python:

```sh
SPIKE_DATASETS_PATH=/mnt/projects/second_stunt/spike_datasets \
JANGO_DATA_ROOT=/mnt/projects/second_stunt/spike_datasets/data/real/jango \
/mnt/projects/second_stunt/gpfa-from-scratch/.venv/bin/python -m jango_rnn
```

The command writes `runs/phase1/preflight.json` (ignored by Git). Override paths with `--spike-datasets`, `--data-root`, and `--run-dir`. It plans 20 ms trial bins and grouped 3×2 nested folds with split seed 42 and no augmentation; preflight reads only inner held-in data.

Run the reduced Phase 2 Day-0 smoke check (one inner fold, width 4, seed 42, one epoch per arm) with:

```sh
/mnt/projects/second_stunt/gpfa-from-scratch/.venv/bin/python -m jango_rnn.training
```

It reads `runs/phase1/preflight.json` and writes model states and provenance under ignored `runs/phase2-smoke/`.
