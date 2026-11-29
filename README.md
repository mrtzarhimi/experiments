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

The [full synthetic study](reports/jango-force-latent-synthetic.md) reports held-out latent and force R², spike Poisson NLL, and expected-count RMSE for ridge and a one-hidden-layer MLP. The public fixture contains 14 synthetic XDS recordings in one Git LFS archive. The runner supports CPU (default) and CUDA; PCA, ridge, and NumPy scoring stay on CPU.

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
  --profile smoke --device cpu --output-dir runs/force-latent-smoke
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

Use `--device cuda` to train and infer on CUDA. The runner checks CUDA before creating output and saves CPU state dictionaries that can be loaded on a CPU host. Use `--profile full --output-dir runs/force-latent-full` for all widths (4, 8, 16), five training seeds (42, 7, 135, 2026, 1010), and three outer folds. Each command requires a fresh output directory. It writes a top-level `summary.json` and each control's `comparison/scores.json` under that directory. The full study uses 100 candidate epochs for the encoders and MLP; smoke uses two candidate epochs.

### Colab CPU and T4 comparison

Use one Colab session for both backends. The setup above covers Git and LFS. For a Drive handoff, mount Drive, extract the generated `runs/experiments-<commit>.zip` into `/content/experiments`, then run the same cells below. The archive includes the source and real synthetic fixture bytes.

**GPU verification cell. Do not call the result T4 unless this prints a T4 name:**

```python
import torch
assert torch.cuda.is_available(), 'Select a Colab GPU runtime.'
gpu_name = torch.cuda.get_device_name(0)
print(torch.__version__, torch.version.cuda, gpu_name)
assert 'T4' in gpu_name.upper(), 'This is not a T4.'
```

**Smoke both devices, then confirm the CUDA state dictionary loads on CPU:**

```bash
%cd /content/experiments
%env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
!python -m jango_rnn.synthetic_force_latent --profile smoke --device cpu --output-dir runs/cpu-smoke
!python -m jango_rnn.synthetic_force_latent --profile smoke --device cuda --output-dir runs/cuda-smoke
```

**Full benchmark cell. The smoke runs warm up both backends. Alternating order limits host drift; use fresh output directories:**

```python
import os, subprocess
os.chdir('/content/experiments')
env = {**os.environ, 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
for repeat, order in enumerate((('cpu','cuda'), ('cuda','cpu'), ('cpu','cuda')), 1):
    for device in order:
        subprocess.run(['python','-m','jango_rnn.synthetic_force_latent','--profile','full',
                        '--device',device,'--output-dir',f'runs/full-{device}-r{repeat:02d}'],
                       env=env, check=True)
```

The full profile uses both controls, widths 4/8/16, seeds 42/7/135/2026/1010, three folds, and 100-epoch selection budgets. Each run writes timing fields, fixture hash, executed epochs, hardware and software metadata to `benchmark.json`. CUDA synchronizes at timing boundaries. Installation, downloads, and Drive transfer are outside the measured interval. Compare CPU and CUDA `scores.json` row-ID arrays exactly, then report latent R², force R², model Poisson NLL and spike RMSE deltas. Compare selected epochs; if they differ, rerun with `--fixed-work` on both backends and report those timings before attributing speedup to hardware. Copy raw `runs/` to Drive after timing. T4 timings remain pending until measured.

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

### Colab CPU and T4 comparison

Run both backends in one Colab session. For Git, run the existing Git/LFS setup cell above and retrieve the study branch. If the branch or LFS object is unavailable, copy the generated runs/experiments-COMMIT.zip handoff to Drive, mount Drive, and extract it into /content/experiments with the Drive cell below. The ZIP contains the committed source and the actual synthetic fixture bytes.

Drive handoff cell (use instead of the Git clone and LFS pull):

~~~python
from google.colab import drive
drive.mount('/content/drive')
from zipfile import ZipFile
with ZipFile('/content/drive/MyDrive/experiments-COMMIT.zip') as archive:
    archive.extractall('/content/experiments')
~~~

After either source setup, clone the spike-datasets repository, checkout 6c92c162a609bf1676dd7340cdca874cfd69c5b9, and install requirements-jango.txt. These downloads and installation are outside measured intervals.

Verify the GPU before labeling any run T4:

~~~python
import torch
assert torch.cuda.is_available(), 'Select a Colab GPU runtime.'
gpu_name = torch.cuda.get_device_name(0)
print('PyTorch', torch.__version__, 'CUDA build', torch.version.cuda, 'GPU', gpu_name)
assert 'T4' in gpu_name.upper(), 'This is not a T4; do not label results T4.'
~~~

Warm up both backends and verify that a CUDA checkpoint reloads on CPU:

~~~bash
%cd /content/experiments
%env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
!python -m jango_rnn.synthetic_force_latent --profile smoke --device cpu --output-dir runs/cpu-smoke
!python -m jango_rnn.synthetic_force_latent --profile smoke --device cuda --output-dir runs/cuda-smoke
~~~

~~~python
import json, torch
from pathlib import Path
from jango_rnn.training import TrialRNN
root = Path('/content/experiments/runs/cuda-smoke/shared/day0')
cell = json.loads((root/'manifest.json').read_text())['cells'][0]
entry = cell['checkpoints']['reconstruction']
state = torch.load(root/entry['path'], map_location='cpu', weights_only=True)
assert all(value.device.type == 'cpu' for value in state.values())
dims = entry['model_dimensions']
model = TrialRNN(dims['input'], dims['bottleneck'], dims['output'])
model.load_state_dict(state)
print('CUDA checkpoint reloaded on CPU')
~~~

Run full profiles in alternating order, using a new output directory for each run:

~~~python
import os, subprocess
os.chdir('/content/experiments')
env = {**os.environ, 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
for repeat, order in enumerate((('cpu','cuda'), ('cuda','cpu'), ('cpu','cuda')), 1):
    for device in order:
        subprocess.run([
            'python', '-m', 'jango_rnn.synthetic_force_latent', '--profile', 'full',
            '--device', device, '--output-dir', f'runs/full-{device}-r{repeat:02d}'
        ], env=env, check=True)
~~~

Full means both controls, widths 4/8/16, seeds 42/7/135/2026/1010, three outer folds, and 100-epoch RNN/MLP selection budgets. Smoke runs warm both backends. The runner uses float32 and one PyTorch CPU thread, synchronizes CUDA at timing boundaries, and records fixture SHA-256, end-to-end/RNN/MLP/scoring seconds, actual epoch counts, hardware/software versions, and CPU thread count in benchmark.json. Installation, downloads, and Drive transfers are outside the measured interval.

Compare CPU and CUDA row IDs exactly and inspect deltas in latent R², force R², model Poisson NLL, and spike RMSE:

~~~python
import json, numpy as np
from pathlib import Path
root = Path('/content/experiments/runs')
metric_names = ('ridge_latent_r2','mlp_latent_r2','ridge_force_r2','mlp_force_r2',
                'model_spike_nll','model_spike_rmse')
for repeat in range(1, 4):
    cpu, gpu = root/f'full-cpu-r{repeat:02d}', root/f'full-cuda-r{repeat:02d}'
    for control in ('shared', 'independent'):
        a = json.loads((cpu/control/'comparison/scores.json').read_text())
        b = json.loads((gpu/control/'comparison/scores.json').read_text())
        for day in ('day0', 'dayk'):
            lookup = {(r['session'],r['outer_fold'],r['width'],r['seed']):r for r in b[day]}
            for row in a[day]:
                key = (row['session'],row['outer_fold'],row['width'],row['seed'])
                left = np.load(cpu/control/'comparison'/row['row_ids'], allow_pickle=False)
                right = np.load(gpu/control/'comparison'/lookup[key]['row_ids'], allow_pickle=False)
                assert np.array_equal(left, right), (repeat,control,day,key)
        s_cpu = json.loads((cpu/'summary.json').read_text())[control]
        s_gpu = json.loads((gpu/'summary.json').read_text())[control]
        for day in ('day0','dayk'):
            for width in ('4','8','16'):
                delta = {name: s_gpu[day]['by_width'][width]['metrics'][name]['mean'] -
                               s_cpu[day]['by_width'][width]['metrics'][name]['mean']
                         for name in metric_names}
                print(repeat,control,day,width,'CUDA - CPU:',delta)
print('All held-out row IDs matched exactly.')
~~~

Report median end-to-end, RNN-fit, MLP-fit, and scoring time across repeats; CPU/T4 speedup is median CPU time divided by median CUDA time. Compare selected RNN and MLP epochs in the manifests. If selected epochs differ, rerun the alternating sequence with --fixed-work on both backends; refits then use the full 100-epoch budget. Report normal and fixed-work speedups and executed epoch counts before attributing speedup to hardware. Check whether the shared control remains above the independent control for the latent and force metrics.

Copy raw run directories to Drive after all timing:

~~~python
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import shutil
source = Path('/content/experiments/runs')
target = Path('/content/drive/MyDrive/jango-cuda-benchmark-runs')
target.mkdir(parents=True, exist_ok=True)
for path in source.iterdir():
    if path.is_dir() and ('smoke' in path.name or path.name.startswith('full-')):
        shutil.copytree(path, target/path.name)
~~~

This machine has no CUDA runtime. CPU tests and smoke passed locally; T4 timings, CUDA metric deltas, epoch comparison, and conclusion stability remain pending until the Colab cells run.

Timing and conclusion summary cell:

~~~python
import json, numpy as np
from pathlib import Path
root = Path('/content/experiments/runs')
for field in ('end_to_end_seconds','rnn_fit_seconds','mlp_fit_seconds','scoring_seconds'):
    cpu = [json.loads((root/f'full-cpu-r{r:02d}'/'benchmark.json').read_text())[field] for r in range(1,4)]
    gpu = [json.loads((root/f'full-cuda-r{r:02d}'/'benchmark.json').read_text())[field] for r in range(1,4)]
    print(field, 'CPU median', np.median(cpu), 'T4 median', np.median(gpu),
          'CPU/T4 speedup', np.median(cpu)/np.median(gpu))

def epoch_signature(path):
    values = []
    for control in ('shared','independent'):
        rnn = json.loads((path/control/'day0/manifest.json').read_text())
        values.extend((control,c['outer_fold'],c['width'],c['seed'],c['selected_epochs'])
                      for c in rnn['cells'])
        mlp = json.loads((path/control/'comparison/manifest.json').read_text())
        values.extend((control,c['outer_fold'],c['width'],c['seed'],
                       c.get('mlp',{}).get('selected_epochs')) for c in mlp['cells'])
    return values
for r in range(1,4):
    assert epoch_signature(root/f'full-cpu-r{r:02d}') == epoch_signature(root/f'full-cuda-r{r:02d}'), \
        f'epoch selections differ in repeat {r}; use --fixed-work for hardware timing'

stable = True
for r in range(1,4):
    for device in ('cpu','cuda'):
        run = root/f'full-{device}-r{r:02d}'
        for day in ('day0','dayk'):
            for width in ('4','8','16'):
                for metric in ('ridge_latent_r2','mlp_latent_r2','ridge_force_r2','mlp_force_r2'):
                    summary = json.loads((run/'summary.json').read_text())
                    direction = summary['shared'][day]['by_width'][width]['metrics'][metric]['mean'] > \
                                summary['independent'][day]['by_width'][width]['metrics'][metric]['mean']
                    stable &= direction
print('Shared exceeds independent on all latent/force metrics:', stable)
~~~

If the epoch assertion fails, run the paired fixed-work commands before making a hardware claim. Preserve the resulting benchmark.json, manifests, scores, and row-ID arrays in the Drive copy.
