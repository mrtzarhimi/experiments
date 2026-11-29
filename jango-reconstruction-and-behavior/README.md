# Jango reconstruction and behavior

The experiment tests how much of a force-defined latent can be recovered from a frozen spike reconstruction RNN. Ridge and a one-hidden-layer MLP predict a four-component PCA representation of recent force from the RNN bottleneck. The synthetic study compares shared spike–force factors with an independent-force control.

The full synthetic sweep supports partial linear recovery. At width 16 on held-out Day 0, latent R² was 0.664 for ridge and 0.689 for the MLP. The real Jango hypothesis remains open. See the [full synthetic study](reports/jango-force-latent-synthetic.md) for force R², Poisson NLL, spike RMSE, and zero-shot Day-K results.

## Run the synthetic study locally

From a directory where you want both repositories, with Git LFS and Python 3.10+ installed, run:

```sh
git lfs install
git clone https://github.com/mrtzarhimi/experiments.git
git clone https://github.com/mrtzarhimi/spike-datasets.git
git -C spike-datasets checkout --detach 6c92c162a609bf1676dd7340cdca874cfd69c5b9
git -C experiments lfs pull
cd experiments/jango-reconstruction-and-behavior
export SPIKE_DATASETS_PATH="$(cd ../../spike-datasets && pwd)"
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m jango_rnn.synthetic_force_latent \
  --profile full --device cpu --output-dir runs/force-latent-full
```

The full run covers both controls, widths 4, 8, and 16, five training seeds, and three outer folds. It scores 45 Day-0 cells and 270 zero-shot Day-K cells per control. Each run needs a fresh output directory. The runner writes `summary.json`, `benchmark.json`, and each control's `comparison/scores.json`. Use `--profile smoke` with a new output directory for a one-cell setup check. Use `--device cuda` with a CUDA-enabled PyTorch installation for RNN and MLP training and inference. PCA, ridge, and NumPy scoring use the CPU.

From this experiment directory, run the tests with:

```sh
python -m pip install pytest
python -m pytest -q
```

## Run in Google Colab

To review the branch before merging, add `--branch codex/jango-rnn-latents` to the experiment clone command.

In a fresh Colab notebook, run this setup cell:

```bash
%%bash
set -euo pipefail
cd /content
if ! git lfs version >/dev/null 2>&1; then
  apt-get -qq update
  apt-get -qq install -y git-lfs
fi
git lfs install
git clone https://github.com/mrtzarhimi/experiments.git
git -C /content/experiments lfs pull
git clone https://github.com/mrtzarhimi/spike-datasets.git
git -C /content/spike-datasets checkout --detach 6c92c162a609bf1676dd7340cdca874cfd69c5b9
cd /content/experiments/jango-reconstruction-and-behavior
python -m pip install -r requirements.txt
```

Run the full synthetic study in a separate cell:

```bash
%%bash
set -euo pipefail
cd /content/experiments/jango-reconstruction-and-behavior
out="runs/force-latent-full-$(date -u +%Y%m%dT%H%M%SZ)"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m jango_rnn.synthetic_force_latent \
  --spike-datasets /content/spike-datasets --profile full --device cpu --output-dir "$out"
```

To use a Drive handoff, unpack a repository ZIP that includes the actual synthetic fixture into `/content/experiments` in place of the experiment clone and LFS steps. The file must end up at `/content/experiments/jango-reconstruction-and-behavior/fixtures/jango-synthetic-xds.zip`. Keep the `spike-datasets` checkout and dependency installation steps.

### Compare CPU and T4

Run both backends in one Colab session. Verify the GPU name before labeling a run T4.
~~~python
import torch
assert torch.cuda.is_available(), 'Select a Colab GPU runtime.'
gpu_name = torch.cuda.get_device_name(0)
print('PyTorch', torch.__version__, 'CUDA build', torch.version.cuda, 'GPU', gpu_name)
assert 'T4' in gpu_name.upper(), 'This is not a T4; do not label results T4.'
~~~

Warm up both backends and verify that a CUDA checkpoint reloads on CPU:

~~~bash
%cd /content/experiments/jango-reconstruction-and-behavior
%env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
!python -m jango_rnn.synthetic_force_latent --spike-datasets /content/spike-datasets --profile smoke --device cpu --output-dir runs/cpu-smoke
!python -m jango_rnn.synthetic_force_latent --spike-datasets /content/spike-datasets --profile smoke --device cuda --output-dir runs/cuda-smoke
~~~

~~~python
import json, torch
from pathlib import Path
from jango_rnn.training import TrialRNN
root = Path('/content/experiments/jango-reconstruction-and-behavior/runs/cuda-smoke/shared/day0')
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
os.chdir('/content/experiments/jango-reconstruction-and-behavior')
env = {**os.environ, 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
for repeat, order in enumerate((('cpu','cuda'), ('cuda','cpu'), ('cpu','cuda')), 1):
    for device in order:
        subprocess.run([
            'python', '-m', 'jango_rnn.synthetic_force_latent', '--spike-datasets',
            '/content/spike-datasets', '--profile', 'full',
            '--device', device, '--output-dir', f'runs/full-{device}-r{repeat:02d}'
        ], env=env, check=True)
~~~

Full means both controls, widths 4/8/16, seeds 42/7/135/2026/1010, three outer folds, and 100-epoch RNN/MLP selection budgets. Smoke runs warm both backends. The runner uses float32 and one PyTorch CPU thread, synchronizes CUDA at timing boundaries, and records fixture SHA-256, end-to-end/RNN/MLP/scoring seconds, actual epoch counts, hardware/software versions, and CPU thread count in benchmark.json. Installation, downloads, and Drive transfers are outside the measured interval.

Compare CPU and CUDA row IDs exactly and inspect deltas in latent R², force R², model Poisson NLL, and spike RMSE:

~~~python
import json, numpy as np
from pathlib import Path
root = Path('/content/experiments/jango-reconstruction-and-behavior/runs')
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
source = Path('/content/experiments/jango-reconstruction-and-behavior/runs')
target = Path('/content/drive/MyDrive/jango-cuda-benchmark-runs')
target.mkdir(parents=True, exist_ok=True)
for path in source.iterdir():
    if path.is_dir() and ('smoke' in path.name or path.name.startswith('full-')):
        shutil.copytree(path, target/path.name)
~~~

The published study reports CPU results. T4 timing and CPU/CUDA metric differences remain open.

Timing and conclusion summary cell:

~~~python
import json, numpy as np
from pathlib import Path
root = Path('/content/experiments/jango-reconstruction-and-behavior/runs')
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

## Real Jango protocol

From this experiment directory, set the paths for your local checkouts and real recordings, then run the Phase 1 preflight. The seven real recordings are available from [Dryad](https://doi.org/10.5061/dryad.cvdncjt7n).

```sh
export SPIKE_DATASETS_PATH="/path/to/spike-datasets"
export JANGO_DATA_ROOT="/path/to/real/jango"
python -m jango_rnn
```

The command writes `runs/phase1/preflight.json` (ignored by Git). Override paths with `--spike-datasets`, `--data-root`, and `--run-dir`. It plans 20 ms trial bins and grouped 3×2 nested folds with split seed 42 and no augmentation; preflight reads only inner held-in data.

Run the Phase 2 Day-0 nested fit with defaults of all three outer folds, widths 4/8/16, five seeds, both arms, and 100 candidate epochs:

```sh
python -m jango_rnn.training
```

It reads `runs/phase1/preflight.json` and writes checkpoints plus a completed manifest under ignored `runs/phase2-day0/`. For a reduced two-epoch smoke run covering both inner folds and refitting both arms:

```sh
python -m jango_rnn.training \
  --outer-folds 0 --widths 4 --seeds 42 --candidate-epochs 2 \
  --run-dir runs/phase2-nested-smoke
```

Checkpoint loading uses `TrialRNN(input_size, bottleneck_width, output_size)` followed by `load_state_dict(torch.load(path, map_location="cpu", weights_only=True))`; call `encode(x, lengths)` to obtain the bottleneck sequence.

Run the Phase 3 frozen-encoder readouts for all six Day-K sessions:

```sh
python -m jango_rnn.phase3 \
  --preflight runs/phase1/preflight.json \
  --day0-manifest runs/phase2-day0/manifest.json \
  --output-dir runs/phase3
```

Use `--sessions Jango_20151102_001` for a single-session smoke run. The CLI validates the Phase 2 cells and checkpoints, fits Day-0 readouts and spike baselines, saves zero-shot and 30-epoch held-in calibrated readouts plus bidirectional latent probes, then writes `manifest.json` when all requested cells finish. Experiment artifacts stay under ignored `runs/`.

Score a completed Phase 3 study using the saved encoders, readouts, and probes only:

```sh
python -m jango_rnn.scoring \
  --phase3-manifest runs/phase3/manifest.json \
  --output-dir runs/phase4
```

The scorer validates the manifests, recording hashes, split identities, checkpoints, and fit artifacts before requesting held-out bins through `Experiment.score`. It writes one Day-0 row per saved cell and Day-K rows per session to `folds.csv` and `folds.json`, plus pooled and equal-session estimates in `summary.json` and `study.md`. Both files include bidirectional latent scores and the reconstruction Poisson comparison for each day. For a smoke label, add `--label smoke`; use `--data-root` or `--spike-datasets` to override the default local paths.

Run force-latent prediction on outer held-in trials (CPU by default):

```sh
python -m jango_rnn.force_latent \
  --preflight runs/phase1/preflight.json \
  --day0-manifest runs/phase2-day0/manifest.json \
  --data-root "$JANGO_DATA_ROOT" \
  --spike-datasets "$SPIKE_DATASETS_PATH" \
  --output-dir runs/force-latent
```

Ridge strength is selected by mean R² across the two inner validation folds. Each fold fits its standardizer and four-component force PCA on training trials only; the selected mapper and transform are then refit on outer held-in trials. Each cell writes `artifacts.npz`, `row_ids.npz`, and `provenance.json` under ignored `runs/force-latent/`. This phase does not access outer holdout rows.

Add `--compare` and use a fresh output directory to fit the 32-unit tanh MLP alongside ridge. Set the inner-selection budget with `--mlp-epochs`. After fitting, the command scores both mappers on the same held-out Day-0 and zero-shot Day-K rows through `Experiment.score`. The comparison writes `scores.json` and the paired score row IDs. It includes latent and current-bin force R², the force PCA reference, and spike reconstruction NLL and RMSE.
