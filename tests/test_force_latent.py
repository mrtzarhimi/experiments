import numpy as np
import json
import os
from pathlib import Path
import subprocess
import sys

from jango_rnn.force_latent import make_force_rows, fit_transform, score_r2, nested_fit


def test_force_rows_align_end_bin_mask_missing_and_trial_ids():
    forces = [np.arange(12, dtype=float).reshape(6, 2),
              np.arange(8, dtype=float).reshape(4, 2) + 20]
    masks = [np.ones((6, 2), bool), np.ones((4, 2), bool)]
    masks[0][0, 0] = False
    targets, ids = make_force_rows(forces, masks)
    assert ids.tolist() == [[0, 5]]
    assert np.array_equal(targets[0], forces[0][1:6].reshape(-1))


def test_force_transform_is_fit_only_on_training_and_shared_factor_predicts():
    rng = np.random.default_rng(4)
    train = rng.normal(size=(500, 10))
    held = rng.normal(loc=5, size=(200, 10))
    # force target factors are smooth low-dimensional summaries; neural vectors carry same factors.
    q, _ = np.linalg.qr(rng.normal(size=(10, 4)))
    ytrain, yheld = train @ q, held @ q
    tr = fit_transform(train)
    ztrain, zheld = tr.transform(train), tr.transform(held)
    assert np.allclose(tr.mean, train.mean(0))
    assert not np.allclose(tr.mean, np.vstack((train, held)).mean(0))
    assert score_r2(yheld, yheld) == 1.0
    assert ztrain.shape[1] == zheld.shape[1] == 4


def test_shared_factor_predicts_but_independent_force_control_does_not():
    rng = np.random.default_rng(12)
    def fixture(shared):
        trials=[]
        mix=rng.normal(size=(4,10))
        for tid in range(8):
            factors=np.repeat(rng.normal(size=(1,4)),35,axis=0)
            force=factors@mix[:, :2] + .03*rng.normal(size=(35,2))
            neural=factors if shared else rng.normal(size=(35,4))
            trials.append((neural,force,np.ones((35,2),bool),tid))
        return trials
    shared=fixture(True)
    result=nested_fit(shared[:6],shared[6:],alphas=(1e-4,.1,10.))
    assert result["validation_r2"] > .8
    independent=fixture(False)
    control=nested_fit(independent[:6],independent[6:],alphas=(1e-4,.1,10.))
    assert control["validation_r2"] < .2


def test_public_cli_preserves_protocol_trial_ids_and_aligned_inner_rows(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    py = Path("/mnt/projects/second_stunt/gpfa-from-scratch/.venv/bin/python")
    output = tmp_path / "force-latent-cli"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run([
        str(py), "-m", "jango_rnn.force_latent",
        "--preflight", "runs/phase1/preflight.json",
        "--day0-manifest", "runs/phase2-nested-smoke/manifest.json",
        "--data-root", "/mnt/projects/second_stunt/spike_datasets/data/real/jango",
        "--spike-datasets", "/mnt/projects/second_stunt/spike_datasets",
        "--output-dir", str(output),
    ], cwd=repo, env=env, check=True)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["outer_holdout_access"] is False
    cell = manifest["cells"][0]
    artifact_dir = output / f"fold-{cell['outer_fold']:02d}-width-{cell['width']}-seed-{cell['seed']}"
    with np.load(artifact_dir / "row_ids.npz") as rows:
        outer = rows["outer_heldin"]
        outer_set = {tuple(row) for row in outer.tolist()}
        assert len(outer_set) == len(outer)
        for fold in range(2):
            fit = rows[f"inner_{fold}_fit"]
            validation = rows[f"inner_{fold}_validation"]
            fit_set, val_set = {tuple(r) for r in fit.tolist()}, {tuple(r) for r in validation.tolist()}
            assert fit_set.isdisjoint(val_set)
            assert fit_set | val_set == outer_set
            assert fit.tolist() == sorted(fit.tolist())
            assert validation.tolist() == sorted(validation.tolist())
    with np.load(artifact_dir / "artifacts.npz") as arrays:
        assert arrays["weight"].shape[1] == 4
        assert arrays["components"].shape == (4, 10)
