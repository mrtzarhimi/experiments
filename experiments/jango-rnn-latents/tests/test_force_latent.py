import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest

from jango_rnn.force_latent import make_force_rows, fit_transform, score_r2, nested_fit
from jango_rnn.preflight import run_preflight
from jango_rnn.training import fit_day0


@pytest.fixture(scope="module")
def synthetic_force_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("force-latent-xds")
    data_root = root / "xds"
    data_root.mkdir()
    package = Path(os.environ.get("SPIKE_DATASETS_PATH", "/mnt/projects/second_stunt/spike_datasets"))
    rng = np.random.default_rng(18)
    starts = np.arange(12) * 220
    ends = starts + 200
    n_samples = len(starts) * 220
    names = [f"Jango_201507{day:02d}_001" for day in range(24, 31)]
    for name in names:
        with h5py.File(data_root / f"{name}.mat", "w") as file:
            xds = file.create_group("xds")
            xds.attrs["MATLAB_class"] = np.bytes_("struct")
            xds["bin_width"] = [[0.001]]
            xds["time_frame"] = np.arange(n_samples)[None, :] * 0.001
            xds["spike_counts"] = rng.poisson(0.04, (85, n_samples)).astype(np.uint16)
            force = np.repeat(rng.normal(size=(2, n_samples // 20)), 20, axis=1)
            xds.create_dataset("force", data=force).attrs["units"] = np.bytes_("synthetic force units")
            xds["trial_start_time"] = starts[None, :] * 0.001
            xds["trial_end_time"] = ends[None, :] * 0.001
            refs = file.create_group("#refs#")
            labels = xds.create_dataset("unit_names", (85, 1), dtype=h5py.ref_dtype)
            labels.attrs["MATLAB_class"] = np.bytes_("cell")
            for index in range(85):
                encoded = np.frombuffer(f"elec{index + 1}".encode("utf-16-le"), dtype="<u2")
                ref = refs.create_dataset(str(index), data=encoded[:, None])
                ref.attrs["MATLAB_class"] = np.bytes_("char")
                labels[index, 0] = ref.ref
    run_preflight(data_root, package, root / "preflight")
    fit_day0(root / "preflight/preflight.json", data_root, package, root / "day0",
             outer_folds=(0,), widths=(4,), seeds=(42,), candidate_epochs=1)
    return ["--preflight", str(root / "preflight/preflight.json"),
            "--day0-manifest", str(root / "day0/manifest.json"),
            "--data-root", str(data_root), "--spike-datasets", str(package)]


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


def test_public_cli_preserves_protocol_trial_ids_and_aligned_inner_rows(tmp_path, synthetic_force_run):
    repo = Path(__file__).resolve().parents[1]
    output = tmp_path / "force-latent-cli"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run([
        sys.executable, "-m", "jango_rnn.force_latent", *synthetic_force_run,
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


def test_mlp_recovers_a_nonlinear_signal_beyond_ridge():
    from jango_rnn.force_latent import fit_mlp, predict_mlp, fit_ridge

    rng = np.random.default_rng(16)
    train = rng.uniform(-2, 2, (640, 2))
    heldout = rng.uniform(-2, 2, (240, 2))

    def target(x):
        a, b = x.T
        return np.column_stack((a * b, a ** 2, b ** 2, a - b))

    model, _ = fit_mlp(train, target(train), seed=42, epochs=120, weight_decay=0.0)
    weight, bias = fit_ridge(train, target(train), 0.01)
    assert score_r2(target(heldout), predict_mlp(model, heldout)) > 0.85
    assert score_r2(target(heldout), heldout @ weight + bias) < 0.6


def test_synthetic_comparison_cli_scores_the_same_rows_for_both_mappers(tmp_path, synthetic_force_run):
    repo = Path(__file__).resolve().parents[1]
    output = tmp_path / "comparison"
    result = subprocess.run([
        sys.executable, "-m", "jango_rnn.force_latent", *synthetic_force_run,
        "--output-dir", str(output), "--compare", "--mlp-epochs", "3",
    ], cwd=repo, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    scores = json.loads((output / "scores.json").read_text())
    assert len(scores["day0"]) == 1 and len(scores["dayk"]) == 6
    for cell in scores["day0"] + scores["dayk"]:
        rows = np.load(output / cell["row_ids"], allow_pickle=False)
        assert rows.shape == (24, 2)
        assert len(set(map(tuple, rows))) == 24
        assert (rows[:, 1] >= 4).all()
        assert cell["ridge"]["force"]["n_rows"] == cell["mlp"]["force"]["n_rows"] == 24
        for mapper in ("ridge", "mlp"):
            assert len(cell[mapper]["latent"]["per_component_r2"]) == 4
            assert cell[mapper]["latent"]["multivariate_r2"] <= 1.0
