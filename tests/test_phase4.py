import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import gammaln

from jango_rnn.phase3 import fit_whitened_probe
from jango_rnn.scoring import (force_metrics, latent_metrics, paired_force_metrics,
    paired_force_masks_agree, aggregate_latent_sessions, estimate_summary,
    pool_latent_sufficient, score_day0_once, score_study, validate_phase3_contract,
    poisson_sufficient, poisson_csv_sufficient_fields, _poisson)


def test_latent_directions_are_scored_independently_on_synthetic_asymmetric_spaces():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(300, 2))
    # Reconstruction contains the two behavior dimensions plus an independent
    # dimension that behavior cannot recover.
    behavior = x
    reconstruction = np.column_stack((x, rng.normal(size=len(x))))
    r2b = fit_whitened_probe(reconstruction[:200], behavior[:200])
    b2r = fit_whitened_probe(behavior[:200], reconstruction[:200])
    forward = latent_metrics(reconstruction[200:], behavior[200:], r2b)
    reverse = latent_metrics(behavior[200:], reconstruction[200:], b2r)
    assert forward["multivariate_r2"] > 0.99
    assert reverse["multivariate_r2"] < 0.8
    assert forward["rank"] == 2 and reverse["rank"] == 3
    assert forward["effective_dimensionality"] == pytest.approx(2, abs=0.2)


def test_latent_r2_uses_heldout_whitened_target_mean():
    probe = {"weight": np.zeros((1, 1)), "bias": np.zeros(1),
             "target_mean": np.array([100.]), "target_basis": np.ones((1, 1)),
             "target_scale": np.ones(1), "singular_values": np.ones(1), "rank": 1}
    # Whitened targets are [9, 11]. Prediction is the held-in center 0;
    # total SS must be measured around the held-out mean 10, not zero.
    result = latent_metrics(np.zeros((2, 1)), np.array([[109.], [111.]]), probe)
    assert result["multivariate_r2"] == pytest.approx(-100.)


def test_latent_r2_is_undefined_when_heldout_total_sum_is_zero():
    probe = {"weight": np.zeros((1, 1)), "bias": np.zeros(1),
             "target_mean": np.array([4.]), "target_basis": np.ones((1, 1)),
             "target_scale": np.ones(1), "singular_values": np.ones(1), "rank": 1}
    result = latent_metrics(np.zeros((3, 1)), np.full((3, 1), 4.), probe)
    assert result["multivariate_r2"] is None


def test_paired_force_metrics_rejects_nonfinite_prediction_with_cell_and_condition():
    y = np.array([[0., 0.], [1., 1.]])
    mask = np.ones_like(y, dtype=bool)
    predictions = {"reconstruction_zero": y.copy(), "behavior_zero": y.copy()}
    predictions["behavior_zero"][1, 0] = np.nan
    with pytest.raises(ValueError, match="cell-7.*behavior_zero.*nonfinite"):
        paired_force_metrics(y, mask, predictions, "cell-7")


def test_latent_pooling_combines_residual_and_heldout_total_sums():
    result = pool_latent_sufficient([
        {"ss_res": 2., "ss_total": 4., "rank": 2, "effective_dimensionality": 1.5},
        {"ss_res": 3., "ss_total": 6., "rank": 2, "effective_dimensionality": 1.8},
    ])
    assert result["multivariate_r2"] == pytest.approx(0.5)
    assert result["effective_dimensionality"] == pytest.approx(1.65)


def test_aggregation_pools_multiple_folds_per_dayk_session_and_scores_reused_day0_once():
    calls = []
    cache = {}
    for session in ("dayk-a", "dayk-b", "dayk-a"):
        score_day0_once(cache, (1, 8, 42), lambda: calls.append("day0") or {"fit": 1})
    sessions = aggregate_latent_sessions({
        "dayk-a": [
            {"ss_res": 1., "ss_total": 4., "rank": 2, "effective_dimensionality": 1.5},
            {"ss_res": 2., "ss_total": 6., "rank": 2, "effective_dimensionality": 1.7},
        ],
        "dayk-b": [
            {"ss_res": 1., "ss_total": 8., "rank": 2, "effective_dimensionality": 1.9},
            {"ss_res": 1., "ss_total": 2., "rank": 2, "effective_dimensionality": 1.6},
        ],
    })
    assert calls == ["day0"]
    assert sessions["dayk-a"]["multivariate_r2"] == pytest.approx(0.7)
    assert sessions["dayk-b"]["multivariate_r2"] == pytest.approx(0.8)
    assert estimate_summary([0.4])["std"] is None
    assert estimate_summary([0.4, 0.6])["std"] == pytest.approx(np.sqrt(0.02))


def test_force_metrics_uses_only_rows_with_both_axes_observed():
    y = np.array([[0., 0.], [1., 1.], [2., 2.], [9., 9.]])
    pred = y.copy()
    pred[1] += 1
    mask = np.array([[1, 1], [1, 1], [1, 1], [0, 1]], dtype=bool)
    result = force_metrics(y, pred, mask)
    assert result["n_rows"] == 3
    assert result["per_axis_r2"] == pytest.approx([0.5, 0.5])
    assert result["variance_weighted_r2"] == pytest.approx(0.5)


def test_poisson_sufficient_uses_full_nll_expected_count_rmse_and_common_entries():
    counts = np.array([[0., 1.], [2., 0.]])
    model_log = np.log(np.array([[0.5, 1.], [1.5, 0.25]]))
    baseline_log = np.log(np.array([[0.5, 1.], [1.5, 0.25]]))
    model, baseline = poisson_sufficient(counts, model_log, baseline_log)
    assert model["entry_count"] == baseline["entry_count"] == 4
    assert model["summed_nll"] == pytest.approx(baseline["summed_nll"])
    assert model["summed_squared_error"] == pytest.approx(baseline["summed_squared_error"])
    assert model["rmse"] == pytest.approx(np.sqrt(model["summed_squared_error"] / 4))
    assert model["nll_per_entry"] == pytest.approx(model["summed_nll"] / 4)
    expected = np.exp(model_log) - counts * model_log + gammaln(counts + 1)
    assert model["summed_nll"] == pytest.approx(expected.sum())


def test_poisson_csv_fields_export_poolable_sufficient_statistics():
    counts = np.array([[0., 1.], [2., 0.]])
    model_log = np.log(np.array([[0.5, 1.], [1.5, 0.25]]))
    baseline_log = np.log(np.array([0.5, 1.]))
    model, baseline = poisson_sufficient(counts, model_log, baseline_log)
    fields = poisson_csv_sufficient_fields({"model": model, "constant_rate": baseline})
    assert fields["model_summed_nll"] == pytest.approx(model["summed_nll"])
    assert fields["baseline_summed_nll"] == pytest.approx(baseline["summed_nll"])
    assert fields["model_summed_squared_error"] == pytest.approx(model["summed_squared_error"])
    assert fields["baseline_summed_squared_error"] == pytest.approx(baseline["summed_squared_error"])
    assert fields["entry_count"] == model["entry_count"] == baseline["entry_count"] == 4


def test_poisson_nll_keeps_float32_observations_on_float64_full_nll_scale():
    counts = np.array([[0., 1.], [2., 0.]], dtype=np.float32)
    log_rate = np.log(np.array([0.5, 1.], dtype=np.float64))
    sufficient, _ = poisson_sufficient(counts, log_rate, log_rate)
    assert _poisson(counts, log_rate) == pytest.approx(sufficient["nll_per_entry"], abs=1e-12)


def test_undefined_force_scores_are_explicit_and_paired_masks_must_match():
    y = np.ones((3, 2))
    m = np.ones_like(y, dtype=bool)
    result = force_metrics(y, y, m)
    assert result["per_axis_r2"] == [None, None]
    assert result["variance_weighted_r2"] is None
    assert paired_force_masks_agree(m, m.copy())
    with pytest.raises(ValueError, match="paired"):
        paired_force_masks_agree(m, np.zeros_like(m))


def test_shared_day0_cell_is_scored_once_for_multiple_dayk_cells():
    calls = []
    cache = {}
    first = score_day0_once(cache, (0, 4, 42), lambda: calls.append("score") or {"n": 1})
    second = score_day0_once(cache, (0, 4, 42), lambda: calls.append("score") or {"n": 2})
    assert first is second
    assert calls == ["score"]


def test_phase3_contract_rejects_incomplete_artifacts_before_scoring(tmp_path):
    units = [f"u{i}" for i in range(85)]
    phase2 = {
        "recording": "day0", "recording_sha256": "abc", "manifest_id": "split0",
        "unit_ids": units, "input_size": 85, "outer_folds": [0],
        "widths": [2], "seeds": [3], "cells": [{
            "outer_fold": 0, "width": 2, "seed": 3,
            "checkpoints": {arm: {"path": f"{arm}.pt", "model_dimensions": {
                "input": 85, "hidden_layers": [64, 32], "bottleneck": 2,
                "output": 85 if arm == "reconstruction" else 2,
            }} for arm in ("reconstruction", "behavior")},
        }],
    }
    for arm in ("reconstruction", "behavior"):
        (tmp_path / f"{arm}.pt").touch()
    d0 = tmp_path / "day0" / "readouts.npz"
    p0 = tmp_path / "day0" / "probes.json"
    dk = tmp_path / "dayk" / "readouts.npz"
    pk = tmp_path / "dayk" / "probes.json"
    cal = tmp_path / "dayk" / "calibration.json"
    for p in (d0, dk):
        p.parent.mkdir(parents=True, exist_ok=True)
    d0_arrays = {"force_mean": np.zeros(2), "force_std": np.ones(2),
                 "spike_mean_count": np.ones(85), "spike_log_rate": np.zeros(85)}
    dk_arrays = {"force_mean": np.zeros(2), "force_std": np.ones(2)}
    for arm in ("reconstruction", "behavior"):
        for name, value in (("weight", np.ones((2, 2))), ("bias", np.zeros(2)),
                            ("latent_mean", np.zeros(2)), ("latent_std", np.ones(2))):
            d0_arrays[f"{arm}_{name}"] = value
        for mode in ("zero", "adapted"):
            dk_arrays[f"{arm}_{mode}_weight"] = np.ones((2, 2))
            dk_arrays[f"{arm}_{mode}_bias"] = np.zeros(2)
    np.savez(d0, **d0_arrays)
    np.savez(dk, **dk_arrays)
    probe = {direction: {"weight": [[1, 0], [0, 1]], "bias": [0, 0],
                         "target_mean": [0, 0], "target_basis": [[1, 0], [0, 1]],
                         "target_scale": [1, 1], "singular_values": [2, 1], "rank": 2}
             for direction in ("reconstruction_to_behavior", "behavior_to_reconstruction")}
    p0.write_text(json.dumps(probe))
    pk.write_text(json.dumps(probe))
    cal.write_text(json.dumps({"epochs": 30,
                               "arms": {arm: [{"epoch": i} for i in range(1, 31)]
                                       for arm in ("reconstruction", "behavior")}}))
    preflight = {"day0": "day0", "shared_unit_ids_day0_order": units,
                 "_path": str(tmp_path / "preflight.json"),
                 "_day0_manifest_path": str(tmp_path / "phase2.json")}
    phase3 = {
        "phase": 3, "status": "complete", "outer_holdout_access": False,
        "preflight": "preflight.json", "day0_manifest": "phase2.json",
        "day0_recording": "day0", "day0_split_id": "split0", "sessions": ["dayk"],
        "cells": [{"session": "dayk", "outer_fold": 0, "width": 2, "seed": 3,
                   "split_id": "splitk", "artifacts": {
                       "day0_readouts_and_spike_baseline": "day0/readouts.npz",
                       "readouts": "dayk/readouts.npz", "probes": "dayk/probes.json",
                       "calibration": "dayk/calibration.json"}}],
    }
    (tmp_path / "preflight.json").write_text("{}")
    (tmp_path / "phase2.json").write_text("{}")
    assert validate_phase3_contract(phase3, tmp_path / "manifest.json", preflight,
                                    phase2, "hash-day0", "split0")
    bad = copy.deepcopy(phase3)
    bad["cells"] = []
    with pytest.raises(ValueError, match="coverage"):
        validate_phase3_contract(bad, tmp_path / "manifest.json", preflight,
                                 phase2, "hash-day0", "split0")
    dk_arrays["behavior_adapted_weight"] = np.ones((5, 2))
    np.savez(dk, **dk_arrays)
    with pytest.raises(ValueError, match="dimensions"):
        validate_phase3_contract(phase3, tmp_path / "manifest.json", preflight,
                                 phase2, "hash-day0", "split0")


def test_incomplete_manifest_stops_before_opening_experiment(tmp_path, monkeypatch):
    sys.path.insert(0, "/mnt/projects/second_stunt/spike_datasets/src")
    import spike_datasets.xds as xds
    import spike_datasets.binning as binning
    import spike_datasets.splits as splits
    import spike_datasets.evaluation as evaluation

    units = [f"u{i}" for i in range(85)]
    recordings = []
    sources = []
    for session in ("day0", "dayk"):
        record_path = tmp_path / f"{session}.bin"
        record_path.write_bytes(session.encode())
        source = SimpleNamespace(session_id=session, path=record_path)
        sources.append(source)
        recordings.append({"session_id": session, "path": str(record_path),
                           "sha256": hashlib.sha256(record_path.read_bytes()).hexdigest(),
                           "unit_ids": units, "split_manifest": {}})
    preflight_path = tmp_path / "preflight.json"
    day0_path = tmp_path / "phase2.json"
    day0_checkpoints = {}
    for arm in ("reconstruction", "behavior"):
        checkpoint = tmp_path / f"{arm}.pt"
        checkpoint.touch()
        day0_checkpoints[arm] = {"path": checkpoint.name, "model_dimensions": {
            "input": 85, "hidden_layers": [64, 32], "bottleneck": 4,
            "output": 85 if arm == "reconstruction" else 2}}
    preflight = {"day0": "day0", "dayk": ["dayk"], "bin_width_s": 0.02,
                 "shared_unit_ids_day0_order": units, "recordings": recordings}
    preflight_path.write_text(json.dumps(preflight))
    phase2 = {"recording": "day0", "recording_sha256": recordings[0]["sha256"],
              "manifest_id": "split0", "unit_ids": units, "input_size": 85,
              "outer_folds": [0], "widths": [4], "seeds": [42],
              "cells": [{"outer_fold": 0, "width": 4, "seed": 42,
                         "checkpoints": day0_checkpoints}]}
    day0_path.write_text(json.dumps(phase2))
    phase3_path = tmp_path / "phase3.json"
    phase3_path.write_text(json.dumps({"phase": 3, "status": "complete",
        "outer_holdout_access": False, "preflight": str(preflight_path),
        "day0_manifest": str(day0_path), "day0_recording": "day0",
        "day0_split_id": "split0", "sessions": ["dayk"], "cells": []}))
    monkeypatch.setattr(xds, "discover_sessions", lambda *args, **kwargs: sources)
    monkeypatch.setattr(xds, "inspect_session", lambda source: SimpleNamespace(unit_ids=tuple(units)))
    monkeypatch.setattr(binning, "plan_view", lambda *args, **kwargs: object())
    monkeypatch.setattr(splits, "load_manifest", lambda *args, **kwargs: SimpleNamespace(manifest_id="split0"))
    monkeypatch.setattr(evaluation, "open_experiment",
                        lambda *args, **kwargs: pytest.fail("incomplete manifest reached outer experiment"))
    with pytest.raises(ValueError, match="coverage"):
        score_study(phase3_path, tmp_path / "out", tmp_path, Path("/mnt/projects/second_stunt/spike_datasets"))
