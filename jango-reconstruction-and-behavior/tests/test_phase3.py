import copy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from jango_rnn.phase3 import (
    _calibrate, _load_model, _read_heldin, affine_ridge, fit_whitened_probe,
    validate_day0_manifest,
)
from jango_rnn.training import TrialRNN


def minimal_manifest(tmp_path):
    units = [f"u{i}" for i in range(85)]
    return {
        "schema_version": 1,
        "recording": "day0",
        "recording_sha256": "abc",
        "manifest_id": "split-0",
        "unit_ids": units,
        "input_size": 85,
        "outer_folds": [0],
        "widths": [3],
        "seeds": [9],
        "cells": [{
            "outer_fold": 0, "width": 3, "seed": 9,
            "checkpoints": {
                arm: {"path": f"{arm}.pt", "model_dimensions": {
                    "input": 85, "hidden_layers": [64, 32], "bottleneck": 3,
                    "output": 2 if arm == "behavior" else 85,
                }} for arm in ("reconstruction", "behavior")
            },
        }],
    }


def test_day0_manifest_requires_both_checkpoints_and_full_declared_cell_grid(tmp_path):
    units = [f"u{i}" for i in range(85)]
    (tmp_path / "reconstruction.pt").touch()
    (tmp_path / "behavior.pt").touch()
    preflight = {"day0": "day0", "shared_unit_ids_day0_order": units}
    manifest = minimal_manifest(tmp_path)
    validate_day0_manifest(manifest, preflight, "abc", "split-0", tmp_path)

    incomplete = copy.deepcopy(manifest)
    incomplete["cells"][0]["checkpoints"].pop("behavior")
    with pytest.raises(ValueError, match="behavior"):
        validate_day0_manifest(incomplete, preflight, "abc", "split-0", tmp_path)

    missing_cell = copy.deepcopy(manifest)
    missing_cell["cells"] = []
    with pytest.raises(ValueError, match="coverage"):
        validate_day0_manifest(missing_cell, preflight, "abc", "split-0", tmp_path)


def test_day0_manifest_checks_recording_split_and_electrode_order(tmp_path):
    units = [f"u{i}" for i in range(85)]
    (tmp_path / "reconstruction.pt").touch()
    (tmp_path / "behavior.pt").touch()
    preflight = {"day0": "day0", "shared_unit_ids_day0_order": units}
    manifest = minimal_manifest(tmp_path)
    for key, value in (("recording", "other"), ("recording_sha256", "bad"),
                       ("manifest_id", "bad"), ("unit_ids", units[::-1])):
        bad = copy.deepcopy(manifest)
        bad[key] = value
        with pytest.raises(ValueError):
            validate_day0_manifest(bad, preflight, "abc", "split-0", tmp_path)
    bad_dimensions = copy.deepcopy(manifest)
    bad_dimensions["cells"][0]["checkpoints"]["behavior"]["model_dimensions"]["bottleneck"] = 7
    with pytest.raises(ValueError, match="dimensions"):
        validate_day0_manifest(bad_dimensions, preflight, "abc", "split-0", tmp_path)


def test_affine_ridge_leaves_intercept_unpenalized():
    x = np.array([[0.0], [1.0], [2.0]])
    y = np.array([[4.0], [6.0], [8.0]])
    weight, bias = affine_ridge(x, y, penalty=1e-3)
    assert bias[0] == pytest.approx(4.0, abs=5e-3)
    assert weight[0, 0] == pytest.approx(1.997, abs=1e-3)


def test_probe_whitens_only_non_degenerate_target_dimensions():
    rng = np.random.default_rng(2)
    source = rng.normal(size=(30, 3))
    target = np.column_stack((source[:, 0], source[:, 1], np.zeros(30)))
    probe = fit_whitened_probe(source, target)
    assert probe["rank"] == 2
    assert probe["singular_values"].shape == (3,)
    assert probe["target_basis"].shape == (3, 2)


def test_calibration_runs_exactly_30_epochs_and_preserves_day0_readout():
    weight = np.array([[0.2, -0.1]], dtype=np.float32)
    bias = np.array([0.3, 0.4], dtype=np.float32)
    w_before, b_before = weight.copy(), bias.copy()
    xs = [np.array([[0.0], [1.0]], dtype=np.float32)]
    ys = [np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)]
    masks = [np.array([True, True])]
    _, _, history, initial = _calibrate(weight, bias, xs, ys, masks,
                                         np.zeros(2), np.ones(2), seed=4)
    assert len(history) == 30
    assert [row["epoch"] for row in history] == list(range(1, 31))
    assert np.array_equal(weight, w_before) and np.array_equal(bias, b_before)
    assert torch.equal(initial["weight"], torch.from_numpy(weight.T.copy()))
    assert torch.equal(initial["bias"], torch.from_numpy(bias.copy()))


def test_checkpoint_reloads_on_cpu_and_freezes_encoder(tmp_path):
    model = TrialRNN(85, 4, 85)
    checkpoint = tmp_path / "encoder.pt"
    torch.save(model.state_dict(), checkpoint)
    restored = _load_model({"_resolved_path": str(checkpoint),
                            "model_dimensions": {"input": 85, "hidden_layers": [64, 32],
                                                 "bottleneck": 4, "output": 85}},
                           "reconstruction")
    assert all(not p.requires_grad for p in restored.parameters())
    x = torch.ones(1, 2, 85)
    with torch.inference_mode():
        assert restored.encode(x, torch.tensor([2])).shape == (1, 2, 4)
    state_before = {k: v.clone() for k, v in restored.state_dict().items()}
    _calibrate(np.zeros((4, 2), dtype=np.float32), np.zeros(2, dtype=np.float32),
               [np.zeros((2, 4), dtype=np.float32)],
               [np.ones((2, 2), dtype=np.float32)], [np.ones(2, dtype=bool)],
               np.zeros(2), np.ones(2), seed=4)
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in state_before.items())


def test_heldin_loader_uses_refit_data_without_opening_outer_holdout(monkeypatch, tmp_path):
    import sys
    sys.path.insert(0, "/mnt/projects/second_stunt/spike_datasets/src")
    import spike_datasets.binning

    @dataclass(frozen=True)
    class Block:
        counts: np.ndarray
        targets: object = None
        target_mask: object = None
    block = Block(np.ones((2, 1)))
    monkeypatch.setattr(spike_datasets.binning, "materialize",
                        lambda *args, **kwargs: SimpleNamespace(blocks=(block,)))

    class Experiment:
        view = object()
        outer_fold = SimpleNamespace(fit_group_ids=(1,))
        def lock_selection(self, settings):
            assert settings == {"noise_factor": 0.0}
            return "heldin-selection"
        def refit_data(self, selection, *, noise_seed, with_behavior):
            assert selection == "heldin-selection" and noise_seed == 42 and with_behavior
            return SimpleNamespace(clean_counts=np.ones((2, 1)))
        def score(self, *args, **kwargs):
            raise AssertionError("outer holdout access is forbidden in Phase 3")

    result = _read_heldin(Experiment(), object(), lambda *a, **k: None,
                          ["unit"], ["unit"])
    assert len(result) == 1 and result[0].counts.shape == (2, 1)
