import math
import numpy as np
import pytest
import torch

from jango_rnn.training import (TrialRNN, _epoch, fit_model, select_epoch,
                               estimate_spike_rates, constant_rate_validation_nll)


def test_encoder_returns_width_sized_sequence_and_head_path_still_works():
    model = TrialRNN(3, 4, 2)
    x = torch.randn(2, 5, 3)
    lengths = torch.tensor([5, 3])
    assert model.encode(x, lengths).shape == (2, 5, 4)
    assert model(x, lengths).shape == (2, 5, 2)


class ConstantModel(torch.nn.Module):
    def __init__(self, predictions):
        super().__init__()
        self.predictions = torch.nn.Parameter(torch.tensor(predictions, dtype=torch.float32))

    def forward(self, x, lengths):
        return self.predictions.expand(x.shape[0], x.shape[1], -1)


def test_behavior_epoch_weights_batches_by_observed_rows():
    # The first trial has one observed row with squared error 1; the second has
    # three observed rows with squared error 9. The row-weighted mean is 7.
    xs = [torch.zeros(1, 1), torch.zeros(3, 1)]
    ys = [(torch.tensor([[1., 1.]]), torch.tensor([True])),
          (torch.tensor([[3., 3.]] * 3), torch.tensor([True] * 3))]
    model = ConstantModel([[0., 0.]])
    loss = _epoch(model, (xs, ys), None, "behavior", (torch.zeros(2), torch.ones(2)), train=False)
    assert loss == pytest.approx(7.0)


def test_behavior_role_with_no_eligible_rows_fails_clearly():
    xs = [torch.zeros(2, 1)]
    ys = [(torch.zeros(2, 2), torch.tensor([False, False]))]
    with pytest.raises(ValueError, match="no eligible observed rows"):
        _epoch(ConstantModel([[0., 0.]]), (xs, ys), None, "behavior",
               (torch.zeros(2), torch.ones(2)), train=False)


def test_select_epoch_averages_both_inner_folds_and_breaks_ties_early(monkeypatch):
    histories = iter(([3.0, 1.0, 2.0], [1.0, 3.0, 2.0]))

    def fake_fit(*args, **kwargs):
        return None, list(next(histories)), None

    monkeypatch.setattr("jango_rnn.training.fit_model", fake_fit)
    epoch, mean = select_epoch([([], []), ([], [])], "reconstruction", 4, 42, 3)
    assert epoch == 1
    assert mean == [2.0, 2.0, 2.0]


def test_select_epoch_rejects_nonfinite_validation_history(monkeypatch):
    monkeypatch.setattr("jango_rnn.training.fit_model", lambda *a, **k: (None, [1.0, float("nan")], None))
    with pytest.raises(ValueError, match="nonfinite"):
        select_epoch([([], []), ([], [])], "reconstruction", 4, 42, 2)


def test_checkpoint_state_reloads_and_emits_latents(tmp_path):
    from jango_rnn.training import refit_and_save

    block = type("Block", (), {"counts": np.ones((3, 85), dtype=np.int64),
                               "targets": None, "target_mask": None})()
    entry = refit_and_save([block], "reconstruction", 4, 42, 1, tmp_path, {})
    restored = TrialRNN(85, 4, 85)
    restored.load_state_dict(torch.load(tmp_path / entry["state"], map_location="cpu", weights_only=True))
    latent = restored.encode(torch.ones(1, 3, 85), torch.tensor([3]))
    assert latent.shape == (1, 3, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_refit_checkpoint_loads_on_cpu(tmp_path):
    from jango_rnn.training import refit_and_save

    block = type("Block", (), {"counts": np.ones((3, 85), dtype=np.int64),
                               "targets": None, "target_mask": None})()
    entry = refit_and_save([block], "reconstruction", 4, 42, 1, tmp_path, {}, device="cuda")
    state = torch.load(tmp_path / entry["state"], map_location="cpu", weights_only=True)
    assert all(tensor.device.type == "cpu" for tensor in state.values())
    restored = TrialRNN(85, 4, 85)
    restored.load_state_dict(state)


def test_spike_rate_estimate_uses_only_supplied_training_blocks_and_clamps_silence():
    blocks = [type("Block", (), {"counts": np.array([[0, 2], [0, 0]])})(),
              type("Block", (), {"counts": np.array([[0, 4]])})()]
    rates, bias = estimate_spike_rates(blocks)
    assert rates == pytest.approx([1e-6, 2.0])
    assert bias == pytest.approx(np.log([1e-6, 2.0]))


def test_constant_rate_validation_scores_with_training_mean_without_validation_leakage():
    train = [type("Block", (), {"counts": np.array([[1.], [3.]])})()]
    validation = [type("Block", (), {"counts": np.array([[100.]])})()]
    expected = 2.0 - 100.0 * np.log(2.0) + math.lgamma(101.0)
    assert constant_rate_validation_nll(train, validation) == pytest.approx(expected)


def test_poisson_factorial_offset_accepts_materialized_data_tuple():
    from scipy.special import gammaln
    from jango_rnn.training import _poisson_factorial_offset
    xs = [torch.log1p(torch.tensor([[0., 1.], [2., 3.]]))]
    assert _poisson_factorial_offset((xs, [])) == pytest.approx(
        float(gammaln(np.array([0., 1., 2., 3.]) + 1).mean()))


def test_reconstruction_fit_accepts_validation_tensor_bundle():
    block = type("Block", (), {"counts": np.ones((2, 85), dtype=np.int64),
                               "targets": None, "target_mask": None})()
    _, history, _ = fit_model([block], [block], "reconstruction", 4, 42, epochs=0)
    assert history == []


def test_merge_manifest_points_to_new_reconstruction_and_reused_behavior_checkpoint(tmp_path):
    import json
    from jango_rnn.reconstruction_followup import merge_behavior_manifest

    rec_dir, old_dir = tmp_path / "new", tmp_path / "old"
    (rec_dir / "fold-00").mkdir(parents=True)
    (old_dir / "cells").mkdir(parents=True)
    (rec_dir / "fold-00" / "reconstruction.pt").write_bytes(b"new")
    (old_dir / "cells" / "behavior.pt").write_bytes(b"saved")
    rec = {"recording": "day0", "recording_sha256": "h", "manifest_id": "m",
           "unit_ids": list(range(85)), "input_size": 85, "bin_width_s": .02,
           "outer_folds": [0], "widths": [4], "seeds": [42], "candidate_epochs": 400,
           "cells": [{"outer_fold": 0, "width": 4, "seed": 42,
             "selected_epochs": {"reconstruction": 400}, "checkpoints": {
               "reconstruction": {"path": "fold-00/reconstruction.pt"}}}]}
    old = {"candidate_epochs": 100, "cells": [{"outer_fold": 0, "width": 4, "seed": 42,
             "selected_epochs": {"behavior": 80}, "checkpoints": {
               "behavior": {"path": "cells/behavior.pt"}}}]}
    (rec_dir / "manifest.json").write_text(json.dumps(rec))
    (old_dir / "manifest.json").write_text(json.dumps(old))
    merged_path = tmp_path / "merged.json"
    merged = merge_behavior_manifest(rec_dir / "manifest.json", old_dir / "manifest.json", merged_path)
    cell = merged["cells"][0]
    assert (merged_path.parent / cell["checkpoints"]["reconstruction"]["path"]).read_bytes() == b"new"
    assert (merged_path.parent / cell["checkpoints"]["behavior"]["path"]).read_bytes() == b"saved"
    assert cell["selected_epochs"]["behavior"] == 80


def test_reconstruction_followup_cli_exposes_cloud_input_and_output_paths(tmp_path):
    from jango_rnn.reconstruction_followup import build_parser

    args = build_parser().parse_args([
        "--mode", "fit-and-merge", "--repo-root", str(tmp_path / "repo"),
        "--spike-datasets", str(tmp_path / "spike_datasets"),
        "--data-root", str(tmp_path / "data"),
        "--behavior-manifest", str(tmp_path / "behavior.json"),
        "--output", str(tmp_path / "artifacts"),
        "--outer-folds", "1", "--widths", "8", "--seeds", "135",
    ])
    assert args.repo_root == tmp_path / "repo"
    assert args.spike_datasets == tmp_path / "spike_datasets"
    assert args.data_root == tmp_path / "data"
    assert args.behavior_manifest == tmp_path / "behavior.json"
    assert args.output == tmp_path / "artifacts"
    assert args.outer_folds == [1]
    assert args.widths == [8]
    assert args.seeds == [135]
