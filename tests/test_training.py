import numpy as np
import pytest
import torch

from jango_rnn.training import TrialRNN, _epoch, fit_model, select_epoch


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
