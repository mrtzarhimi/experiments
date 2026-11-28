"""Nested training and artifact writing for Phase 2 Jango RNN baselines."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

SEEDS = (42, 7, 135, 2026, 1010)
WIDTHS = (4, 8, 16)


class TrialRNN(nn.Module):
    """Unidirectional tanh recurrent encoder with an affine output head."""
    def __init__(self, input_size: int, hidden: int, output_size: int):
        super().__init__()
        self.rnn1 = nn.RNN(input_size, 64, nonlinearity="tanh", batch_first=True)
        self.rnn2 = nn.RNN(64, 32, nonlinearity="tanh", batch_first=True)
        self.rnn3 = nn.RNN(32, hidden, nonlinearity="tanh", batch_first=True)
        self.head = nn.Linear(hidden, output_size)

    def forward(self, x, lengths):
        # Packing excludes padded rows; each trial starts with zero recurrent state.
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                                    enforce_sorted=False)
        y, _ = self.rnn1(packed); y, _ = self.rnn2(y); y, _ = self.rnn3(y)
        y, _ = nn.utils.rnn.pad_packed_sequence(y, batch_first=True)
        return self.head(y)


def _tensors(blocks, behavior=False):
    xs, ys = [], []
    for block in blocks:
        x = np.log1p(np.asarray(block.counts, dtype=np.float32))
        xs.append(torch.from_numpy(x))
        if behavior:
            if block.targets is None or block.target_mask is None:
                raise ValueError("behavior targets were not materialized")
            y = np.asarray(block.targets, dtype=np.float32)
            mask = np.asarray(block.target_mask, dtype=bool)
            # A target row is eligible only when both force axes are observed.
            ys.append((torch.from_numpy(np.nan_to_num(y)), torch.from_numpy(mask.all(axis=1))))
    if not xs:
        raise ValueError("training role has no trials")
    return xs, ys


def _scale(ys):
    valid = [y[m] for y, m in ys if m.any()]
    if not valid:
        raise ValueError("training role has no observed force targets")
    a = torch.cat(valid)
    mean, std = a.mean(0), a.std(0, unbiased=False).clamp_min(1e-6)
    return mean, std


def _batches(xs, ys, indices, batch_size, shuffle, rng):
    order = list(indices)
    if shuffle:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        ix = order[start:start + batch_size]
        x = pad_sequence([xs[i] for i in ix], batch_first=True)
        lengths = torch.tensor([len(xs[i]) for i in ix], dtype=torch.long)
        mask = torch.arange(x.shape[1])[None, :] < lengths[:, None]
        target = None
        if ys:
            yy = pad_sequence([ys[i][0] for i in ix], batch_first=True)
            mm = pad_sequence([ys[i][1] for i in ix], batch_first=True, padding_value=False)
            target = (yy, mm & mask)
        yield x, lengths, mask, target


def _epoch(model, data, optimizer, arm, scaler=None, train=True):
    xs, ys = data
    rng = np.random.default_rng(19)
    model.train(train)
    total, denom = 0., 0
    for x, lengths, mask, target in _batches(xs, ys, range(len(xs)), 32, train, rng):
        with torch.set_grad_enabled(train):
            pred = model(x, lengths)
            if arm == "reconstruction":
                # Positive rates, with the affine head parameterizing log rate.
                log_rate = pred.clamp(-12, 12)
                counts = torch.expm1(x).clamp_min(0)
                loss = (torch.exp(log_rate) - counts * log_rate)[mask].mean()
            else:
                yy, observed = target
                mean, std = scaler
                truth = (yy - mean) / std
                loss = ((pred - truth).square().mean(-1))[observed].mean()
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        n = int(mask.sum())
        total += float(loss.detach()) * n
        denom += n
    return total / max(1, denom)


def fit_model(train_blocks, validation_blocks, arm, width, seed, epochs=100):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    train = _tensors(train_blocks, arm == "behavior")
    val = _tensors(validation_blocks, arm == "behavior")
    scaler = _scale(train[1]) if arm == "behavior" else None
    model = TrialRNN(train[0][0].shape[1], width, 85 if arm == "reconstruction" else 2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for _ in range(epochs):
        _epoch(model, train, opt, arm, scaler, True)
        history.append(_epoch(model, val, opt, arm, scaler, False))
    return model, history, scaler


def select_epoch(inner_pairs, arm, width, seed):
    """Choose 1..100 by the average validation loss of both nested folds."""
    histories = []
    for train_blocks, validation_blocks in inner_pairs:
        _, history, _ = fit_model(train_blocks, validation_blocks, arm, width, seed, 100)
        histories.append(history)
    means = np.mean(np.asarray(histories), axis=0)
    # np.argmin returns the first minimum, implementing the earlier-epoch tie break.
    return int(np.argmin(means)) + 1, means.tolist()


def refit_and_save(train_blocks, arm, width, seed, epochs, output, provenance):
    """Refit on all outer held-in trials and persist Phase 3 inputs."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    train = _tensors(train_blocks, arm == "behavior")
    scaler = _scale(train[1]) if arm == "behavior" else None
    model = TrialRNN(train[0][0].shape[1], width, 85 if arm == "reconstruction" else 2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        _epoch(model, train, opt, arm, scaler, True)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{arm}.pt"
    torch.save(model.state_dict(), path)
    return {**provenance, "arm": arm, "width": width, "seed": seed,
            "selected_epoch": epochs, "state": path.name,
            "force_mean": scaler[0].tolist() if scaler else None,
            "force_std": scaler[1].tolist() if scaler else None}


def _blocks(data):
    # Materialized package blocks are already in planned group/trial order. Check
    # their flattening against the clean role API before training.
    return list(data.blocks)


def run_smoke(preflight_path: Path, data_root: Path, package_root: Path, output: Path):
    sys.path.insert(0, str(package_root / "src"))
    from spike_datasets.xds import discover_sessions, inspect_session
    from spike_datasets.binning import plan_view
    from spike_datasets.splits import load_manifest
    from spike_datasets.evaluation import open_experiment
    from spike_datasets.binning import materialize
    from spike_datasets.xds import read_span
    manifest_json = json.loads(preflight_path.read_text())
    rec = manifest_json["recordings"][0]
    source = next(s for s in discover_sessions(data_root, "jango", revision="local") if s.session_id == rec["session_id"])
    meta = inspect_session(source)
    view = plan_view(meta, mode="trial", bin_width_s=manifest_json["bin_width_s"])
    manifest = load_manifest(json.dumps(rec["split_manifest"]), view)
    output.mkdir(parents=True, exist_ok=True)
    # Reduced run: one outer fold, first inner split, width 4, seed 42, one epoch.
    exp = open_experiment(source, view, manifest, 0)
    inner = exp.outer_fold.inner_folds[0]
    reader = lambda span, *, with_behavior: read_span(source, span, with_behavior=with_behavior)
    fit_view = materialize(view, inner.fit_group_ids, reader, with_behavior=True)
    val_view = materialize(view, inner.validation_group_ids, reader, with_behavior=True)
    fit_blocks, val_blocks = _blocks(fit_view), _blocks(val_view)
    columns = [meta.unit_ids.index(unit) for unit in manifest_json["shared_unit_ids_day0_order"]]
    fit_blocks = [replace(b, counts=b.counts[:, columns]) for b in fit_blocks]
    val_blocks = [replace(b, counts=b.counts[:, columns]) for b in val_blocks]
    clean = exp.inner_data(0, noise_factor=0.0, noise_seed=42, with_behavior=True)
    for blocks, flattened in ((fit_blocks, clean.fit.clean_counts[:, columns]),
                              (val_blocks, clean.validation.clean_counts[:, columns])):
        planned = np.concatenate([b.counts for b in blocks], axis=0)
        if not np.array_equal(planned, flattened):
            raise RuntimeError("planned block order differs from flattened dataset rows")
    provenance = {"session_id": source.session_id, "manifest_id": manifest.manifest_id,
                  "outer_fold": 0, "inner_fold": 0, "width": 4, "seed": 42,
                  "epochs": 1, "arms": {}}
    for arm in ("reconstruction", "behavior"):
        model, losses, scaler = fit_model(fit_blocks, val_blocks, arm, 4, 42, epochs=1)
        state_path = output / f"{arm}.pt"
        torch.save(model.state_dict(), state_path)
        provenance["arms"][arm] = {"validation_loss": losses[0], "state": state_path.name,
                                    "force_mean": scaler[0].tolist() if scaler else None,
                                    "force_std": scaler[1].tolist() if scaler else None}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main():
    p = argparse.ArgumentParser(description="Run reduced Phase 2 Day-0 smoke training")
    p.add_argument("--preflight", type=Path, default=Path("runs/phase1/preflight.json"))
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("JANGO_DATA_ROOT", "/mnt/projects/second_stunt/spike_datasets/data/real/jango")))
    p.add_argument("--spike-datasets", type=Path, default=Path(os.environ.get("SPIKE_DATASETS_PATH", "/mnt/projects/second_stunt/spike_datasets")))
    p.add_argument("--run-dir", type=Path, default=Path("runs/phase2-smoke"))
    a = p.parse_args()
    result = run_smoke(a.preflight, a.data_root, a.spike_datasets, a.run_dir)
    print(f"Smoke complete: {a.run_dir / 'provenance.json'} ({', '.join(result['arms'])})")

if __name__ == "__main__": main()
