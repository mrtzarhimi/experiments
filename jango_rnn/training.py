"""Nested training and artifact writing for Phase 2 Jango RNN baselines."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from scipy.special import gammaln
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

    def encode(self, x, lengths):
        """Return the actual final-layer d-dimensional bottleneck sequence."""
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                                    enforce_sorted=False)
        y, _ = self.rnn1(packed); y, _ = self.rnn2(y); y, _ = self.rnn3(y)
        return nn.utils.rnn.pad_packed_sequence(y, batch_first=True)[0]

    def forward(self, x, lengths):
        return self.head(self.encode(x, lengths))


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


def _scale(ys, role="training"):
    valid = [y[m] for y, m in ys if m.any()]
    if not valid:
        raise ValueError(f"{role} role has no observed force targets")
    a = torch.cat(valid)
    mean, std = a.mean(0), a.std(0, unbiased=False).clamp_min(1e-6)
    return mean, std


def estimate_spike_rates(blocks, floor=1e-6):
    """Estimate per-electrode mean counts from exactly the supplied training rows."""
    counts = [np.asarray(block.counts, dtype=np.float64) for block in blocks]
    if not counts or any(x.ndim != 2 for x in counts):
        raise ValueError("spike-rate estimate requires nonempty 2-D training blocks")
    rates = np.concatenate(counts, axis=0).mean(axis=0)
    rates = np.maximum(rates, float(floor))
    return rates, np.log(rates)


def _poisson_factorial_offset(data):
    """Constant full-Poisson-NLL term for already materialized data."""
    xs, _ = data
    counts = np.concatenate([torch.expm1(x).numpy().astype(np.float64) for x in xs], axis=0)
    return float(gammaln(counts + 1).mean())


def constant_rate_validation_nll(train_blocks, validation_blocks):
    """Score the training-only per-electrode rate baseline on paired validation rows."""
    rates, log_rates = estimate_spike_rates(train_blocks)
    truth = np.concatenate([np.asarray(block.counts, dtype=np.float64)
                            for block in validation_blocks], axis=0)
    if truth.ndim != 2 or truth.shape[1] != len(rates) or not len(truth):
        raise ValueError("validation counts must pair with the training electrodes")
    nll = np.exp(log_rates)[None, :] - truth * log_rates[None, :] + gammaln(truth + 1)
    return float(nll.mean())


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
    device = next(model.parameters()).device
    total = torch.zeros((), dtype=torch.float64, device=device) if device.type == "cuda" else 0.
    denom = 0
    for x, lengths, mask, target in _batches(xs, ys, range(len(xs)), 32, train, rng):
        x = x.to(device)
        mask = mask.to(device)
        if target is not None:
            target = tuple(value.to(device) for value in target)
        if scaler is not None:
            scaler = tuple(value.to(device) for value in scaler)
        with torch.set_grad_enabled(train):
            pred = model(x, lengths)
            if arm == "reconstruction":
                # Positive rates, with the affine head parameterizing log rate.
                log_rate = pred.clamp(-12, 12)
                counts = torch.expm1(x).clamp_min(0)
                loss = (torch.exp(log_rate) - counts * log_rate)[mask].mean()
            else:
                yy, observed = target
                n = int(observed.sum())
                if n == 0:
                    continue
                mean, std = scaler
                truth = (yy - mean) / std
                loss = ((pred - truth).square().mean(-1))[observed].mean()
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        n = int(mask.sum()) if arm == "reconstruction" else int(target[1].sum())
        if device.type == "cuda":
            total += loss.detach().to(torch.float64) * n
        else:
            total += float(loss.detach()) * n
        denom += n
    if denom == 0:
        raise ValueError(f"{arm} role has no eligible observed rows")
    return float(total.cpu()) / denom if device.type == "cuda" else total / denom


def _sync_device(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit_model(train_blocks, validation_blocks, arm, width, seed, epochs=100,
              rate_bias=False, device="cpu"):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    train = _tensors(train_blocks, arm == "behavior")
    val = _tensors(validation_blocks, arm == "behavior")
    scaler = _scale(train[1], "training") if arm == "behavior" else None
    poisson_offset = _poisson_factorial_offset(val) if arm == "reconstruction" else 0.0
    if arm == "behavior":
        _scale(val[1], "validation")
    device = torch.device(device)
    model = TrialRNN(train[0][0].shape[1], width, 85 if arm == "reconstruction" else 2).to(device)
    if arm == "reconstruction" and rate_bias:
        _, bias = estimate_spike_rates(train_blocks)
        with torch.no_grad():
            model.head.bias.copy_(torch.as_tensor(bias, dtype=model.head.bias.dtype))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for _ in range(epochs):
        _epoch(model, train, opt, arm, scaler, True)
        score = _epoch(model, val, opt, arm, scaler, False) + poisson_offset
        if not np.isfinite(score):
            raise ValueError("validation history contains a nonfinite loss")
        history.append(score)
    return model, history, scaler


def select_epoch_details(inner_pairs, arm, width, seed, candidate_epochs=100,
                         rate_bias=False, device="cpu"):
    """Choose the earliest minimum mean validation-loss epoch over both folds."""
    histories = []
    for train_blocks, validation_blocks in inner_pairs:
        _, history, _ = fit_model(train_blocks, validation_blocks, arm, width, seed,
                                  candidate_epochs, rate_bias=rate_bias, device=device)
        if not np.isfinite(history).all():
            raise ValueError("validation history contains a nonfinite loss")
        histories.append(history)
    means = np.mean(np.asarray(histories), axis=0)
    # np.argmin returns the first minimum, implementing the earlier-epoch tie break.
    return int(np.argmin(means)) + 1, means.tolist(), [h for h in histories]


def select_epoch(inner_pairs, arm, width, seed, candidate_epochs=100,
                 rate_bias=False, device="cpu"):
    epoch, mean, _ = select_epoch_details(inner_pairs, arm, width, seed,
                                          candidate_epochs, rate_bias, device)
    return epoch, mean


def refit_and_save(train_blocks, arm, width, seed, epochs, output, provenance,
                   rate_bias=False, device="cpu"):
    """Refit on all outer held-in trials and persist Phase 3 inputs."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    train = _tensors(train_blocks, arm == "behavior")
    scaler = _scale(train[1], "refit") if arm == "behavior" else None
    device = torch.device(device)
    model = TrialRNN(train[0][0].shape[1], width, 85 if arm == "reconstruction" else 2).to(device)
    spike_rates = spike_bias = None
    if arm == "reconstruction" and rate_bias:
        spike_rates, spike_bias = estimate_spike_rates(train_blocks)
        with torch.no_grad():
            model.head.bias.copy_(torch.as_tensor(spike_bias, dtype=model.head.bias.dtype))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        _epoch(model, train, opt, arm, scaler, True)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{arm}.pt"
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, path)
    return {**provenance, "arm": arm, "width": width, "seed": seed,
            "selected_epoch": epochs, "state": path.name,
            "rate_bias": bool(rate_bias),
            "spike_rate_mean": spike_rates.tolist() if spike_rates is not None else None,
            "spike_log_rate": spike_bias.tolist() if spike_bias is not None else None,
            "force_mean": scaler[0].tolist() if scaler else None,
            "force_std": scaler[1].tolist() if scaler else None}


def _blocks(data):
    # Materialized package blocks are already in planned group/trial order. Check
    # their flattening against the clean role API before training.
    return list(data.blocks)


def _role_blocks(experiment, group_ids, reader, columns):
    from spike_datasets.binning import materialize
    view_data = materialize(experiment.view, group_ids, reader, with_behavior=True)
    blocks = [replace(block, counts=block.counts[:, columns]) for block in view_data.blocks]
    return blocks


def _verify_role(blocks, flattened, columns, label):
    planned = np.concatenate([b.counts for b in blocks], axis=0) if blocks else np.empty((0, len(columns)))
    if not np.array_equal(planned, flattened[:, columns]):
        raise RuntimeError(f"planned block order differs from {label} rows")


def _load_day0(preflight_path, data_root, package_root):
    sys.path.insert(0, str(package_root / "src"))
    from spike_datasets.xds import discover_sessions, inspect_session, read_span
    from spike_datasets.binning import plan_view
    from spike_datasets.splits import load_manifest
    from spike_datasets.evaluation import open_experiment
    payload = json.loads(preflight_path.read_text())
    record = payload["recordings"][0]
    source = next(s for s in discover_sessions(data_root, "jango", revision="local")
                  if s.session_id == record["session_id"])
    meta = inspect_session(source)
    view = plan_view(meta, mode="trial", bin_width_s=payload["bin_width_s"])
    manifest = load_manifest(json.dumps(record["split_manifest"]), view)
    columns = [meta.unit_ids.index(unit) for unit in payload["shared_unit_ids_day0_order"]]
    return payload, source, meta, view, manifest, columns, read_span, open_experiment


def fit_day0(preflight_path: Path, data_root: Path, package_root: Path, output: Path,
             outer_folds=(0, 1, 2), widths=WIDTHS, seeds=SEEDS,
             candidate_epochs=100, arms=("reconstruction", "behavior"),
             reconstruction_rate_bias=False, device="cpu", timing=None,
             fixed_refit_epochs=None):
    """Nested Day-0 selection and outer held-in refits; holdouts stay closed."""
    payload, source, meta, view, manifest, columns, read_span, open_experiment = _load_day0(
        preflight_path, data_root, package_root)
    output.mkdir(parents=True, exist_ok=True)
    cells = []
    for fold in outer_folds:
        exp = open_experiment(source, view, manifest, int(fold))
        reader = lambda span, *, with_behavior: read_span(source, span, with_behavior=with_behavior)
        inner_roles = []
        for inner_index in range(len(exp.outer_fold.inner_folds)):
            pair = exp.inner_data(inner_index, noise_factor=0.0,
                                  noise_seed=42, with_behavior=True)
            inner = exp.outer_fold.inner_folds[inner_index]
            fit_blocks = _role_blocks(exp, inner.fit_group_ids, reader, columns)
            val_blocks = _role_blocks(exp, inner.validation_group_ids, reader, columns)
            _verify_role(fit_blocks, pair.fit.clean_counts, columns, "inner-fit")
            _verify_role(val_blocks, pair.validation.clean_counts, columns, "inner-validation")
            inner_roles.append((fit_blocks, val_blocks))
            print(f"Prepared inner roles: outer={fold} inner={inner_index}", flush=True)
        selection = exp.lock_selection({"noise_factor": 0.0})
        refit = exp.refit_data(selection, noise_seed=42, with_behavior=True)
        refit_blocks = _role_blocks(exp, exp.outer_fold.fit_group_ids, reader, columns)
        _verify_role(refit_blocks, refit.clean_counts, columns, "outer-refit")
        for width in widths:
            for seed in seeds:
                cell = {"outer_fold": int(fold), "width": int(width), "seed": int(seed),
                        "selected_epochs": {}, "checkpoints": {}}
                for arm in arms:
                    _sync_device(device)
                    fit_started = time.perf_counter()
                    epoch, mean_history, fold_histories = select_epoch_details(
                        inner_roles, arm, int(width), int(seed), candidate_epochs,
                        rate_bias=(arm == "reconstruction" and reconstruction_rate_bias),
                        device=device)
                    print(f"Selected epoch: outer={fold} width={width} seed={seed} arm={arm} epoch={epoch}/{candidate_epochs}", flush=True)
                    relpath = Path(f"fold-{fold:02d}") / f"width-{width}" / f"seed-{seed}" / f"{arm}.pt"
                    provenance = {"session_id": source.session_id,
                                  "manifest_id": manifest.manifest_id,
                                  "outer_fold": int(fold), "unit_ids": [payload["shared_unit_ids_day0_order"][i] for i in range(len(columns))]}
                    refit_epochs = int(fixed_refit_epochs or epoch)
                    details = refit_and_save(refit_blocks, arm, int(width), int(seed), refit_epochs,
                                             output / relpath.parent, provenance,
                                             rate_bias=(arm == "reconstruction" and reconstruction_rate_bias),
                                             device=device)
                    # Ensure unique filename and retain selection diagnostics.
                    saved = output / relpath.parent / details["state"]
                    if saved != output / relpath:
                        saved.rename(output / relpath)
                    _sync_device(device)
                    if timing is not None:
                        timing.append({"seconds": time.perf_counter() - fit_started,
                                       "selection_epochs": int(candidate_epochs) * len(inner_roles),
                                       "refit_epochs": refit_epochs, "arm": arm,
                                       "outer_fold": int(fold), "width": int(width),
                                       "seed": int(seed)})
                    cell["selected_epochs"][arm] = epoch
                    cell.setdefault("refit_epochs", {})[arm] = refit_epochs
                    cell.setdefault("budget_limited", {})[arm] = epoch == candidate_epochs
                    cell["checkpoints"][arm] = {"path": relpath.as_posix(),
                        "model_dimensions": {"input": len(columns), "hidden_layers": [64, 32],
                                             "bottleneck": int(width),
                                             "output": 85 if arm == "reconstruction" else 2},
                        "validation_mean_loss": mean_history,
                        "validation_histories_by_inner_fold": fold_histories,
                        "validation_constant_rate_nll_by_inner_fold": (
                            [constant_rate_validation_nll(train_blocks, val_blocks)
                             for train_blocks, val_blocks in inner_roles]
                            if arm == "reconstruction" else None),
                        "rate_bias": details["rate_bias"],
                        "spike_rate_mean": details["spike_rate_mean"],
                        "spike_log_rate": details["spike_log_rate"],
                        "force_mean": details["force_mean"], "force_std": details["force_std"]}
                    print(f"Refit complete: outer={fold} width={width} seed={seed} arm={arm}", flush=True)
                cells.append(cell)
    result = {"schema_version": 1, "recording": source.session_id,
              "recording_sha256": next(r["sha256"] for r in payload["recordings"] if r["session_id"] == source.session_id),
              "manifest_id": manifest.manifest_id, "unit_ids": payload["shared_unit_ids_day0_order"],
              "input_size": len(columns), "bin_width_s": payload["bin_width_s"],
              "outer_folds": list(map(int, outer_folds)), "widths": list(map(int, widths)),
              "seeds": list(map(int, seeds)), "candidate_epochs": int(candidate_epochs),
              "arms": list(arms), "cells": cells}
    (output / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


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
    p = argparse.ArgumentParser(description="Fit nested Day-0 Jango RNN baselines")
    p.add_argument("--preflight", type=Path, default=Path("runs/phase1/preflight.json"))
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("JANGO_DATA_ROOT", "/mnt/projects/second_stunt/spike_datasets/data/real/jango")))
    p.add_argument("--spike-datasets", type=Path, default=Path(os.environ.get("SPIKE_DATASETS_PATH", "/mnt/projects/second_stunt/spike_datasets")))
    p.add_argument("--run-dir", type=Path, default=Path("runs/phase2-day0"))
    p.add_argument("--outer-folds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--candidate-epochs", type=int, default=100)
    p.add_argument("--arms", nargs="+", choices=("reconstruction", "behavior"),
                   default=["reconstruction", "behavior"])
    p.add_argument("--reconstruction-rate-bias", action="store_true",
                   help="initialize reconstruction head bias from inner training split rates")
    a = p.parse_args()
    if a.candidate_epochs < 1 or any(w < 1 for w in a.widths) or any(s < 0 for s in a.seeds):
        p.error("epochs and widths must be positive; seeds must be nonnegative")
    result = fit_day0(a.preflight, a.data_root, a.spike_datasets, a.run_dir,
                      a.outer_folds, a.widths, a.seeds, a.candidate_epochs, a.arms,
                      a.reconstruction_rate_bias)
    print(f"Fit complete: {a.run_dir / 'manifest.json'} ({len(result['cells'])} cells)")

if __name__ == "__main__": main()
