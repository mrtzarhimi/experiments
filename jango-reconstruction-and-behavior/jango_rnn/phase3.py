"""Frozen-encoder readouts and cross-arm latent probes for Jango Phase 3."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .training import TrialRNN, estimate_spike_rates

ARMS = ("reconstruction", "behavior")
DAYK_DEFAULT = (
    "Jango_20150731_001", "Jango_20150809_001", "Jango_20150827_001",
    "Jango_20150908_001", "Jango_20151029_001", "Jango_20151102_001",
)
CALIBRATION_EPOCHS = 30


def validate_day0_manifest(manifest, preflight, recording_sha256, split_id, base_dir):
    """Validate complete declared Phase 2 cells and their two checkpoint contracts."""
    if manifest.get("recording") != preflight.get("day0"):
        raise ValueError("Day-0 manifest recording identity does not match preflight")
    if manifest.get("recording_sha256") != recording_sha256:
        raise ValueError("Day-0 recording identity hash does not match preflight")
    if manifest.get("manifest_id") != split_id:
        raise ValueError("Day-0 split ID does not match preflight")
    units = preflight.get("shared_unit_ids_day0_order")
    if not units or manifest.get("unit_ids") != units:
        raise ValueError("Day-0 electrode order does not match preflight")
    if manifest.get("input_size") != len(units):
        raise ValueError("Day-0 input dimension does not match electrode coverage")
    folds, widths, seeds = (manifest.get(k) for k in ("outer_folds", "widths", "seeds"))
    if not all(isinstance(v, list) and v for v in (folds, widths, seeds)):
        raise ValueError("Day-0 manifest must declare nonempty folds, widths, and seeds")
    expected = {(f, w, s) for f in folds for w in widths for s in seeds}
    cells, seen = manifest.get("cells"), set()
    if not isinstance(cells, list):
        raise ValueError("Day-0 manifest has no cell coverage")
    for cell in cells:
        key = (cell.get("outer_fold"), cell.get("width"), cell.get("seed"))
        if key not in expected or key in seen:
            raise ValueError("Day-0 manifest has invalid or duplicate cell coverage")
        seen.add(key)
        checkpoints = cell.get("checkpoints")
        if not isinstance(checkpoints, dict):
            raise ValueError(f"cell {key} is missing both arm checkpoints")
        for arm in ARMS:
            entry = checkpoints.get(arm)
            if not isinstance(entry, dict) or not entry.get("path"):
                raise ValueError(f"cell {key} is missing {arm} checkpoint")
            dims = entry.get("model_dimensions", {})
            output = len(units) if arm == "reconstruction" else 2
            want = {"input": len(units), "hidden_layers": [64, 32],
                    "bottleneck": cell["width"], "output": output}
            if dims != want:
                raise ValueError(f"cell {key} {arm} checkpoint dimensions do not match {want}")
            path = (Path(base_dir) / entry["path"]).resolve()
            if not path.is_file():
                raise ValueError(f"cell {key} {arm} checkpoint is missing: {path}")
            entry["_resolved_path"] = str(path)
    missing = expected - seen
    if missing:
        raise ValueError(f"Day-0 manifest cell coverage is incomplete: {sorted(missing)}")
    return sorted(cells, key=lambda c: (c["outer_fold"], c["width"], c["seed"]))


def affine_ridge(x, y, penalty=1e-3):
    """Fit affine multi-output ridge; the intercept is centered and unpenalized."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) == 0:
        raise ValueError("ridge inputs must be nonempty paired matrices")
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - xm, y - ym
    gram = xc.T @ xc / len(x) + float(penalty) * np.eye(x.shape[1])
    weight = np.linalg.solve(gram, xc.T @ yc / len(x))
    bias = ym - xm @ weight
    return weight.astype(np.float32), bias.astype(np.float32)


def fit_whitened_probe(source, target):
    """Fit source-to-target affine least squares after held-in target SVD whitening."""
    source, target = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or len(source) != len(target) or len(source) < 2:
        raise ValueError("probe inputs must be paired latent matrices with at least two rows")
    target_mean = target.mean(axis=0)
    centered = target - target_mean
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    if singular.size == 0 or singular[0] <= 0:
        raise ValueError("target latent space has zero rank")
    keep = singular >= 1e-6 * singular[0]
    basis = vt[keep].T
    # Unit-variance whitening under population covariance.
    scale = singular[keep] / np.sqrt(len(target))
    whitened = centered @ basis / scale
    design = np.column_stack((source, np.ones(len(source))))
    coef, *_ = np.linalg.lstsq(design, whitened, rcond=None)
    return {"weight": coef[:-1].astype(np.float32), "bias": coef[-1].astype(np.float32),
            "target_mean": target_mean.astype(np.float32),
            "target_basis": basis.astype(np.float32),
            "target_scale": scale.astype(np.float32),
            "singular_values": singular.astype(np.float32), "rank": int(keep.sum()),
            "source_mean": source.mean(axis=0).astype(np.float32)}


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_model(checkpoint, arm, device="cpu"):
    dims = checkpoint["model_dimensions"]
    model = TrialRNN(dims["input"], dims["bottleneck"], dims["output"])
    state = torch.load(checkpoint["_resolved_path"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("encoder parameters were not frozen")
    return model


def _latent_trials(model, blocks):
    """Encode whole trials, then trim every padded result to its true length."""
    result = []
    for start in range(0, len(blocks), 32):
        batch = blocks[start:start + 32]
        xs = [torch.from_numpy(np.log1p(np.asarray(b.counts, dtype=np.float32))) for b in batch]
        if any(x.shape[0] == 0 for x in xs):
            raise ValueError("empty trial encountered during encoding")
        lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
        padded = pad_sequence(xs, batch_first=True)
        with torch.inference_mode():
            encoded = model.encode(padded, lengths)
        result.extend(encoded[i, :int(n)].cpu().numpy().astype(np.float32)
                      for i, n in enumerate(lengths))
    return result


def _flatten(trials):
    return np.concatenate(trials, axis=0) if trials else np.empty((0, 0), dtype=np.float32)


def _targets(blocks):
    ys, valid = [], []
    for b in blocks:
        if b.targets is None or b.target_mask is None:
            raise ValueError("held-in behavior targets were not materialized")
        y = np.asarray(b.targets, dtype=np.float32)
        mask = np.asarray(b.target_mask, dtype=bool)
        if y.ndim != 2 or y.shape[1] != 2 or mask.shape != y.shape:
            raise ValueError("force targets must contain two masked axes")
        ok = mask.all(axis=1) & np.isfinite(y).all(axis=1)
        ys.append(np.nan_to_num(y))
        valid.append(ok)
    return ys, valid


def _latent_scale(trials):
    x = _flatten(trials)
    if not len(x):
        raise ValueError("held-in role has no latent bins")
    return x.mean(0), np.maximum(x.std(0), 1e-6)


def _force_scale(targets, masks):
    vals = [y[m] for y, m in zip(targets, masks) if m.any()]
    if not vals:
        raise ValueError("held-in role has no bins with both force axes observed")
    y = np.concatenate(vals)
    return y.mean(0), np.maximum(y.std(0), 1e-6)


def _scaled(trials, mean, std):
    return [(x - mean) / std for x in trials]


def _save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _calibrate(weight, bias, xs, ys, masks, force_mean, force_std, *, seed):
    """Train a fresh affine copy for the specified 30 epochs; inputs are fixed."""
    layer = nn.Linear(weight.shape[0], weight.shape[1])
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(weight.T.copy()))
        layer.bias.copy_(torch.from_numpy(bias.copy()))
    initial = {k: v.detach().clone() for k, v in layer.state_dict().items()}
    optimizer = torch.optim.Adam(layer.parameters(), lr=1e-3)
    x_t = [torch.from_numpy(x.astype(np.float32)) for x in xs]
    y_t = [torch.from_numpy(((y - force_mean) / force_std).astype(np.float32)) for y in ys]
    m_t = [torch.from_numpy(m) for m in masks]
    records = []
    for epoch in range(CALIBRATION_EPOCHS):
        order = list(range(len(xs)))
        random.Random(seed + epoch).shuffle(order)
        total, nrows = 0.0, 0
        for start in range(0, len(order), 32):
            indexes = order[start:start + 32]
            xb = pad_sequence([x_t[i] for i in indexes], batch_first=True)
            yb = pad_sequence([y_t[i] for i in indexes], batch_first=True)
            mb = pad_sequence([m_t[i] for i in indexes], batch_first=True,
                              padding_value=False)
            lengths = torch.tensor([len(x_t[i]) for i in indexes])
            mb &= torch.arange(xb.shape[1])[None, :] < lengths[:, None]
            if not mb.any():
                continue
            pred = layer(xb)
            loss = (pred - yb).square().mean(-1)[mb].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            count = int(mb.sum())
            total += float(loss.detach()) * count
            nrows += count
        if nrows == 0:
            raise ValueError("calibration has no paired observed force rows")
        records.append({"epoch": epoch + 1, "loss": total / nrows,
                        "observed_bins": nrows})
    return layer.weight.detach().cpu().numpy().T.copy(), layer.bias.detach().cpu().numpy().copy(), records, initial


def _load_inputs(preflight_path, manifest_path, data_root, package_root):
    # Resolve the companion package here, before importing any of its public APIs.
    # This keeps every CLI that shares the loader independent of PYTHONPATH.
    package_src = str((Path(package_root) / "src").resolve())
    if package_src not in sys.path:
        sys.path.insert(0, package_src)
    from spike_datasets.xds import discover_sessions, inspect_session, read_span
    from spike_datasets.binning import plan_view
    from spike_datasets.splits import load_manifest
    from spike_datasets.evaluation import open_experiment

    preflight = json.loads(Path(preflight_path).read_text())
    phase2 = json.loads(Path(manifest_path).read_text())
    records = {r["session_id"]: r for r in preflight["recordings"]}
    sources = {s.session_id: s for s in discover_sessions(data_root, "jango", revision="local")}
    day0 = preflight["day0"]
    if day0 not in sources or day0 not in records:
        raise ValueError("preflight Day-0 recording is absent from the local data root")
    source0 = sources[day0]
    if Path(records[day0]["path"]).resolve() != Path(source0.path).resolve():
        raise ValueError("Day-0 recording path does not match preflight")
    if _sha256(source0.path) != records[day0]["sha256"]:
        raise ValueError("Day-0 recording contents do not match preflight identity")
    meta0 = inspect_session(source0)
    view0 = plan_view(meta0, mode="trial", bin_width_s=preflight["bin_width_s"])
    split0 = load_manifest(json.dumps(records[day0]["split_manifest"]), view0)
    validate_day0_manifest(phase2, preflight, records[day0]["sha256"],
                           split0.manifest_id, Path(manifest_path).resolve().parent)
    return preflight, phase2, records, sources, source0, meta0, view0, split0, read_span, open_experiment


def _read_heldin(experiment, source, read_span, unit_ids, unit_order):
    """Use the public refit API and materialize exactly its held-in trial blocks."""
    selection = experiment.lock_selection({"noise_factor": 0.0})
    fit = experiment.refit_data(selection, noise_seed=42, with_behavior=True)
    from spike_datasets.binning import materialize
    columns = [unit_order.index(unit) for unit in unit_ids]
    reader = lambda span, *, with_behavior: read_span(source, span, with_behavior=with_behavior)
    view_data = materialize(experiment.view, experiment.outer_fold.fit_group_ids,
                            reader, with_behavior=True)
    blocks = [replace(b, counts=b.counts[:, columns]) for b in view_data.blocks]
    flattened = np.concatenate([b.counts for b in blocks], axis=0)
    if not np.array_equal(flattened, fit.clean_counts[:, columns]):
        raise RuntimeError("held-in trial block order differs from Experiment.refit_data")
    if sum(len(b.counts) for b in blocks) != len(fit.clean_counts):
        raise RuntimeError("held-in trial boundaries do not cover the refit rows")
    return blocks


def _readouts_for_day0(blocks, cell):
    targets, masks = _targets(blocks)
    force_mean, force_std = _force_scale(targets, masks)
    result = {}
    encoders, latents = {}, {}
    for arm in ARMS:
        ckpt = cell["checkpoints"][arm]
        model = _load_model(ckpt, arm)
        encoders[arm] = model
        z = _latent_trials(model, blocks)
        zmean, zstd = _latent_scale(z)
        standardized = _scaled(z, zmean, zstd)
        rows_x = np.concatenate([x[m] for x, m in zip(standardized, masks) if m.any()])
        rows_y = np.concatenate([((y - force_mean) / force_std)[m]
                                 for y, m in zip(targets, masks) if m.any()])
        weight, bias = affine_ridge(rows_x, rows_y, penalty=1e-3)
        result[arm] = {"weight": weight, "bias": bias, "latent_mean": zmean,
                       "latent_std": zstd}
        latents[arm] = z
    return result, {"mean": force_mean, "std": force_std}, encoders, latents, targets, masks


def _jsonable_probe(probe):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in probe.items()}


def fit_readouts(preflight_path: Path, day0_manifest_path: Path, output: Path,
                 data_root: Path, package_root: Path, sessions=None):
    """Build Phase 3 artifacts; never call Experiment.score or touch its holdouts."""
    sys.path.insert(0, str(Path(package_root) / "src"))
    (preflight, phase2, records, sources, source0, meta0, view0, split0,
     read_span, open_experiment) = _load_inputs(preflight_path, day0_manifest_path,
                                                data_root, package_root)
    requested = list(sessions) if sessions else list(preflight.get("dayk", DAYK_DEFAULT))
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("session subset must be nonempty and unique")
    unknown = set(requested) - set(preflight.get("dayk", ()))
    if unknown:
        raise ValueError(f"unknown Day-K sessions: {sorted(unknown)}")
    if any(s not in sources or s not in records for s in requested):
        raise ValueError("a requested Day-K recording is absent from local data or preflight")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    unit_ids = preflight["shared_unit_ids_day0_order"]
    completed = []
    for cell in phase2["cells"]:
        fold = int(cell["outer_fold"])
        exp0 = open_experiment(source0, view0, split0, fold)
        blocks0 = _read_heldin(exp0, source0, read_span, unit_ids, meta0.unit_ids)
        readouts, force_scaler, encoders0, latents0, _, _ = _readouts_for_day0(blocks0, cell)
        # Simple Day-0 constant-rate spike baseline, in fixed electrode order.
        baseline, baseline_log = estimate_spike_rates(blocks0)
        base = Path("day0") / f"fold-{fold:02d}" / f"width-{cell['width']}" / f"seed-{cell['seed']}"
        _save_arrays(output / base / "readouts.npz", **{
            f"{arm}_{key}": val for arm, data in readouts.items() for key, val in data.items()
        }, force_mean=force_scaler["mean"], force_std=force_scaler["std"],
            spike_mean_count=baseline, spike_log_rate=baseline_log)
        day0_artifact = (base / "readouts.npz").as_posix()
        probe0 = {"reconstruction_to_behavior": _jsonable_probe(
            fit_whitened_probe(_flatten(latents0["reconstruction"]),
                               _flatten(latents0["behavior"]))),
                  "behavior_to_reconstruction": _jsonable_probe(
            fit_whitened_probe(_flatten(latents0["behavior"]),
                               _flatten(latents0["reconstruction"])))}
        (output / base / "probes.json").write_text(json.dumps(probe0, indent=2) + "\n")
        for session in requested:
            record = records[session]
            source = sources[session]
            meta = __import__("spike_datasets.xds", fromlist=["inspect_session"]).inspect_session(source)
            if record.get("session_id") != source.session_id:
                raise ValueError(f"preflight recording identity mismatch for {session}")
            if Path(record["path"]).resolve() != Path(source.path).resolve():
                raise ValueError(f"{session} recording path does not match preflight")
            if _sha256(source.path) != record["sha256"]:
                raise ValueError(f"{session} recording contents do not match preflight identity")
            if any(unit not in meta.unit_ids for unit in unit_ids):
                raise ValueError(f"{session} is missing a shared electrode")
            if [u for u in meta.unit_ids if u in set(unit_ids)] != unit_ids:
                raise ValueError(f"{session} shared electrode order differs from Day-0")
            view = __import__("spike_datasets.binning", fromlist=["plan_view"]).plan_view(
                meta, mode="trial", bin_width_s=preflight["bin_width_s"])
            split = __import__("spike_datasets.splits", fromlist=["load_manifest"]).load_manifest(
                json.dumps(record["split_manifest"]), view)
            if fold >= len(split.outer_folds):
                raise ValueError(f"{session} has no outer fold {fold}")
            exp = open_experiment(source, view, split, fold)
            blocks = _read_heldin(exp, source, read_span, unit_ids, meta.unit_ids)
            latents = {arm: _latent_trials(_load_model(cell["checkpoints"][arm], arm), blocks)
                       for arm in ARMS}
            targets, masks = _targets(blocks)
            calibrated = {}
            cell_base = Path(session) / f"fold-{fold:02d}" / f"width-{cell['width']}" / f"seed-{cell['seed']}"
            cal_records = {}
            for arm in ARMS:
                d0 = readouts[arm]
                xs = _scaled(latents[arm], d0["latent_mean"], d0["latent_std"])
                w0, b0 = d0["weight"].copy(), d0["bias"].copy()
                w1, b1, history, initial = _calibrate(
                    w0, b0, xs, targets, masks, force_scaler["mean"], force_scaler["std"],
                    seed=1000 + fold * 17 + int(cell["seed"]))
                if len(history) != CALIBRATION_EPOCHS or [h["epoch"] for h in history] != list(range(1, 31)):
                    raise RuntimeError("calibration did not complete exactly 30 epochs")
                if not torch.equal(initial["weight"], torch.from_numpy(w0.T.copy())) or not torch.equal(initial["bias"], torch.from_numpy(b0.copy())):
                    raise RuntimeError("calibration did not start from an unchanged Day-0 readout")
                calibrated[arm] = (w1, b1)
                cal_records[arm] = history
            _save_arrays(output / cell_base / "readouts.npz", **{
                f"{arm}_zero_weight": readouts[arm]["weight"] for arm in ARMS
            }, **{f"{arm}_zero_bias": readouts[arm]["bias"] for arm in ARMS},
                **{f"{arm}_adapted_weight": calibrated[arm][0] for arm in ARMS},
                **{f"{arm}_adapted_bias": calibrated[arm][1] for arm in ARMS},
                force_mean=force_scaler["mean"], force_std=force_scaler["std"],
                **{f"{arm}_latent_mean": readouts[arm]["latent_mean"] for arm in ARMS},
                **{f"{arm}_latent_std": readouts[arm]["latent_std"] for arm in ARMS})
            probe = {"reconstruction_to_behavior": _jsonable_probe(
                fit_whitened_probe(_flatten(latents["reconstruction"]), _flatten(latents["behavior"]))),
                     "behavior_to_reconstruction": _jsonable_probe(
                fit_whitened_probe(_flatten(latents["behavior"]), _flatten(latents["reconstruction"])))}
            (output / cell_base / "probes.json").write_text(json.dumps(probe, indent=2) + "\n")
            (output / cell_base / "calibration.json").write_text(json.dumps({
                "epochs": CALIBRATION_EPOCHS, "optimizer": "Adam", "learning_rate": 1e-3,
                "batch_trials": 32, "arms": cal_records,
            }, indent=2) + "\n")
            completed.append({"session": session, "outer_fold": fold, "width": cell["width"],
                              "seed": cell["seed"], "artifacts": {
                                  "day0_readouts_and_spike_baseline": day0_artifact,
                                  "readouts": (cell_base / "readouts.npz").as_posix(),
                                  "probes": (cell_base / "probes.json").as_posix(),
                                  "calibration": (cell_base / "calibration.json").as_posix()},
                              "split_id": split.manifest_id})
        # Day-0 artifact index is retained once per cell and the two frozen models
        # are still eval-only; no encoder parameters participate in calibration.
        if any(p.requires_grad for model in encoders0.values() for p in model.parameters()):
            raise RuntimeError("frozen Day-0 encoder acquired trainable parameters")

    result = {"schema_version": 1, "phase": 3, "status": "complete",
              "preflight": str(Path(preflight_path).resolve()),
              "day0_manifest": str(Path(day0_manifest_path).resolve()),
              "day0_recording": preflight["day0"], "day0_split_id": split0.manifest_id,
              "sessions": requested, "calibration_epochs": CALIBRATION_EPOCHS,
              "readout_penalty": 1e-3, "outer_holdout_access": False,
              "cells": completed}
    manifest_path = output / "manifest.json"
    temp_path = output / ".manifest.json.tmp"
    temp_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temp_path.replace(manifest_path)
    return result


def main():
    parser = argparse.ArgumentParser(description="Fit frozen-encoder Jango Phase 3 readouts")
    parser.add_argument("--preflight", type=Path, default=Path("runs/phase1/preflight.json"))
    parser.add_argument("--day0-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/phase3"))
    parser.add_argument("--sessions", nargs="+", help="Day-K session subset (default: all six)")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get(
        "JANGO_DATA_ROOT", "/mnt/projects/second_stunt/spike_datasets/data/real/jango")))
    parser.add_argument("--spike-datasets", type=Path, default=Path(os.environ.get(
        "SPIKE_DATASETS_PATH", "/mnt/projects/second_stunt/spike_datasets")))
    args = parser.parse_args()
    result = fit_readouts(args.preflight, args.day0_manifest, args.output_dir,
                          args.data_root, args.spike_datasets, args.sessions)
    print(f"Phase 3 complete: {args.output_dir / 'manifest.json'} ({len(result['cells'])} cells)")


if __name__ == "__main__":
    main()
