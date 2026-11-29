"""Force-only latent prediction using frozen reconstruction encoders."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .phase3 import _load_inputs, _load_model, _sha256
from .scoring import _decode_flat, _encode_flat, force_metrics, poisson_sufficient


def _sync_device(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(torch.device(device))


def make_force_rows(trials, masks, trial_ids=None):
    """Create [Fx,Fy] windows ending at t, retaining only fully observed windows."""
    rows, ids = [], []
    trial_ids = list(range(len(trials))) if trial_ids is None else list(trial_ids)
    for force, mask, tid in zip(trials, masks, trial_ids):
        force, mask = np.asarray(force, float), np.asarray(mask, bool)
        if force.ndim != 2 or force.shape[1] != 2 or mask.shape != force.shape:
            raise ValueError("each force trial and mask must have shape (bins, 2)")
        for t in range(4, len(force)):
            window = force[t-4:t+1]
            if mask[t-4:t+1].all() and np.isfinite(window).all():
                rows.append(window.reshape(-1)); ids.append((int(tid), t))
    return np.asarray(rows, float).reshape(-1, 10), np.asarray(ids, dtype=np.int64).reshape(-1, 2)


def make_aligned_rows(neural_trials, force_trials, masks, trial_ids):
    """Build neural/force rows once, preserving protocol trial IDs and bin order."""
    if not (len(neural_trials) == len(force_trials) == len(masks) == len(trial_ids)):
        raise ValueError("neural, force, mask, and trial ID lists must align")
    xs, ys, ids = [], [], []
    for neural, force, mask, tid in zip(neural_trials, force_trials, masks, trial_ids):
        neural, force = np.asarray(neural), np.asarray(force)
        target, row_ids = make_force_rows([force], [mask], [tid])
        if len(neural) != len(force):
            raise ValueError("neural and force trial lengths differ")
        for row, (trial_id, bin_id) in zip(target, row_ids):
            xs.append(neural[bin_id]); ys.append(row); ids.append((trial_id, bin_id))
    width = np.asarray(neural_trials[0]).shape[1] if neural_trials else 0
    return (np.asarray(xs, dtype=float).reshape(-1, width),
            np.asarray(ys, dtype=float).reshape(-1, 10),
            np.asarray(ids, dtype=np.int64).reshape(-1, 2))


@dataclass
class ForcePCA:
    mean: np.ndarray
    scale: np.ndarray
    pca_mean: np.ndarray
    components: np.ndarray

    def transform(self, x):
        return ((np.asarray(x, float) - self.mean) / self.scale - self.pca_mean) @ self.components.T

    def inverse(self, z):
        return ((np.asarray(z) @ self.components + self.pca_mean) * self.scale) + self.mean


def fit_transform(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 10 or len(x) < 5:
        raise ValueError("PCA fit requires at least five 10-value training rows")
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    standardized = (x - mean) / scale
    pmean = standardized.mean(0)
    _, _, vt = np.linalg.svd(standardized - pmean, full_matrices=False)
    return ForcePCA(mean, scale, pmean, vt[:4])


def score_r2(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    den = ((y-y.mean(0))**2).sum()
    return float(1 - ((y-pred)**2).sum()/den) if den else float("nan")


def fit_ridge(x, y, alpha):
    x, y = np.asarray(x, float), np.asarray(y, float)
    xm, ym = x.mean(0), y.mean(0)
    w = np.linalg.solve((x-xm).T @ (x-xm) + alpha*np.eye(x.shape[1]), (x-xm).T @ (y-ym))
    return w, ym-xm@w


def predict_mlp(weights, x):
    hidden = np.tanh(np.asarray(x) @ weights["mlp_hidden_weight"] + weights["mlp_hidden_bias"])
    return hidden @ weights["mlp_output_weight"] + weights["mlp_output_bias"]


def fit_mlp(x, y, *, seed, epochs, weight_decay, validation=None, device="cpu", timings=None):
    """Fit a 32-unit tanh mapper and fold its training-only scaling into the first layer."""
    device = torch.device(device)
    if timings is not None:
        _sync_device(device)
        started = time.perf_counter()
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
    features = torch.as_tensor((x - mean) / scale, dtype=torch.float32, device=device)
    targets = torch.as_tensor(y, dtype=torch.float32, device=device)
    with torch.random.fork_rng(devices=[device.index or torch.cuda.current_device()] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, y.shape[1])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    if validation is not None:
        val_x, val_y = validation
        val_features = torch.as_tensor((val_x - mean) / scale, dtype=torch.float32, device=device)
    history = []
    for _ in range(epochs):
        for indices in torch.randperm(len(features), generator=generator).split(128):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(features[indices]), targets[indices])
            loss.backward()
            optimizer.step()
        if validation is not None:
            with torch.inference_mode():
                history.append(score_r2(val_y, model(val_features).detach().cpu().numpy()))
    weight = model[0].weight.detach().cpu().numpy().T / scale[:, None]
    result = {
        "mlp_hidden_weight": weight,
        "mlp_hidden_bias": model[0].bias.detach().cpu().numpy() - mean @ weight,
        "mlp_output_weight": model[2].weight.detach().cpu().numpy().T.copy(),
        "mlp_output_bias": model[2].bias.detach().cpu().numpy().copy(),
    }
    if timings is not None:
        _sync_device(device)
        timings.append({"seconds": time.perf_counter() - started, "epochs": int(epochs)})
    return result, history


def nested_fit(train_trials, validation_trials, alphas=(1e-4, 1e-2, 1., 100.)):
    """Each trial is (neural, force, force_mask, trial_id); nested pairs are supplied by caller."""
    train = make_aligned_rows(*zip(*train_trials))
    validation = make_aligned_rows(*zip(*validation_trials))
    transform, scores, pca_r2, _ = _validate_mappers(train, validation, alphas)
    alpha = float(alphas[int(np.argmax(scores))])
    weight, bias = fit_ridge(train[0], transform.transform(train[1]), alpha)
    return {"transform": transform, "weight": weight, "bias": bias, "alpha": alpha,
            "validation_r2": max(scores), "validation_scores": scores,
            "validation_ids": validation[2], "training_ids": train[2],
            "pca_reconstruction_r2": pca_r2}


def _validate_mappers(train, validation, alphas, *, seed=42, mlp_epochs=0, weight_decays=(),
                      device="cpu", timings=None):
    x_train, f_train, _ = train
    x_val, f_val, _ = validation
    transform = fit_transform(f_train)
    y_train, y_val = transform.transform(f_train), transform.transform(f_val)
    scores = []
    for alpha in alphas:
        weight, bias = fit_ridge(x_train, y_train, alpha)
        scores.append(score_r2(y_val, x_val @ weight + bias))
    histories = [fit_mlp(x_train, y_train, seed=seed, epochs=mlp_epochs, weight_decay=decay,
                         validation=(x_val, y_val), device=device, timings=timings)[1]
                for decay in weight_decays]
    if not np.isfinite(scores).all() or not np.isfinite(histories).all():
        raise ValueError("mapper selection requires finite inner-validation scores")
    return transform, scores, score_r2(f_val, transform.inverse(y_val)), histories


def _scoring_rows(clean, view, group_ids, encoder, columns, device="cpu"):
    groups = set(group_ids)
    blocks = [(group.group_id, block) for group in view.groups if group.group_id in groups
              for block in group.blocks]
    spans = tuple(span for _, block in blocks for span in block.spans)
    group_order = tuple(group for group, block in blocks for _ in block.spans)
    if not spans or spans != clean.spans or group_order != clean.group_ids:
        raise ValueError("protocol rows do not match the trial plan")
    if clean.targets is None or clean.target_mask is None:
        raise ValueError("force-latent scoring requires measured force")
    lengths = [len(block.spans) for _, block in blocks]
    trial_ids = [block.trial_id for _, block in blocks]
    counts = clean.clean_counts[:, columns]
    neural = _encode_flat(encoder, counts, lengths, device=device)
    boundaries = np.cumsum(lengths)[:-1]
    rows = make_aligned_rows(np.split(neural, boundaries), np.split(clean.targets, boundaries),
                             np.split(clean.target_mask, boundaries), trial_ids)
    if len(rows[0]) == 0:
        raise ValueError("split role has no complete force windows")
    return rows, counts, lengths


def _score_comparison(cells, sources, records, preflight, open_experiment, output, label,
                      device="cpu", timing=None):
    from spike_datasets.binning import plan_view
    from spike_datasets.splits import load_manifest
    from spike_datasets.xds import inspect_session

    units = preflight["shared_unit_ids_day0_order"]
    sessions = {}
    for session in [preflight["day0"], *preflight["dayk"]]:
        source, record = sources[session], records[session]
        if (Path(source.path).resolve() != Path(record["path"]).resolve()
                or _sha256(source.path) != record["sha256"]):
            raise ValueError(f"recording identity differs from preflight: {session}")
        meta = inspect_session(source)
        columns = [meta.unit_ids.index(unit) for unit in units]
        view = plan_view(meta, mode="trial", bin_width_s=preflight["bin_width_s"])
        split = load_manifest(json.dumps(record["split_manifest"]), view)
        sessions[session] = (source, view, split, columns)

    results = {"label": label, "status": "complete", "day0": [], "dayk": []}
    for cell, base, selected in cells:
        fold, width, seed = (cell[key] for key in ("outer_fold", "width", "seed"))
        encoder = _load_model(cell["checkpoints"]["reconstruction"], "reconstruction", device=device)
        with np.load(base / "artifacts.npz", allow_pickle=False) as arrays:
            fitted = dict(arrays)
        transform = ForcePCA(fitted["force_mean"], fitted["force_scale"], fitted["pca_mean"],
                             fitted["components"])
        for session, (source, view, split, columns) in sessions.items():
            exp = open_experiment(source, view, split, fold)
            selection = exp.lock_selection(selected)

            def score(clean):
                (neural, force, ids), counts, lengths = _scoring_rows(
                    clean, view, exp.outer_fold.held_out_group_ids, encoder, columns, device=device)
                latent = transform.transform(force)
                current_force = force[:, -2:]
                mask = np.ones_like(current_force, dtype=bool)
                model_spikes, baseline_spikes = poisson_sufficient(
                    counts, _decode_flat(encoder, counts, lengths, device=device), fitted["spike_log_rate"])
                result = {
                    "session": session, "outer_fold": fold, "width": width, "seed": seed,
                    "split_id": split.manifest_id, "n_rows": len(ids),
                    "force_pca_reference": force_metrics(current_force,
                                                         transform.inverse(latent)[:, -2:], mask),
                    "spike_reconstruction": {"model": model_spikes, "constant_rate": baseline_spikes},
                }
                predictions = {"ridge": neural @ fitted["weight"] + fitted["bias"],
                               "mlp": predict_mlp(fitted, neural)}
                for name, prediction in predictions.items():
                    if not np.isfinite(prediction).all():
                        raise ValueError(f"{name} produced nonfinite predictions for {session}")
                    residual = np.square(latent - prediction).sum(axis=0)
                    total = np.square(latent - latent.mean(axis=0)).sum(axis=0)
                    result[name] = {
                        "latent": {
                            "multivariate_r2": float(1 - residual.sum() / total.sum()) if total.sum() else None,
                            "per_component_r2": [float(1 - e / t) if t else None for e, t in zip(residual, total)],
                            "ss_res": residual.tolist(), "ss_total": total.tolist(),
                        },
                        "force": force_metrics(current_force, transform.inverse(prediction)[:, -2:], mask),
                    }
                for kind, pooled, per_dimension in (
                    ("latent", "multivariate_r2", "per_component_r2"),
                    ("force", "variance_weighted_r2", "per_axis_r2"),
                ):
                    ridge, mlp = (result[name][kind] for name in ("ridge", "mlp"))
                    a, b = ridge[pooled], mlp[pooled]
                    result[f"{kind}_r2_mlp_minus_ridge"] = b - a if None not in (a, b) else None
                    result[f"{per_dimension}_mlp_minus_ridge"] = [
                        b - a if None not in (a, b) else None
                        for a, b in zip(ridge[per_dimension], mlp[per_dimension], strict=True)
                    ]
                return result, ids

            result, row_ids = exp.score(selection, score, with_behavior=True).value
            row_path = base / f"score-{session}-row-ids.npy"
            np.save(row_path, row_ids, allow_pickle=False)
            result["row_ids"] = str(row_path.relative_to(output))
            results["day0" if session == preflight["day0"] else "dayk"].append(result)
    if timing is not None:
        _sync_device(device)
        timing["scoring_seconds"] = time.perf_counter() - timing.pop("_scoring_started")
    scores_path = output / "scores.json"
    temporary = scores_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    temporary.replace(scores_path)
    return results


def run(preflight_path, manifest_path, data_root, package_root, output, *,
        compare=False, mlp_epochs=100, label="force-latent-comparison", device="cpu",
        timings=None, fixed_work=False):
    if compare and mlp_epochs < 1:
        raise ValueError("MLP candidate epochs must be positive")
    (preflight, phase2, records, sources, source0, meta0, view0, split0,
     _, open_experiment) = _load_inputs(preflight_path, manifest_path, data_root, package_root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    columns = [meta0.unit_ids.index(unit) for unit in preflight["shared_unit_ids_day0_order"]]
    alphas = (1e-4, 1e-2, 1., 100.)
    weight_decays = (0., 1e-3) if compare else ()
    cells, prepared = [], []
    for cell in phase2["cells"]:
        fold, width, seed = (cell[key] for key in ("outer_fold", "width", "seed"))
        exp = open_experiment(source0, view0, split0, fold)
        encoder = _load_model(cell["checkpoints"]["reconstruction"], "reconstruction", device=device)
        inner_ridge, inner_mlp, inner_pca = [], [], []
        row_ids = {}
        for i, inner in enumerate(exp.outer_fold.inner_folds):
            pair = exp.inner_data(i, noise_factor=0., noise_seed=42, with_behavior=True)
            train, _, _ = _scoring_rows(pair.fit, view0, inner.fit_group_ids, encoder, columns,
                                        device=device)
            validation, _, _ = _scoring_rows(pair.validation, view0, inner.validation_group_ids,
                                             encoder, columns, device=device)
            _, scores, pca_r2, histories = _validate_mappers(
                train, validation, alphas, seed=seed, mlp_epochs=mlp_epochs,
                weight_decays=weight_decays, device=device, timings=timings)
            inner_ridge.append(scores)
            inner_pca.append(pca_r2)
            inner_mlp.append(histories)
            row_ids.update({f"inner_{i}_fit": train[2], f"inner_{i}_validation": validation[2]})

        mean_scores = np.mean(inner_ridge, axis=0)
        selected_index = int(np.argmax(mean_scores))
        alpha = alphas[selected_index]
        selected = {"noise_factor": 0., "ridge_alpha": alpha}
        if compare:
            mean_history = np.mean(inner_mlp, axis=0)
            epoch_index, decay_index = np.unravel_index(np.argmax(mean_history.T), mean_history.T.shape)
            selected.update(mlp_epochs=int(epoch_index) + 1, mlp_weight_decay=weight_decays[decay_index])
        heldin = exp.refit_data(exp.lock_selection(selected), noise_seed=42, with_behavior=True)
        (neural, force, row_ids["outer_heldin"]), counts, _ = _scoring_rows(
            heldin, view0, exp.outer_fold.fit_group_ids, encoder, columns, device=device)
        transform = fit_transform(force)
        latent = transform.transform(force)
        weight, bias = fit_ridge(neural, latent, alpha)
        arrays = {"weight": weight, "bias": bias, "force_mean": transform.mean,
                  "force_scale": transform.scale, "pca_mean": transform.pca_mean,
                  "components": transform.components}
        summary = {
            "outer_fold": fold, "width": width, "seed": seed, "session_id": source0.session_id,
            "split_id": split0.manifest_id, "selected_alpha": alpha,
            "inner_validation_r2": [max(scores) for scores in inner_ridge],
            "inner_validation_r2_at_selected_alpha": [scores[selected_index] for scores in inner_ridge],
            "inner_mean_r2_by_alpha": dict(zip(map(str, alphas), mean_scores.tolist())),
            "inner_force_pca_reconstruction_r2": inner_pca,
            "outer_holdout_access": False, "selection": "two inner validation folds",
        }
        if compare:
            refit_epochs = mlp_epochs if fixed_work else selected["mlp_epochs"]
            mapper, _ = fit_mlp(neural, latent, seed=seed, epochs=refit_epochs,
                                weight_decay=selected["mlp_weight_decay"], device=device,
                                timings=timings)
            arrays.update(mapper, spike_log_rate=np.log(np.maximum(counts.mean(axis=0), 1e-6)))
            summary["mlp"] = {"selected_epochs": selected["mlp_epochs"],
                              "refit_epochs": refit_epochs,
                              "selected_weight_decay": selected["mlp_weight_decay"],
                              "candidate_epochs": mlp_epochs, "candidate_weight_decays": weight_decays,
                              "inner_validation_r2": inner_mlp}
        base = output / f"fold-{fold:02d}-width-{width}-seed-{seed}"
        base.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(base / "artifacts.npz", **arrays)
        np.savez_compressed(base / "row_ids.npz", **row_ids)
        (base / "provenance.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        cells.append(summary)
        if compare:
            prepared.append((cell, base, selected))

    result = {"phase": "force-latent", "status": "complete", "cells": cells,
              "outer_holdout_access": False}
    (output / "manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if compare:
        score_timing = {}
        if timings is not None:
            _sync_device(device)
            score_timing["_scoring_started"] = time.perf_counter()
        _score_comparison(prepared, sources, records, preflight, open_experiment, output, label,
                          device=device, timing=score_timing if timings is not None else None)
        if timings is not None:
            (output / "benchmark-timing.json").write_text(
                json.dumps(score_timing, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description="Fit force-latent mappers and optionally score a paired comparison")
    parser.add_argument("--preflight", type=Path, default=Path("runs/phase1/preflight.json"))
    parser.add_argument("--day0-manifest", type=Path, default=Path("runs/phase2-day0/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/projects/second_stunt/spike_datasets/data/real/jango"))
    parser.add_argument("--spike-datasets", type=Path, default=Path("/mnt/projects/second_stunt/spike_datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/force-latent"))
    parser.add_argument("--compare", action="store_true", help="fit ridge and MLP, then score Day-0 and zero-shot Day-K")
    parser.add_argument("--mlp-epochs", type=int, default=100, help="maximum MLP epochs for inner-fold selection")
    parser.add_argument("--label", default="force-latent-comparison")
    args = parser.parse_args()
    run(args.preflight, args.day0_manifest, args.data_root, args.spike_datasets, args.output_dir,
        compare=args.compare, mlp_epochs=args.mlp_epochs, label=args.label)


if __name__ == "__main__":
    main()
