"""Inference-only held-out scoring for completed Jango Phase 3 studies."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.special import gammaln
from torch.nn.utils.rnn import pad_sequence

from .phase3 import ARMS, _load_model, _sha256, validate_day0_manifest


def _resolve(base, value):
    path = (Path(base) / value).resolve()
    if not path.is_file():
        raise ValueError(f"required artifact is missing: {path}")
    return path


def _validate_probe_shapes(probe, width, cell_key, label):
    fields = ("weight", "bias", "target_mean", "target_basis", "target_scale", "singular_values", "rank")
    if not all(k in probe for k in fields):
        raise ValueError(f"{label} probe artifact is incomplete for {cell_key}")
    weight, bias = np.asarray(probe["weight"]), np.asarray(probe["bias"])
    mean, basis = np.asarray(probe["target_mean"]), np.asarray(probe["target_basis"])
    scale, singular = np.asarray(probe["target_scale"]), np.asarray(probe["singular_values"])
    rank = int(probe["rank"])
    if (weight.ndim != 2 or weight.shape[0] != width or basis.shape != (width, rank) or
            weight.shape[1] != rank or bias.shape != (rank,) or mean.shape != (width,) or
            scale.shape != (rank,) or singular.ndim != 1 or singular.size < rank or
            rank < 1 or np.any(scale <= 0) or not all(np.isfinite(a).all() for a in
                (weight, bias, mean, basis, scale, singular))):
        raise ValueError(f"{label} probe dimensions are invalid for {cell_key}")


def validate_phase3_contract(phase3, manifest_path, preflight, phase2,
                             recording_sha256, day0_split_id):
    """Validate all declared Phase 3 cells and artifacts without reading signals."""
    if phase3.get("phase") != 3 or phase3.get("status") != "complete":
        raise ValueError("Phase 3 manifest is not complete")
    if phase3.get("outer_holdout_access") is not False:
        raise ValueError("Phase 3 manifest has an incompatible holdout-access marker")
    base = Path(manifest_path).resolve().parent
    if (base / phase3.get("preflight", "")).resolve() != Path(preflight["_path"]).resolve():
        raise ValueError("Phase 3 preflight reference does not match")
    if (base / phase3.get("day0_manifest", "")).resolve() != Path(preflight["_day0_manifest_path"]).resolve():
        raise ValueError("Phase 3 Day-0 manifest reference does not match")
    if phase3.get("day0_recording") != preflight.get("day0") or phase3.get("day0_split_id") != day0_split_id:
        raise ValueError("Phase 3 Day-0 identity or split does not match")
    units = preflight.get("shared_unit_ids_day0_order")
    if not units or phase2.get("unit_ids") != units:
        raise ValueError("Phase 2 electrode order does not match preflight")
    phases = phase2["cells"]
    sessions = phase3.get("sessions")
    if not isinstance(sessions, list) or not sessions or len(sessions) != len(set(sessions)):
        raise ValueError("Phase 3 must declare unique nonempty Day-K sessions")
    expected = {(s, int(c["outer_fold"]), int(c["width"]), int(c["seed"]))
                for s in sessions for c in phases}
    cells, seen = phase3.get("cells"), set()
    if not isinstance(cells, list):
        raise ValueError("Phase 3 has no cell coverage")
    day0_by_key = {(int(c["outer_fold"]), int(c["width"]), int(c["seed"])): c for c in phases}
    for cell in cells:
        key = (cell.get("session"), cell.get("outer_fold"), cell.get("width"), cell.get("seed"))
        if key not in expected or key in seen:
            raise ValueError("Phase 3 has invalid or duplicate cell coverage")
        seen.add(key)
        if cell.get("split_id") is None:
            raise ValueError(f"Phase 3 cell {key} has no split ID")
        arts = cell.get("artifacts", {})
        required = ("day0_readouts_and_spike_baseline", "readouts", "probes", "calibration")
        if any(not arts.get(k) for k in required):
            raise ValueError(f"Phase 3 cell {key} is missing a fit artifact")
        paths = {k: _resolve(base, arts[k]) for k in required}
        width = int(cell["width"])
        source_key = (int(cell["outer_fold"]), int(cell["width"]), int(cell["seed"]))
        if source_key not in day0_by_key:
            raise ValueError(f"Phase 3 cell {key} has no Phase 2 source cell")
        expected_d0 = (base / _resolve(base, arts["day0_readouts_and_spike_baseline"]).relative_to(base))
        # All Day-K sessions for one cell must point to the same Day-0 artifacts.
        for other in cells:
            if (other.get("outer_fold"), other.get("width"), other.get("seed")) == source_key:
                other_path = (base / other.get("artifacts", {}).get(
                    "day0_readouts_and_spike_baseline", "__missing__")).resolve()
                if other_path != expected_d0:
                    raise ValueError("shared Day-0 artifact references disagree")
        try:
            with np.load(paths["day0_readouts_and_spike_baseline"], allow_pickle=False) as arrays:
                needed = {f"{arm}_{part}" for arm in ARMS for part in
                          ("weight", "bias", "latent_mean", "latent_std")}
                needed |= {"force_mean", "force_std", "spike_mean_count", "spike_log_rate"}
                if not needed.issubset(arrays.files):
                    raise ValueError(f"Day-0 readout artifact is incomplete for {key}")
                if arrays["force_mean"].shape != (2,) or arrays["force_std"].shape != (2,):
                    raise ValueError(f"Day-0 force scaler has invalid dimensions for {key}")
                if arrays["spike_mean_count"].shape != (len(units),):
                    raise ValueError(f"Day-0 spike baseline has invalid electrode coverage for {key}")
                if arrays["spike_log_rate"].shape != (len(units),):
                    raise ValueError(f"Day-0 spike baseline log rates have invalid coverage for {key}")
                for arm in ARMS:
                    if arrays[f"{arm}_weight"].shape != (width, 2) or arrays[f"{arm}_bias"].shape != (2,):
                        raise ValueError(f"Day-0 force readout dimensions are invalid for {key}")
                    if arrays[f"{arm}_latent_mean"].shape != (width,) or arrays[f"{arm}_latent_std"].shape != (width,):
                        raise ValueError(f"Day-0 latent scaler dimensions are invalid for {key}")
                    if (np.any(arrays[f"{arm}_latent_std"] <= 0) or
                            not np.isfinite(arrays[f"{arm}_latent_mean"]).all() or
                            not np.isfinite(arrays[f"{arm}_latent_std"]).all() or
                            not np.isfinite(arrays[f"{arm}_weight"]).all() or
                            not np.isfinite(arrays[f"{arm}_bias"]).all()):
                        raise ValueError(f"Day-0 readout parameters are invalid for {key}")
                if np.any(arrays["force_std"] <= 0) or not np.isfinite(arrays["force_std"]).all():
                    raise ValueError(f"Day-0 force scaler is invalid for {key}")
                if not np.isfinite(arrays["force_mean"]).all():
                    raise ValueError(f"Day-0 force scaler is invalid for {key}")
            d0_probe_path = paths["day0_readouts_and_spike_baseline"].with_name("probes.json")
            if not d0_probe_path.is_file():
                raise ValueError(f"Day-0 probe artifact is missing for {key}")
            d0_probe = json.loads(d0_probe_path.read_text())
            for direction in ("reconstruction_to_behavior", "behavior_to_reconstruction"):
                _validate_probe_shapes(d0_probe.get(direction, {}), width, key, "Day-0")
            with np.load(paths["readouts"], allow_pickle=False) as arrays:
                needed = {f"{arm}_{mode}_{part}" for arm in ARMS for mode in
                          ("zero", "adapted") for part in ("weight", "bias")}
                needed |= {"force_mean", "force_std"}
                if not needed.issubset(arrays.files):
                    raise ValueError(f"Day-K readout artifact is incomplete for {key}")
                for arm in ARMS:
                    for mode in ("zero", "adapted"):
                        if arrays[f"{arm}_{mode}_weight"].shape != (width, 2) or arrays[f"{arm}_{mode}_bias"].shape != (2,):
                            raise ValueError(f"Day-K force readout dimensions are invalid for {key}")
                        if not np.isfinite(arrays[f"{arm}_{mode}_weight"]).all() or not np.isfinite(arrays[f"{arm}_{mode}_bias"]).all():
                            raise ValueError(f"Day-K force readout parameters are invalid for {key}")
                with np.load(paths["day0_readouts_and_spike_baseline"], allow_pickle=False) as d0_arrays:
                    if not np.array_equal(arrays["force_mean"], d0_arrays["force_mean"]) or not np.array_equal(arrays["force_std"], d0_arrays["force_std"]):
                        raise ValueError(f"Day-K force scaler differs from Day-0 for {key}")
            probe = json.loads(paths["probes"].read_text())
            for direction in ("reconstruction_to_behavior", "behavior_to_reconstruction"):
                _validate_probe_shapes(probe.get(direction, {}), width, key, "Day-K")
            calibration = json.loads(paths["calibration"].read_text())
            if calibration.get("epochs") != 30 or set(calibration.get("arms", {})) != set(ARMS) or any(
                    len(calibration["arms"][arm]) != 30 or
                    [r.get("epoch") for r in calibration["arms"][arm]] != list(range(1, 31))
                    for arm in ARMS):
                raise ValueError(f"Day-K calibration artifact is incomplete for {key}")
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid Phase 3 artifact for {key}: {exc}") from exc
    missing = expected - seen
    if missing:
        raise ValueError(f"Phase 3 cell coverage is incomplete: {sorted(missing)}")
    return sorted(cells, key=lambda c: (c["session"], c["outer_fold"], c["width"], c["seed"]))


def force_metrics(target, prediction, mask):
    target, prediction, mask = np.asarray(target, float), np.asarray(prediction, float), np.asarray(mask, bool)
    if target.shape != prediction.shape or target.shape != mask.shape or target.ndim != 2 or target.shape[1] != 2:
        raise ValueError("force target, prediction, and mask must be paired two-axis matrices")
    valid = mask.all(axis=1) & np.isfinite(target).all(axis=1) & np.isfinite(prediction).all(axis=1)
    y, p = target[valid], prediction[valid]
    if not len(y):
        return {"n_rows": 0, "per_axis_r2": [None, None], "variance_weighted_r2": None}
    ss_res = ((y - p) ** 2).sum(axis=0)
    ss_tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    r2 = [None if t <= 0 else float(1 - e / t) for e, t in zip(ss_res, ss_tot)]
    total = float(ss_tot.sum())
    return {"n_rows": int(len(y)), "per_axis_r2": r2,
            "variance_weighted_r2": None if total <= 0 else float(1 - ss_res.sum() / total),
            "_sufficient": {"n": len(y), "sum": y.sum(0).tolist(), "sum_sq": (y*y).sum(0).tolist(),
                            "ss_res": ss_res.tolist()}}


def latent_metrics(source, target, probe):
    source, target = np.asarray(source, float), np.asarray(target, float)
    weight, bias = np.asarray(probe["weight"]), np.asarray(probe["bias"])
    mean, basis, scale = (np.asarray(probe[k]) for k in ("target_mean", "target_basis", "target_scale"))
    if len(source) != len(target) or target.ndim != 2 or source.ndim != 2:
        raise ValueError("latent directions require paired matrices")
    truth = (target - mean) @ basis / scale
    predicted = source @ weight + bias
    if predicted.shape != truth.shape:
        raise ValueError("latent probe prediction dimension does not match its target")
    ss_res = float(((truth - predicted) ** 2).sum())
    centered_truth = truth - truth.mean(axis=0, keepdims=True)
    ss_total = float((centered_truth ** 2).sum())
    singular = np.asarray(probe["singular_values"], float)
    sq = singular ** 2
    denom = float(sq @ sq)
    return {"n_rows": len(source), "multivariate_r2": None if ss_total <= 0 else 1 - ss_res / ss_total,
            "rank": int(probe["rank"]),
            "effective_dimensionality": None if denom <= 0 else float(sq.sum() ** 2 / denom),
            "_sufficient": {"ss_res": ss_res, "ss_total": ss_total}}


def paired_force_metrics(target, target_mask, predictions, cell):
    """Score every paired condition on target-eligible rows, rejecting bad predictions."""
    target, target_mask = np.asarray(target, float), np.asarray(target_mask, bool)
    if target.shape != target_mask.shape or target.ndim != 2 or target.shape[1] != 2:
        raise ValueError("force target and mask must be paired two-axis matrices")
    eligible = mask_both(target_mask, target)
    results = {}
    for condition, prediction in predictions.items():
        prediction = np.asarray(prediction, float)
        if prediction.shape != target.shape:
            raise ValueError(f"{cell} {condition} prediction shape does not match targets")
        if not np.isfinite(prediction[eligible]).all():
            raise ValueError(f"{cell} {condition} has a nonfinite prediction on eligible rows")
        results[condition] = force_metrics(target, prediction, np.repeat(eligible[:, None], 2, axis=1))
    return results, eligible


def pool_latent_sufficient(folds):
    """Pool fold residual/total sums and summarize saved probe dimensionality."""
    ss_res = sum(float(fold["ss_res"]) for fold in folds)
    ss_total = sum(float(fold["ss_total"]) for fold in folds)
    dimensions = [float(fold["effective_dimensionality"]) for fold in folds
                  if fold.get("effective_dimensionality") is not None]
    return {"multivariate_r2": None if ss_total == 0 else float(1 - ss_res / ss_total),
            "rank": max((int(fold["rank"]) for fold in folds), default=None),
            "effective_dimensionality": None if not dimensions else float(np.mean(dimensions))}


def aggregate_latent_sessions(session_folds):
    """Pool folds within each Day-K session without weighting sessions by row count."""
    return {session: pool_latent_sufficient(folds)
            for session, folds in sorted(session_folds.items())}


def estimate_summary(values):
    values = [float(value) for value in values if value is not None]
    return {"n_seeds": len(values), "mean": None if not values else float(np.mean(values)),
            "std": None if len(values) < 2 else float(np.std(values, ddof=1))}


def _save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _trial_layout(view, group_ids):
    selected = set(group_ids)
    blocks = [(group.group_id, block) for group in view.groups if group.group_id in selected
              for block in group.blocks]
    spans = tuple(span for _, block in blocks for span in block.spans)
    groups = tuple(group_id for group_id, block in blocks for _ in block.spans)
    lengths = [len(block.spans) for _, block in blocks]
    if not spans:
        raise ValueError("outer holdout has no planned bins")
    return spans, groups, lengths


def _encode_flat(model, counts, lengths, device="cpu"):
    offset, trials = 0, []
    for size in lengths:
        trial = torch.from_numpy(np.log1p(np.asarray(counts[offset:offset + size], dtype=np.float32)))
        offset += size
        trials.append(trial)
    if offset != len(counts):
        raise ValueError("trial boundaries do not cover held-out rows")
    latent = []
    for start in range(0, len(trials), 32):
        batch = trials[start:start + 32]
        lens = torch.tensor([len(t) for t in batch], dtype=torch.long)
        padded = pad_sequence(batch, batch_first=True).to(device)
        with torch.inference_mode():
            enc = model.encode(padded, lens)
        latent.extend(enc[i, :int(n)].cpu().numpy() for i, n in enumerate(lens))
    return np.concatenate(latent, axis=0)


def _decode_flat(model, counts, lengths, device="cpu"):
    offset, trials = 0, []
    for size in lengths:
        trials.append(torch.from_numpy(np.log1p(np.asarray(counts[offset:offset + size], dtype=np.float32))))
        offset += size
    if offset != len(counts):
        raise ValueError("trial boundaries do not cover held-out rows")
    outputs = []
    for start in range(0, len(trials), 32):
        batch = trials[start:start + 32]
        lens = torch.tensor([len(t) for t in batch], dtype=torch.long)
        padded = pad_sequence(batch, batch_first=True).to(device)
        with torch.inference_mode():
            decoded = model(padded, lens)
        outputs.extend(decoded[i, :int(n)].cpu().numpy() for i, n in enumerate(lens))
    return np.concatenate(outputs, axis=0)


def _poisson(counts, log_rate):
    y = np.asarray(counts, dtype=np.float64)
    lr = np.clip(np.asarray(log_rate, dtype=np.float64), -12, 12)
    return float((np.exp(lr) - y * lr + gammaln(y + 1)).mean())


def poisson_sufficient(counts, model_log_rate, baseline_log_rate):
    """Full Poisson NLL and expected-count squared error on identical entries."""
    y = np.asarray(counts, dtype=np.float64)
    model_lr = np.broadcast_to(np.asarray(model_log_rate, dtype=np.float64), y.shape)
    base_lr = np.broadcast_to(np.asarray(baseline_log_rate, dtype=np.float64), y.shape)
    if y.ndim != 2 or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("counts must be a finite nonnegative electrode-bin matrix")
    mlr, blr = np.clip(model_lr, -12, 12), np.clip(base_lr, -12, 12)
    model_expected, base_expected = np.exp(mlr), np.exp(blr)
    constant = gammaln(y + 1)
    model_nll = np.exp(mlr) - y * mlr + constant
    base_nll = np.exp(blr) - y * blr + constant
    model_sq, base_sq = (model_expected-y)**2, (base_expected-y)**2
    def summarize(nll, sq):
        return {"summed_nll": float(nll.sum()), "summed_squared_error": float(sq.sum()),
                "entry_count": int(y.size), "nll_per_entry": float(nll.mean()),
                "rmse": float(np.sqrt(sq.mean())),
                "per_electrode": [{"summed_nll": float(nll[:, i].sum()),
                    "summed_squared_error": float(sq[:, i].sum()),
                    "entry_count": int(len(y)), "nll_per_entry": float(nll[:, i].mean()),
                    "rmse": float(np.sqrt(sq[:, i].mean()))} for i in range(y.shape[1])],
                "wins_by_electrode_nll": int(np.sum(nll.sum(axis=0) < base_nll.sum(axis=0)))}
    m, b = summarize(model_nll, model_sq), summarize(base_nll, base_sq)
    return m, b


def poisson_csv_sufficient_fields(poisson):
    """Return fold-level sufficient statistics needed to pool CSV rows."""
    return {
        "model_summed_nll": poisson["model"]["summed_nll"],
        "baseline_summed_nll": poisson["constant_rate"]["summed_nll"],
        "model_summed_squared_error": poisson["model"]["summed_squared_error"],
        "baseline_summed_squared_error": poisson["constant_rate"]["summed_squared_error"],
        "entry_count": poisson["model"]["entry_count"],
    }


def mask_both(mask, target):
    mask = np.asarray(mask, bool)
    target = np.asarray(target)
    return mask.all(axis=1) & np.isfinite(target).all(axis=1)


def paired_force_masks_agree(*masks):
    if not masks or any(not np.array_equal(masks[0], mask) for mask in masks[1:]):
        raise ValueError("paired force conditions must use identical observed rows")
    return True


def score_day0_once(cache, key, scorer):
    """Cache one outer-fold Day-0 score for cells shared across Day-K sessions."""
    if key not in cache:
        cache[key] = scorer()
    return cache[key]


def score_study(phase3_manifest: Path, output_dir: Path, data_root: Path,
                package_root: Path, label="study"):
    """Validate first, then score each Day-0 cell once and Day-K cells via public API."""
    sys.path.insert(0, str(Path(package_root) / "src"))
    from spike_datasets.xds import discover_sessions, inspect_session
    from spike_datasets.binning import plan_view
    from spike_datasets.splits import load_manifest
    from spike_datasets.evaluation import open_experiment

    phase3_manifest = Path(phase3_manifest).resolve()
    phase3 = json.loads(phase3_manifest.read_text())
    preflight_path = Path(phase3["preflight"]).resolve()
    day0_manifest_path = Path(phase3["day0_manifest"]).resolve()
    preflight = json.loads(preflight_path.read_text())
    phase2 = json.loads(day0_manifest_path.read_text())
    preflight["_path"], preflight["_day0_manifest_path"] = str(preflight_path), str(day0_manifest_path)
    records = {r["session_id"]: r for r in preflight["recordings"]}
    sources = {s.session_id: s for s in discover_sessions(data_root, "jango", revision="local")}
    day0 = preflight["day0"]
    if day0 not in records or day0 not in sources:
        raise ValueError("Day-0 recording missing from preflight or local data")
    for session in records:
        if session not in records or session not in sources:
            raise ValueError(f"recording missing from preflight or local data: {session}")
        record, source = records[session], sources[session]
        if record.get("session_id") != source.session_id or Path(record["path"]).resolve() != Path(source.path).resolve():
            raise ValueError(f"recording path or identity mismatch: {session}")
        if _sha256(source.path) != record["sha256"]:
            raise ValueError(f"recording hash mismatch: {session}")
    meta0 = inspect_session(sources[day0])
    units = preflight["shared_unit_ids_day0_order"]
    if [u for u in meta0.unit_ids if u in set(units)] != units:
        raise ValueError("Day-0 shared electrode order differs from preflight")
    view0 = plan_view(meta0, mode="trial", bin_width_s=preflight["bin_width_s"])
    split0 = load_manifest(json.dumps(records[day0]["split_manifest"]), view0)
    validate_day0_manifest(phase2, preflight, records[day0]["sha256"], split0.manifest_id,
                           day0_manifest_path.parent)
    cells = validate_phase3_contract(phase3, phase3_manifest, preflight, phase2,
                                     records[day0]["sha256"], split0.manifest_id)
    for cell in phase2["cells"]:
        for arm in ARMS:
            _load_model(cell["checkpoints"][arm], arm)
    # Validate every Day-K split and electrode order before the first score call.
    session_views, session_splits = {}, {}
    for session in phase3["sessions"]:
        meta = inspect_session(sources[session])
        units = preflight["shared_unit_ids_day0_order"]
        if [u for u in meta.unit_ids if u in set(units)] != units:
            raise ValueError(f"{session} shared electrode order differs from Day-0")
        view = plan_view(meta, mode="trial", bin_width_s=preflight["bin_width_s"])
        split = load_manifest(json.dumps(records[session]["split_manifest"]), view)
        for c in cells:
            if c["session"] == session:
                if c["split_id"] != split.manifest_id:
                    raise ValueError(f"{session} split ID does not match Phase 3")
                if c["outer_fold"] >= len(split.outer_folds):
                    raise ValueError(f"{session} has no outer fold {c['outer_fold']}")
        session_views[session], session_splits[session] = view, split

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dayk_rows, day0_rows, pooled_samples, latent_pooled = [], [], {}, {}
    day0_done = set()
    day0_pooled_done = set()
    day0_cache = {}
    day0_manifest_cells = {(c["outer_fold"], c["width"], c["seed"]): c for c in phase2["cells"]}
    for cell in cells:
        session, fold, width, seed = cell["session"], cell["outer_fold"], cell["width"], cell["seed"]
        key = (fold, width, seed)
        d0path = (phase3_manifest.parent / cell["artifacts"]["day0_readouts_and_spike_baseline"]).resolve()
        kread = np.load((phase3_manifest.parent / cell["artifacts"]["readouts"]).resolve(), allow_pickle=False)
        kprobe = json.loads((phase3_manifest.parent / cell["artifacts"]["probes"]).resolve().read_text())
        d0 = np.load(d0path, allow_pickle=False)
        d0probe = json.loads(d0path.with_name("probes.json").read_text())
        d0cell = day0_manifest_cells[key]
        units = preflight["shared_unit_ids_day0_order"]
        columns0 = [meta0.unit_ids.index(u) for u in units]
        exp0 = open_experiment(sources[day0], view0, split0, int(fold))
        selection0 = exp0.lock_selection({"noise_factor": 0.0})
        d0spans, d0groups, d0lengths = _trial_layout(view0, exp0.outer_fold.held_out_group_ids)

        def score_day0(clean):
            if tuple(clean.spans) != tuple(d0spans) or tuple(clean.group_ids) != tuple(d0groups):
                raise ValueError("Day-0 held-out span or group order differs from planned bins")
            counts = clean.clean_counts[:, columns0]
            result, force_predictions, latents = {}, {}, {}
            for arm in ARMS:
                model = _load_model(d0cell["checkpoints"][arm], arm)
                z = _encode_flat(model, counts, d0lengths)
                latents[arm] = z
                x = (z - d0[f"{arm}_latent_mean"]) / d0[f"{arm}_latent_std"]
                pred_scaled = x @ d0[f"{arm}_weight"] + d0[f"{arm}_bias"]
                pred = pred_scaled * d0["force_std"] + d0["force_mean"]
                force_predictions[arm] = pred
                if arm == "reconstruction":
                    log_rate = _decode_flat(model, counts, d0lengths)
                    model_score, baseline_score = poisson_sufficient(
                        counts, log_rate, d0["spike_log_rate"])
                    model_loss = _poisson(counts, log_rate)
                    baseline_loss = _poisson(counts, d0["spike_log_rate"])
                    result["poisson"] = {"model": model_score, "constant_rate": baseline_score,
                        "model_nll_per_entry": model_loss, "constant_rate_nll_per_entry": baseline_loss,
                        "model_minus_baseline_nll": model_score["summed_nll"] - baseline_score["summed_nll"],
                        "model_minus_baseline_rmse": model_score["rmse"] - baseline_score["rmse"],
                        "model_wins_nll": model_score["summed_nll"] < baseline_score["summed_nll"],
                        "model_wins_rmse": model_score["summed_squared_error"] < baseline_score["summed_squared_error"]}
            force_results, paired = paired_force_metrics(
                clean.targets, clean.target_mask, force_predictions,
                f"{day0}/fold-{fold}/width-{width}/seed-{seed}")
            result.update(force_results)
            for direction, srcarm, tgtarm in (("reconstruction_to_behavior", "reconstruction", "behavior"),
                                               ("behavior_to_reconstruction", "behavior", "reconstruction")):
                result[direction] = latent_metrics(latents[srcarm], latents[tgtarm], d0probe[direction])
            result["_pool"] = {arm: {"target": np.asarray(clean.targets)[paired].tolist(),
                                    "prediction": force_predictions[arm][paired].tolist()}
                               for arm in ARMS}
            result["_latent_sufficient"] = {
                direction: {**result[direction].pop("_sufficient"), "rank": result[direction]["rank"],
                            "effective_dimensionality": result[direction]["effective_dimensionality"]}
                for direction in ("reconstruction_to_behavior", "behavior_to_reconstruction")}
            return result

        if key not in day0_done:
            day0_done.add(key)
        day0_result = score_day0_once(
            day0_cache, key, lambda: exp0.score(selection0, score_day0, with_behavior=True).value)
        exp = open_experiment(sources[session], session_views[session], session_splits[session], int(fold))
        selection = exp.lock_selection({"noise_factor": 0.0})
        spans, groups, lengths = _trial_layout(session_views[session], exp.outer_fold.held_out_group_ids)
        unit_order = inspect_session(sources[session]).unit_ids
        columns = [unit_order.index(u) for u in units]

        def score_dayk(clean):
            if tuple(clean.spans) != tuple(spans) or tuple(clean.group_ids) != tuple(groups):
                raise ValueError(f"{session} held-out span or group order differs from planned bins")
            counts = clean.clean_counts[:, columns]
            latents = {arm: _encode_flat(_load_model(d0cell["checkpoints"][arm], arm), counts, lengths) for arm in ARMS}
            mask = np.asarray(clean.target_mask, bool)
            outputs, force_predictions = {}, {}
            for arm in ARMS:
                zscaled = (latents[arm] - d0[f"{arm}_latent_mean"]) / d0[f"{arm}_latent_std"]
                for mode in ("zero", "adapted"):
                    p = zscaled @ kread[f"{arm}_{mode}_weight"] + kread[f"{arm}_{mode}_bias"]
                    p = p * d0["force_std"] + d0["force_mean"]
                    force_predictions[(arm, mode)] = p
            force_results, valid_pair = paired_force_metrics(
                clean.targets, mask, {f"{arm}_{mode}": force_predictions[(arm, mode)]
                    for arm in ARMS for mode in ("zero", "adapted")},
                f"{session}/fold-{fold}/width-{width}/seed-{seed}")
            outputs.update(force_results)
            outputs["paired_force_rows"] = int(valid_pair.sum())
            for direction, srcarm, tgtarm in (("reconstruction_to_behavior", "reconstruction", "behavior"),
                                               ("behavior_to_reconstruction", "behavior", "reconstruction")):
                outputs[direction] = latent_metrics(latents[srcarm], latents[tgtarm], kprobe[direction])
            paired = mask_both(clean.target_mask, clean.targets)
            outputs["_pool"] = {f"{arm}_{mode}": {
                "target": np.asarray(clean.targets)[paired].tolist(),
                "prediction": force_predictions[(arm, mode)][paired].tolist()}
                for arm in ARMS for mode in ("zero", "adapted")}
            outputs["_predictions"] = force_predictions
            log_rate = _decode_flat(_load_model(d0cell["checkpoints"]["reconstruction"], "reconstruction"),
                                    counts, lengths)
            model_score, baseline_score = poisson_sufficient(
                counts, log_rate, d0["spike_log_rate"])
            model_loss = _poisson(counts, log_rate)
            baseline_loss = _poisson(counts, d0["spike_log_rate"])
            outputs["poisson"] = {"model": model_score, "constant_rate": baseline_score,
                "model_nll_per_entry": model_loss, "constant_rate_nll_per_entry": baseline_loss,
                "model_minus_baseline_nll": model_score["summed_nll"] - baseline_score["summed_nll"],
                "model_minus_baseline_rmse": model_score["rmse"] - baseline_score["rmse"],
                "model_wins_nll": model_score["summed_nll"] < baseline_score["summed_nll"],
                "model_wins_rmse": model_score["summed_squared_error"] < baseline_score["summed_squared_error"]}
            outputs["_latent_sufficient"] = {direction: value.pop("_sufficient")
                for direction, value in (("reconstruction_to_behavior", outputs["reconstruction_to_behavior"]),
                                         ("behavior_to_reconstruction", outputs["behavior_to_reconstruction"]))}
            return outputs

        dk_result = exp.score(selection, score_dayk, with_behavior=True).value
        if key not in day0_pooled_done:
            for arm in ARMS:
                dest = (width, seed, "day0", arm, "Day0")
                pair = day0_result["_pool"][arm]
                pooled_samples.setdefault(dest, [[], []])
                pooled_samples[dest][0].append(np.asarray(pair["target"], float))
                pooled_samples[dest][1].append(np.asarray(pair["prediction"], float))
            day0_pooled_done.add(key)
            day0_rows.append({"session": day0, "outer_fold": fold, "width": width, "seed": seed,
                              **{k: v for k, v in day0_result.items() if not k.startswith("_")},
                              "reconstruction_minus_behavior_gap":
                                  day0_result["reconstruction"]["variance_weighted_r2"] -
                                  day0_result["behavior"]["variance_weighted_r2"]
                                  if day0_result["reconstruction"]["variance_weighted_r2"] is not None and
                                     day0_result["behavior"]["variance_weighted_r2"] is not None else None})
            for direction, sums in day0_result["_latent_sufficient"].items():
                latent_pooled.setdefault(("day0", width, seed, direction, day0), []).append(sums)
        for arm in ARMS:
            for mode in ("zero", "adapted"):
                condition = f"{arm}_{mode}"
                dest = (width, seed, "dayk", condition, session)
                pair = dk_result["_pool"][condition]
                pooled_samples.setdefault(dest, [[], []])
                pooled_samples[dest][0].append(np.asarray(pair["target"], float))
                pooled_samples[dest][1].append(np.asarray(pair["prediction"], float))
        for direction, sums in dk_result["_latent_sufficient"].items():
            latent_pooled.setdefault(("dayk", width, seed, direction, session), []).append(
                {**sums, "rank": dk_result[direction]["rank"],
                 "effective_dimensionality": dk_result[direction]["effective_dimensionality"]})
        for values in (day0_result, dk_result):
            if values is not None:
                for metric in values.values():
                    if isinstance(metric, dict):
                        metric.pop("_sufficient", None)
        dk_result.pop("_predictions", None)
        dk_result.pop("_latent_sufficient", None)
        gaps = {}
        for mode in ("zero", "adapted"):
            a, b = dk_result[f"reconstruction_{mode}"]["variance_weighted_r2"], dk_result[f"behavior_{mode}"]["variance_weighted_r2"]
            gaps[mode] = None if a is None or b is None else a - b
        gains = {arm: (None if dk_result[f"{arm}_adapted"]["variance_weighted_r2"] is None or
                       dk_result[f"{arm}_zero"]["variance_weighted_r2"] is None else
                       dk_result[f"{arm}_adapted"]["variance_weighted_r2"] - dk_result[f"{arm}_zero"]["variance_weighted_r2"])
                 for arm in ARMS}
        clean_record = {"session": session, "outer_fold": fold, "width": width, "seed": seed,
                        **{k: v for k, v in dk_result.items() if k != "_pool"},
                        "reconstruction_minus_behavior_gap": {"dayk": gaps},
                        "adapted_minus_zero_shot_gain": gains}
        dayk_rows.append(clean_record)

    fold_json = output_dir / "folds.json"
    _save_json(fold_json, {"label": label, "phase": 4, "day0": day0_rows, "dayk": dayk_rows})
    flat = []
    for day, rows in (("day0", day0_rows), ("dayk", dayk_rows)):
      for row in rows:
        values = {k: v for k, v in row.items() if isinstance(v, dict)}
        for condition, metric in values.items():
            if isinstance(metric, dict) and "variance_weighted_r2" in metric:
                flat.append({"session": row["session"], "outer_fold": row["outer_fold"],
                             "width": row["width"], "seed": row["seed"], "day": day,
                             "condition": condition, "n_rows": metric["n_rows"],
                             "metric": "variance_weighted_r2", "estimate": metric["variance_weighted_r2"],
                             "variance_weighted_r2": metric["variance_weighted_r2"],
                             "axis0_r2": metric["per_axis_r2"][0], "axis1_r2": metric["per_axis_r2"][1],
                             "rank": None, "effective_dimensionality": None,
                             "model_loss": None, "constant_rate_loss": None})
        for direction in ("reconstruction_to_behavior", "behavior_to_reconstruction"):
            if direction not in values:
                continue
            metric = row[direction]
            flat.append({"session": row["session"], "outer_fold": row["outer_fold"],
                         "width": row["width"], "seed": row["seed"], "day": day,
                         "condition": direction, "n_rows": metric["n_rows"],
                         "metric": "multivariate_r2", "estimate": metric["multivariate_r2"],
                         "variance_weighted_r2": None, "axis0_r2": None, "axis1_r2": None,
                         "rank": metric["rank"], "effective_dimensionality": metric["effective_dimensionality"],
                         "model_loss": None, "constant_rate_loss": None})
        if "poisson" in values:
            poisson = values["poisson"]
            flat.append({"session": row["session"], "outer_fold": row["outer_fold"],
                         "width": row["width"], "seed": row["seed"], "day": day,
                         "condition": "reconstruction_poisson", "n_rows": None,
                         "metric": "model_minus_baseline_nll_per_entry", "estimate": poisson["model_minus_baseline_nll"] / poisson["model"]["entry_count"],
                         "variance_weighted_r2": None, "axis0_r2": None, "axis1_r2": None,
                         "rank": None, "effective_dimensionality": None,
                         "model_loss": poisson["model_nll_per_entry"], "constant_rate_loss": poisson["constant_rate_nll_per_entry"],
                         **poisson_csv_sufficient_fields(poisson)})
        if day == "day0":
            comparisons = [("reconstruction_minus_behavior_gap",
                            row.get("reconstruction_minus_behavior_gap"))]
        else:
            comparisons = [(f"gap_{mode}", row["reconstruction_minus_behavior_gap"]["dayk"][mode])
                           for mode in ("zero", "adapted")]
            comparisons.extend((f"calibration_gain_{arm}", row["adapted_minus_zero_shot_gain"][arm])
                               for arm in ARMS)
        for comparison, estimate in comparisons:
            if estimate is not None:
                flat.append({"session": row["session"], "outer_fold": row["outer_fold"],
                             "width": row["width"], "seed": row["seed"], "day": day,
                             "condition": comparison, "n_rows": None, "metric": "r2_difference",
                             "estimate": estimate, "variance_weighted_r2": None, "axis0_r2": None,
                             "axis1_r2": None, "rank": None, "effective_dimensionality": None,
                             "model_loss": None, "constant_rate_loss": None})
    with (output_dir / "folds.csv").open("w", newline="") as stream:
        fieldnames = list(flat[0]) if flat else []
        for field in ("session", "outer_fold", "width", "seed", "day", "condition", "n_rows",
                      "metric", "estimate", "variance_weighted_r2", "axis0_r2", "axis1_r2",
                      "rank", "effective_dimensionality", "model_loss", "constant_rate_loss",
                      "model_summed_nll", "baseline_summed_nll", "model_summed_squared_error",
                      "baseline_summed_squared_error", "entry_count"):
            if field not in fieldnames:
                fieldnames.append(field)
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(flat)
    pooled_report = {}
    reconstruction_groups = {}
    for day, rows in (("day0", day0_rows), ("dayk", dayk_rows)):
        for row in rows:
            p = row.get("poisson")
            if p is None:
                continue
            key = (row["width"], row["seed"], day, row["session"])
            reconstruction_groups.setdefault(key, []).append(p)
    for (width, seed, day, session_key), folds in reconstruction_groups.items():
        entry = {}
        for name in ("model", "constant_rate"):
            nll = sum(f[name]["summed_nll"] for f in folds)
            sq = sum(f[name]["summed_squared_error"] for f in folds)
            count = sum(f[name]["entry_count"] for f in folds)
            entry[name] = {"summed_nll": nll, "summed_squared_error": sq,
                           "entry_count": count, "nll_per_entry": nll / count,
                           "rmse": float(np.sqrt(sq / count))}
        entry["model_minus_baseline_nll_per_entry"] = entry["model"]["nll_per_entry"] - entry["constant_rate"]["nll_per_entry"]
        entry["model_minus_baseline_rmse"] = entry["model"]["rmse"] - entry["constant_rate"]["rmse"]
        entry["model_win_folds"] = sum(bool(f["model_wins_nll"]) for f in folds)
        entry["model_rmse_win_folds"] = sum(bool(f["model_wins_rmse"]) for f in folds)
        entry["folds"] = len(folds)
        per_electrode = []
        for electrode in range(len(folds[0]["model"]["per_electrode"])):
            e = {}
            for name in ("model", "constant_rate"):
                nll = sum(f[name]["per_electrode"][electrode]["summed_nll"] for f in folds)
                sq = sum(f[name]["per_electrode"][electrode]["summed_squared_error"] for f in folds)
                count = sum(f[name]["per_electrode"][electrode]["entry_count"] for f in folds)
                e[name] = {"summed_nll": nll, "summed_squared_error": sq,
                           "entry_count": count, "nll_per_entry": nll / count,
                           "rmse": float(np.sqrt(sq / count))}
            e["model_wins_nll"] = e["model"]["summed_nll"] < e["constant_rate"]["summed_nll"]
            e["model_wins_rmse"] = e["model"]["summed_squared_error"] < e["constant_rate"]["summed_squared_error"]
            per_electrode.append(e)
        entry["per_electrode"] = per_electrode
        pooled_report[f"width-{width}/seed-{seed}/{day}/reconstruction_poisson/{session_key}"] = entry
    recon_seed_groups = {}
    for key, value in list(pooled_report.items()):
        if "/reconstruction_poisson/" in key:
            head, session_key = key.rsplit("/", 1)
            width_part, seed_rest = head.split("/seed-", 1)
            seed, day, _ = seed_rest.split("/", 2)
            recon_seed_groups.setdefault((width_part, day, session_key), []).append((int(seed), value))
    for (width_part, day, session_key), entries in recon_seed_groups.items():
        for metric in ("model_minus_baseline_nll_per_entry", "model_minus_baseline_rmse"):
            stats = estimate_summary([v[metric] for _, v in entries])
            pooled_report[f"{width_part}/seed_variability/{day}/reconstruction_poisson/{session_key}/{metric}"] = stats
    for (width, seed, day, condition, session_key), (ys, ps) in pooled_samples.items():
        y = np.concatenate([a for a in ys if len(a)], axis=0) if any(len(a) for a in ys) else np.empty((0, 2))
        p = np.concatenate([a for a in ps if len(a)], axis=0) if any(len(a) for a in ps) else np.empty((0, 2))
        metric = force_metrics(y, p, np.ones_like(y, dtype=bool)) if len(y) else {
            "n_rows": 0, "per_axis_r2": [None, None], "variance_weighted_r2": None}
        metric.pop("_sufficient", None)
        group = f"width-{width}/seed-{seed}/{day}/{condition}"
        if day == "dayk":
            pooled_report.setdefault(group, {"sessions": {}})["sessions"][session_key] = metric
        else:
            pooled_report.setdefault(group, {})["pooled"] = metric
    latent_groups = {}
    for (day, width, seed, direction, session_key), folds in latent_pooled.items():
        latent_groups.setdefault((day, width, seed, direction), {})[session_key] = folds
    for (day, width, seed, direction), sessions in latent_groups.items():
        group = f"width-{width}/seed-{seed}/{day}/{direction}"
        if day == "day0":
            pooled_report.setdefault(group, {})["pooled"] = pool_latent_sufficient(next(iter(sessions.values())))
        else:
            pooled_report.setdefault(group, {"sessions": {}})["sessions"] = aggregate_latent_sessions(sessions)
    # Day-K reporting gives each session equal weight after pooling its held-out folds.
    for width, seed, day, condition, session_key in pooled_samples:
        if day != "dayk":
            continue
        group = f"width-{width}/seed-{seed}/dayk/{condition}"
        values = [m["variance_weighted_r2"] for m in pooled_report[group]["sessions"].values()
                  if m["variance_weighted_r2"] is not None]
        pooled_report[group]["equal_session_weight_variance_weighted_r2"] = None if not values else float(np.mean(values))
    for key, value in list(pooled_report.items()):
        if not key.startswith("width-") or "/seed-" not in key:
            continue
        if "/day0/" in key:
            continue
        if (key.endswith(("/reconstruction_to_behavior", "/behavior_to_reconstruction")) and
                value.get("sessions") and "equal_session_weight_multivariate_r2" not in value):
            scores = [m["multivariate_r2"] for m in value["sessions"].values()
                      if m["multivariate_r2"] is not None]
            value["equal_session_weight_multivariate_r2"] = None if not scores else float(np.mean(scores))
    seed_groups = {}
    for key, value in pooled_report.items():
        if not key.startswith("width-") or "/seed-" not in key:
            continue
        width_part, rest = key.split("/seed-", 1)
        seed_part, metric_key = rest.split("/", 1)
        seed_groups.setdefault((width_part, metric_key), []).append((int(seed_part), value))
    for (width_part, metric_key), entries in seed_groups.items():
        scores = []
        for _, value in entries:
            metric = value.get("pooled")
            if metric is None and "equal_session_weight_variance_weighted_r2" in value:
                score = value["equal_session_weight_variance_weighted_r2"]
            elif metric is not None:
                score = metric.get("variance_weighted_r2", metric.get("multivariate_r2"))
            elif "equal_session_weight_multivariate_r2" in value:
                score = value["equal_session_weight_multivariate_r2"]
            else:
                continue
            if score is not None:
                scores.append(float(score))
        if scores:
            stats = estimate_summary(scores)
            pooled_report[f"{width_part}/seed_variability/{metric_key}"] = {
                **stats,
                "estimate": "r2"}
    comparison_scores = {}
    widths = {key[0] for key in pooled_samples}
    seeds = {key[1] for key in pooled_samples}
    for width in widths:
        for seed in seeds:
            d0_r = pooled_report.get(f"width-{width}/seed-{seed}/day0/reconstruction", {}).get("pooled", {}).get("variance_weighted_r2")
            d0_b = pooled_report.get(f"width-{width}/seed-{seed}/day0/behavior", {}).get("pooled", {}).get("variance_weighted_r2")
            if d0_r is not None and d0_b is not None:
                comparison_scores.setdefault((width, "day0_gap"), []).append((seed, d0_r - d0_b))
            for mode in ("zero", "adapted"):
                recon = pooled_report.get(f"width-{width}/seed-{seed}/dayk/reconstruction_{mode}", {}).get("sessions", {})
                behav = pooled_report.get(f"width-{width}/seed-{seed}/dayk/behavior_{mode}", {}).get("sessions", {})
                common = set(recon) & set(behav)
                gaps = [recon[s]["variance_weighted_r2"] - behav[s]["variance_weighted_r2"]
                        for s in common if recon[s]["variance_weighted_r2"] is not None and behav[s]["variance_weighted_r2"] is not None]
                if gaps:
                    comparison_scores.setdefault((width, f"dayk_gap_{mode}"), []).append((seed, float(np.mean(gaps))))
            for arm in ARMS:
                zero = pooled_report.get(f"width-{width}/seed-{seed}/dayk/{arm}_zero", {}).get("sessions", {})
                adapted = pooled_report.get(f"width-{width}/seed-{seed}/dayk/{arm}_adapted", {}).get("sessions", {})
                common = set(zero) & set(adapted)
                gains = [adapted[s]["variance_weighted_r2"] - zero[s]["variance_weighted_r2"]
                         for s in common if adapted[s]["variance_weighted_r2"] is not None and zero[s]["variance_weighted_r2"] is not None]
                if gains:
                    comparison_scores.setdefault((width, f"dayk_gain_{arm}"), []).append((seed, float(np.mean(gains))))
    for (width, comparison), observations in comparison_scores.items():
        scores = [score for _, score in observations]
        pooled_report[f"width-{width}/seed_variability/{comparison}"] = {
            "per_seed": {str(seed): score for seed, score in observations},
            **estimate_summary(scores),
            "session_weighting": "equal across Day-K sessions" if comparison.startswith("dayk") else "pooled Day-0 OOF"}
    summary = {"label": label, "phase": 4, "status": "complete", "manifest": str(phase3_manifest),
               "force_pooling": "out-of-fold predictions pooled before R2; Day-K sessions equally weighted", "pooled": pooled_report,
               "folds": len(dayk_rows), "day0_cells_scored_once": len(day0_done),
               "note": "continuous estimates; no binary containment verdict"}
    _save_json(output_dir / "summary.json", summary)
    def fmt(value):
        return "undefined" if value is None else f"{value:.4f}"
    widths = sorted({key.split("/")[0] for key in pooled_report if key.startswith("width-")})
    report = [f"# Phase 4 {label} scoring study", "",
              f"Scored {len(dayk_rows)} Day-K cells and {len(day0_done)} unique Day-0 cells. "
              "Results are continuous estimates; no binary containment verdict is reported.", "",
              "Day-0 scores are exported once per fit cell and labeled with the Day-0 session ID. "
              "Day-K force values give sessions equal weight after pooling held-out folds.", "",
              "## Estimates by width", ""]
    for width_part in widths:
        report.extend([f"### {width_part}", ""])
        report.append("**Day-0 reconstruction quality (full Poisson NLL and expected-count RMSE per electrode-bin)**")
        for key, value in sorted(pooled_report.items()):
            if key.startswith(width_part + "/seed-") and "/day0/reconstruction_poisson/" in key:
                seed = key.split("/seed-")[1].split("/")[0]
                report.append(f"- seed {seed}: model NLL {fmt(value['model']['nll_per_entry'])}, "
                              f"baseline NLL {fmt(value['constant_rate']['nll_per_entry'])}; "
                              f"model RMSE {fmt(value['model']['rmse'])}, "
                              f"baseline RMSE {fmt(value['constant_rate']['rmse'])}; "
                              f"NLL wins in {value['model_win_folds']}/{value['folds']} folds, "
                              f"RMSE wins in {value['model_rmse_win_folds']}/{value['folds']} folds")
        report.append("Day-K uses the same fixed Day-0 spike baseline on the corresponding shared electrodes.")
        report.append("")
        for day, conditions in (("day0", ("reconstruction", "behavior")),
                                ("dayk", ("reconstruction_zero", "behavior_zero",
                                          "reconstruction_adapted", "behavior_adapted"))):
            report.append(f"**{day.upper()} force variance-weighted R²**")
            for condition in conditions:
                seedvals = []
                for key, value in pooled_report.items():
                    if key.startswith(width_part + "/seed-") and key.endswith(f"/{day}/{condition}"):
                        score = value.get("pooled", {}).get("variance_weighted_r2")
                        if day == "dayk":
                            score = value.get("equal_session_weight_variance_weighted_r2")
                        seedvals.append((key.split("/seed-")[1].split("/")[0], score))
                if seedvals:
                    report.append(f"- {condition}: " + ", ".join(f"seed {seed} {fmt(score)}" for seed, score in sorted(seedvals)))
            report.append("")
        for key, label_text in (("day0_gap", "Day-0 reconstruction − behavior gap"),
                                ("dayk_gap_zero", "Day-K zero-shot reconstruction − behavior gap"),
                                ("dayk_gap_adapted", "Day-K adapted reconstruction − behavior gap"),
                                ("dayk_gain_reconstruction", "Day-K reconstruction calibration gain"),
                                ("dayk_gain_behavior", "Day-K behavior calibration gain")):
            value = pooled_report.get(f"{width_part}/seed_variability/{key}")
            if value:
                report.append(f"- {label_text}: mean {fmt(value['mean'])}, sample SD {fmt(value['std'])}, n={value['n_seeds']}")
        report.append("")
        for day in ("day0", "dayk"):
            report.append(f"**{day.upper()} bidirectional latent probes**")
            for direction in ("reconstruction_to_behavior", "behavior_to_reconstruction"):
                vals = []
                for key, value in pooled_report.items():
                    if key.startswith(width_part + "/seed-") and key.endswith(f"/{day}/{direction}"):
                        metric = value.get("pooled")
                        if metric is None:
                            sessions = value.get("sessions", {})
                            metric = {"multivariate_r2": value.get("equal_session_weight_multivariate_r2"),
                                      "effective_dimensionality": (float(np.mean([m["effective_dimensionality"] for m in sessions.values()]))
                                          if sessions else None)}
                        vals.append((key.split("/seed-")[1].split("/")[0], metric))
                for seed, metric in sorted(vals):
                    report.append(f"- {direction}, seed {seed}: R² {fmt(metric['multivariate_r2'])}; "
                                  f"effective dimensionality {fmt(metric['effective_dimensionality'])}")
                variability = pooled_report.get(f"{width_part}/seed_variability/{day}/{direction}")
                if variability:
                    report.append(f"  Seed R² mean {fmt(variability['mean'])}, sample SD {fmt(variability['std'])}, n={variability['n_seeds']}")
            report.append("")
    report.extend(["Fold-level estimates are in `folds.csv` and `folds.json`; pooled force, latent, "
                   "Poisson comparisons, and seed summaries are in `summary.json`. Both Day-0 and Day-K "
                   "include both latent directions and the reconstruction Poisson comparison."])
    (output_dir / "study.md").write_text("\n".join(report) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Score a completed Jango Phase 3 study")
    parser.add_argument("--phase3-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get(
        "JANGO_DATA_ROOT", "/mnt/projects/second_stunt/spike_datasets/data/real/jango")))
    parser.add_argument("--spike-datasets", type=Path, default=Path(os.environ.get(
        "SPIKE_DATASETS_PATH", "/mnt/projects/second_stunt/spike_datasets")))
    parser.add_argument("--label", default="study")
    args = parser.parse_args()
    result = score_study(args.phase3_manifest, args.output_dir, args.data_root,
                         args.spike_datasets, args.label)
    print(f"Phase 4 complete: {args.output_dir} ({result['folds']} Day-K cells)")


if __name__ == "__main__":
    main()
