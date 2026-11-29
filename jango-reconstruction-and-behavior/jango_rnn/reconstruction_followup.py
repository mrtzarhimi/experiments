"""Pilot and run the Phase 5 reconstruction initialization follow-up."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.special import gammaln

from .training import (_load_day0, _role_blocks, _verify_role, _epoch, _tensors,
                       TrialRNN, estimate_spike_rates, _poisson_factorial_offset,
                       fit_day0, refit_and_save,
                       SEEDS, WIDTHS)


def run_pilot(preflight: Path, data_root: Path, package_root: Path,
              output: Path, common_epochs=100, extended_epochs=400,
              rate_bias_only=False):
    payload, source, meta, view, manifest, columns, read_span, open_experiment = _load_day0(
        preflight, data_root, package_root)
    exp = open_experiment(source, view, manifest, 0)
    reader = lambda span, *, with_behavior: read_span(source, span, with_behavior=with_behavior)
    result = {"recording": source.session_id, "manifest_id": manifest.manifest_id,
              "outer_fold": 0, "width": 8, "seed": 42,
              "architecture": {"input": 85, "hidden": [64, 32], "latent": 8, "output": 85},
              "bin_width_s": payload["bin_width_s"], "augmentation": 0,
              "matched_initial_random_state_except_head_bias": True,
              "preregistration": "preregistration.json",
              "common_budget_epochs": common_epochs,
              "preregistered_extended_budget_epochs": extended_epochs,
              "initializations": {}}
    for inner_index in range(len(exp.outer_fold.inner_folds)):
        pair = exp.inner_data(inner_index, noise_factor=0., noise_seed=42, with_behavior=True)
        inner = exp.outer_fold.inner_folds[inner_index]
        train_blocks = _role_blocks(exp, inner.fit_group_ids, reader, columns)
        val_blocks = _role_blocks(exp, inner.validation_group_ids, reader, columns)
        _verify_role(train_blocks, pair.fit.clean_counts, columns, "pilot-inner-fit")
        _verify_role(val_blocks, pair.validation.clean_counts, columns, "pilot-inner-validation")
        xs, _ = _tensors(train_blocks)
        rates, bias = estimate_spike_rates(train_blocks)
        valxs, _ = _tensors(val_blocks)
        observed = np.concatenate([b.counts for b in val_blocks], axis=0).astype(float)
        baseline = np.maximum(rates, 1e-6)
        baseline_log = np.log(baseline)
        baseline_nll = float(np.mean(np.exp(baseline_log) - observed * baseline_log +
                                     gammaln(observed + 1)))
        for initialized in ((True,) if rate_bias_only else (False, True)):
            torch.manual_seed(42); np.random.seed(42)
            model = TrialRNN(85, 8, 85)
            if initialized:
                with torch.no_grad():
                    model.head.bias.copy_(torch.as_tensor(bias, dtype=model.head.bias.dtype))
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            train_data = (xs, [])
            val_data = (valxs, [])
            poisson_offset = _poisson_factorial_offset(val_data)
            hist = []
            for _ in range(extended_epochs):
                _epoch(model, train_data, opt, "reconstruction", train=True)
                hist.append(_epoch(model, val_data, opt, "reconstruction", train=False) + poisson_offset)
            result["initializations"].setdefault("rate_bias" if initialized else "original", {})[
                f"inner-{inner_index}"] = {
                    "training_mean_count": rates.tolist() if initialized else None,
                    "baseline_full_poisson_nll": baseline_nll,
                    "validation_history": hist,
                    "minimum_validation_nll_at_100": float(np.min(hist[:common_epochs])),
                    "epoch_at_minimum_through_100": int(np.argmin(hist[:common_epochs]) + 1),
                    "minimum_validation_nll_extended": float(np.min(hist)),
                    "epoch_at_minimum_extended": int(np.argmin(hist) + 1),
                    "epoch_100": float(hist[common_epochs - 1]),
                    "epoch_extended": float(hist[-1]),
                    "flattening_last_25_delta": float(hist[-1] - hist[-26]),
                }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def combine_existing_pilot(existing_path: Path, extension_path: Path,
                           preflight: Path, data_root: Path, package_root: Path,
                           output: Path, common_epochs=100, long_epochs=200):
    """Join the saved original-init curves with fresh rate-bias extension curves."""
    old = json.loads(Path(existing_path).read_text())
    ext = json.loads(Path(extension_path).read_text())
    payload, source, meta, view, manifest, columns, read_span, open_experiment = _load_day0(
        preflight, data_root, package_root)
    exp = open_experiment(source, view, manifest, 0)
    reader = lambda span, *, with_behavior: read_span(source, span, with_behavior=with_behavior)
    old_by_inner = {int(r["inner_fold"]): r for r in old["results"] if not r["rate_bias"]}
    out = {"recording": source.session_id, "manifest_id": manifest.manifest_id,
           "outer_fold": 0, "width": 8, "seed": 42,
           "architecture": {"input": 85, "hidden": [64, 32], "latent": 8, "output": 85},
           "bin_width_s": payload["bin_width_s"], "augmentation": 0,
           "matched_budget_epochs": common_epochs, "preregistered_extended_budget_epochs": long_epochs,
           "original_initialization_source": str(Path(existing_path).resolve()),
           "rate_bias_extension_source": str(Path(extension_path).resolve()),
           "validation_metric": "full Poisson NLL per electrode-bin",
           "initializations": {"original": {}, "rate_bias": {}}}
    ext_bias = ext["initializations"]["rate_bias"]
    for inner_index in range(len(exp.outer_fold.inner_folds)):
        pair = exp.inner_data(inner_index, noise_factor=0., noise_seed=42, with_behavior=True)
        inner = exp.outer_fold.inner_folds[inner_index]
        fit_blocks = _role_blocks(exp, inner.fit_group_ids, reader, columns)
        val_blocks = _role_blocks(exp, inner.validation_group_ids, reader, columns)
        _verify_role(fit_blocks, pair.fit.clean_counts, columns, "pilot-merge-fit")
        _verify_role(val_blocks, pair.validation.clean_counts, columns, "pilot-merge-validation")
        old_row = old_by_inner.get(inner_index)
        if old_row is None:
            # Existing pilot labels inner folds by index; tolerate reverse JSON order.
            old_row = next(r for r in old["results"] if not r["rate_bias"] and int(r["inner_fold"]) == inner_index)
        offset = float(gammaln(np.concatenate([b.counts for b in val_blocks], axis=0) + 1).mean())
        original_history = np.asarray(old_row["validation_loss"], float) + offset
        bias_history = np.asarray(ext_bias[f"inner-{inner_index}"]["validation_history"], float)
        rates = np.asarray(ext_bias[f"inner-{inner_index}"]["training_mean_count"], float)
        baseline_nll = float(ext_bias[f"inner-{inner_index}"]["baseline_full_poisson_nll"])
        for name, history in (("original", original_history), ("rate_bias", bias_history)):
            common_index = common_epochs if name == "original" else common_epochs - 1
            minimum = int(np.argmin(history))
            record = {
                "validation_history_full_nll": history.tolist(),
                "history_epoch_origin": 0 if name == "original" else 1,
                "baseline_full_poisson_nll": baseline_nll,
                "rate_bias_training_mean_count": rates.tolist() if name == "rate_bias" else None,
                "epoch_100_full_nll": float(history[common_index]),
                "minimum_nll_extended": float(history.min()),
                "epoch_at_minimum_extended": minimum + (0 if name == "original" else 1),
                "selection_at_long_budget_ceiling": minimum == len(history) - 1,
                "change_over_last_25_epochs": float(history[-1] - history[-26]),
            }
            record["model_minus_baseline_nll_at_100"] = record["epoch_100_full_nll"] - baseline_nll
            long_index = long_epochs if name == "original" else long_epochs - 1
            record["model_minus_baseline_nll_at_long_budget"] = float(history[long_index]) - baseline_nll
            out["initializations"][name][f"inner-{inner_index}"] = record
    out["mean_validation_nll_by_epoch"] = {}
    for name in ("original", "rate_bias"):
        epochs = range(1, long_epochs + 1)
        points = []
        for epoch in epochs:
            fold_scores = []
            for inner_index in range(len(exp.outer_fold.inner_folds)):
                cell = out["initializations"][name][f"inner-{inner_index}"]
                index = epoch - cell["history_epoch_origin"]
                fold_scores.append(cell["validation_history_full_nll"][index])
            points.append({"epoch": epoch, "mean_validation_nll": float(np.mean(fold_scores)),
                           "inner_fold_nll": fold_scores})
        out["mean_validation_nll_by_epoch"][name] = points
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return out


def normalize_existing_pilot(existing_path: Path, preflight: Path, data_root: Path,
                             package_root: Path, output: Path):
    """Preserve the supplied pilot histories and put them on full Poisson-NLL scale."""
    old = json.loads(Path(existing_path).read_text())
    payload, source, meta, view, manifest, columns, read_span, open_experiment = _load_day0(
        preflight, data_root, package_root)
    exp = open_experiment(source, view, manifest, 0)
    reader = lambda span, *, with_behavior: read_span(source, span, with_behavior=with_behavior)
    out = {"recording": source.session_id, "manifest_id": manifest.manifest_id,
           "outer_fold": 0, "width": 8, "seed": 42,
           "architecture": {"input": 85, "hidden": [64, 32], "latent": 8, "output": 85},
           "bin_width_s": payload["bin_width_s"], "augmentation": 0,
           "matched_budget_epochs": 100, "preregistered_extended_budget_epochs": 200,
           "source": str(Path(existing_path).resolve()),
           "rate_bias_extended_to_long_budget": False,
           "limitation": "The saved pilot extends original initialization to 200 epochs but rate-bias history ends at 100; no longer-budget rate-bias curve is available.",
           "validation_metric": "full Poisson NLL per electrode-bin",
           "initializations": {"original": {}, "rate_bias": {}}}
    rows = {(int(r["inner_fold"]), bool(r["rate_bias"])): r for r in old["results"]}
    for inner_index in range(len(exp.outer_fold.inner_folds)):
        pair = exp.inner_data(inner_index, noise_factor=0., noise_seed=42, with_behavior=True)
        inner = exp.outer_fold.inner_folds[inner_index]
        train = _role_blocks(exp, inner.fit_group_ids, reader, columns)
        validation = _role_blocks(exp, inner.validation_group_ids, reader, columns)
        _verify_role(train, pair.fit.clean_counts, columns, "saved-pilot-fit")
        _verify_role(validation, pair.validation.clean_counts, columns, "saved-pilot-validation")
        offset = float(gammaln(np.concatenate([b.counts for b in validation], axis=0) + 1).mean())
        rates, log_rates = estimate_spike_rates(train)
        for initialized, name in ((False, "original"), (True, "rate_bias")):
            data = rows[(inner_index, initialized)]
            history = (np.asarray(data["validation_loss"], float) + offset).tolist()
            baseline = float(data["constant_nll"])
            out["initializations"][name][f"inner-{inner_index}"] = {
                "validation_history_full_nll": history, "history_epoch_origin": 0,
                "baseline_full_poisson_nll": baseline,
                "rate_bias_training_mean_count": rates.tolist() if initialized else None,
                "rate_bias_training_log_rate": log_rates.tolist() if initialized else None,
                "epoch_100_full_nll": float(history[100]),
                "model_minus_baseline_nll_at_100": float(history[100] - baseline),
                "minimum_nll": float(np.min(history)),
                "epoch_at_minimum": int(np.argmin(history)),
                "change_over_last_25_available_epochs": float(history[-1] - history[-26]),
                "available_history_ends_at_epoch": len(history) - 1,
                "extended_history_ends_at_epoch": len(history) - 1,
                "checkpoints_with_full_nll_rmse": data["checkpoints"],
            }
    out["mean_validation_nll_at_100"] = {
        name: float(np.mean([v["epoch_100_full_nll"] for v in cells.values()]))
        for name, cells in out["initializations"].items()}
    out["mean_minus_baseline_nll_at_100"] = {
        name: float(np.mean([v["model_minus_baseline_nll_at_100"] for v in cells.values()]))
        for name, cells in out["initializations"].items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return out


def merge_behavior_manifest(reconstruction_manifest: Path, behavior_manifest: Path,
                            output_manifest: Path):
    """Pair new reconstruction cells with immutable saved behavior checkpoints."""
    reconstruction_manifest, behavior_manifest = Path(reconstruction_manifest), Path(behavior_manifest)
    reconstruction = json.loads(reconstruction_manifest.read_text())
    behavior = json.loads(behavior_manifest.read_text())
    old_cells = {(int(c["outer_fold"]), int(c["width"]), int(c["seed"])): c
                 for c in behavior["cells"]}
    for cell in reconstruction["cells"]:
        key = (int(cell["outer_fold"]), int(cell["width"]), int(cell["seed"]))
        old = old_cells[key]
        rec_entry = cell["checkpoints"]["reconstruction"]
        rec_source = (reconstruction_manifest.resolve().parent / rec_entry["path"]).resolve()
        rec_entry["path"] = os.path.relpath(rec_source, output_manifest.resolve().parent)
        old_entry = old["checkpoints"]["behavior"]
        source = (behavior_manifest.resolve().parent / old_entry["path"]).resolve()
        new_entry = dict(old_entry)
        new_entry["path"] = os.path.relpath(source, output_manifest.resolve().parent)
        cell["checkpoints"]["behavior"] = new_entry
        cell["selected_epochs"]["behavior"] = old["selected_epochs"]["behavior"]
        cell.setdefault("budget_limited", {})["behavior"] = old["selected_epochs"]["behavior"] == behavior["candidate_epochs"]
    reconstruction["arms"] = ["reconstruction", "behavior"]
    reconstruction["behavior_checkpoint_manifest"] = str(behavior_manifest.resolve())
    reconstruction["reconstruction_source_manifest"] = str(reconstruction_manifest.resolve())
    reconstruction["recipe"] = {"reconstruction_head_bias": "log(clamped training mean count)",
                                  "bias_rate_floor": 1e-6,
                                  "behavior_checkpoints_reused": True}
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_text(json.dumps(reconstruction, indent=2, sort_keys=True) + "\n")
    return reconstruction


def combine_cell_manifests(manifest_paths, output_manifest: Path):
    """Combine disjoint single-cell fits and rebase checkpoint paths."""
    manifests = [(Path(p).resolve(), json.loads(Path(p).read_text())) for p in manifest_paths]
    if not manifests:
        raise ValueError("at least one cell manifest is required")
    first = manifests[0][1]
    cells, seen = [], set()
    folds, widths, seeds = set(), set(), set()
    for path, manifest in manifests:
        for identity in ("recording", "recording_sha256", "manifest_id", "unit_ids",
                         "input_size", "bin_width_s", "candidate_epochs", "arms"):
            if manifest.get(identity) != first.get(identity):
                raise ValueError(f"cell manifests disagree on {identity}")
        for cell in manifest["cells"]:
            key = (int(cell["outer_fold"]), int(cell["width"]), int(cell["seed"]))
            if key in seen:
                raise ValueError(f"duplicate cell manifest {key}")
            seen.add(key)
            cell = json.loads(json.dumps(cell))
            for checkpoint in cell["checkpoints"].values():
                artifact = (path.parent / checkpoint["path"]).resolve()
                checkpoint["path"] = os.path.relpath(artifact, output_manifest.resolve().parent)
            cells.append(cell)
            folds.add(key[0]); widths.add(key[1]); seeds.add(key[2])
    result = dict(first)
    result.update({"outer_folds": sorted(folds), "widths": sorted(widths),
                   "seeds": sorted(seeds), "cells": sorted(cells, key=lambda c:
                   (c["outer_fold"], c["width"], c["seed"]))})
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("pilot", "pilot-extension", "combine-pilot", "use-existing-pilot", "combine-manifests", "merge-behavior", "screen", "fit", "fit-and-merge"), required=True)
    p.add_argument("--repo-root", type=Path, default=Path.cwd(),
                   help="repository checkout root; relative artifact paths resolve here")
    p.add_argument("--preflight", type=Path)
    p.add_argument("--data-root", type=Path, default=Path("/mnt/projects/second_stunt/spike_datasets/data/real/jango"))
    p.add_argument("--spike-datasets", type=Path, default=Path("/mnt/projects/second_stunt/spike_datasets"))
    p.add_argument("--behavior-manifest", type=Path,
                   help="original behavior-checkpoint manifest for fit-and-merge")
    p.add_argument("--existing-pilot", type=Path,
                   help="saved initialization pilot used by combine-pilot modes")
    p.add_argument("--output", type=Path)
    p.add_argument("--extended-epochs", type=int, default=200)
    p.add_argument("--candidate-epochs", type=int, default=200)
    p.add_argument("--outer-folds", type=int, nargs="+")
    p.add_argument("--widths", type=int, nargs="+")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--reconstruction-manifest", type=Path,
                   help="completed reconstruction manifest for merge-behavior")
    p.add_argument("--manifests", nargs="+", type=Path)
    return p


def _resolve_path(root: Path, value, default):
    path = Path(default if value is None else value)
    return path if path.is_absolute() else root / path


def main():
    p = build_parser()
    args = p.parse_args()
    repo_root = args.repo_root.resolve()
    preflight = _resolve_path(repo_root, args.preflight, "runs/phase1/preflight.json")
    data_root = _resolve_path(repo_root, args.data_root,
        "/mnt/projects/second_stunt/spike_datasets/data/real/jango")
    package_root = _resolve_path(repo_root, args.spike_datasets,
        "/mnt/projects/second_stunt/spike_datasets")
    output = _resolve_path(repo_root, args.output, "runs/phase5-reconstruction-followup")
    behavior_manifest = _resolve_path(repo_root, args.behavior_manifest,
        "runs/phase5-full/day0-recovery/manifest.json")
    existing_pilot = _resolve_path(repo_root, args.existing_pilot,
        "runs/phase5-diagnostics/inner-pilot.json")
    manifests = [_resolve_path(repo_root, path, path) for path in args.manifests] if args.manifests else None
    if args.mode in ("pilot", "pilot-extension"):
        result = run_pilot(preflight, data_root, package_root,
                           output / "pilot" / ("rate-bias-extension.json" if args.mode == "pilot-extension" else "pilot.json"),
                           100, 200 if args.mode == "pilot-extension" else args.extended_epochs,
                           rate_bias_only=args.mode == "pilot-extension")
        if args.mode == "pilot-extension":
            result = combine_existing_pilot(existing_pilot,
                output / "pilot" / "rate-bias-extension.json", preflight,
                data_root, package_root, output / "pilot" / "pilot.json", 100, 200)
        print(f"Pilot complete: {output / 'pilot' / 'pilot.json'}")
    elif args.mode == "combine-pilot":
        result = combine_existing_pilot(existing_pilot,
            output / "pilot" / "rate-bias-extension.json", preflight,
            data_root, package_root, output / "pilot" / "pilot.json", 100, 200)
        print(f"Combined pilot complete: {output / 'pilot' / 'pilot.json'}")
    elif args.mode == "use-existing-pilot":
        result = normalize_existing_pilot(existing_pilot,
            preflight, data_root, package_root,
            output / "pilot" / "pilot.json")
        print(f"Saved pilot normalized: {output / 'pilot' / 'pilot.json'}")
    elif args.mode == "combine-manifests":
        if not manifests:
            p.error("--manifests is required for combine-manifests")
        result = combine_cell_manifests(manifests, output / "manifest.json")
        print(f"Combined {len(result['cells'])} cells: {output / 'manifest.json'}")
    elif args.mode == "merge-behavior":
        if args.reconstruction_manifest is None:
            p.error("--reconstruction-manifest is required for merge-behavior")
        reconstruction_manifest = _resolve_path(repo_root, args.reconstruction_manifest,
                                                args.reconstruction_manifest)
        result = merge_behavior_manifest(reconstruction_manifest, behavior_manifest,
                                         output / "manifest.json")
        print(f"Merged {len(result['cells'])} paired cells: {output / 'manifest.json'}")
    else:
        outer_folds = args.outer_folds if args.outer_folds is not None else (0, 1, 2)
        widths = args.widths if args.widths is not None else WIDTHS
        seeds = args.seeds if args.seeds is not None else ([42] if args.mode == "screen" else SEEDS)
        result = fit_day0(preflight, data_root, package_root,
            output / ("seed42-screen" if args.mode == "screen" else "reconstruction-fit"),
            outer_folds, widths, seeds, args.candidate_epochs, ("reconstruction",), True)
        if args.mode == "fit-and-merge":
            merge_behavior_manifest(output / "reconstruction-fit" / "manifest.json",
                behavior_manifest, output / "manifest.json")
        print(f"Nested fit complete: {len(result['cells'])} cells")


if __name__ == "__main__":
    main()
