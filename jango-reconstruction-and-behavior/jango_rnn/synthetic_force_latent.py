"""Run and summarize the paired synthetic ridge-versus-MLP experiment."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import time
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch
import scipy
import h5py

from .force_latent import run as compare_mappers
from .preflight import run_preflight
from .reconstruction_followup import merge_behavior_manifest
from .training import SEEDS, WIDTHS, fit_day0

CONTROLS = ("shared", "independent")
SESSIONS = ("20150730", "20150731", "20150809", "20150827", "20150908", "20151029", "20151102")
DAYS = {"day0": SESSIONS[:1], "dayk": SESSIONS[1:]}
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/jango-synthetic-xds.zip"


def resolve_device(name="cpu"):
    if name not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; install a CUDA-enabled PyTorch build and select a CUDA runtime")
    return torch.device(name)


def _sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _git_revision(path):
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def recording_paths():
    return tuple(f"{control}/Jango_{date}_001.mat" for control, date in product(CONTROLS, SESSIONS))


def unpack_fixture(archive, destination):
    try:
        fixture = ZipFile(archive)
    except (FileNotFoundError, BadZipFile) as exc:
        raise ValueError(f"Missing fixture archive at {archive}. From the repository, run git lfs pull.") from exc
    with fixture:
        names = recording_paths()
        if sorted(fixture.namelist()) != sorted(names):
            raise ValueError("Fixture archive must contain exactly the 14 synthetic recordings")
        for name in names:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with fixture.open(name) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)


def _load_json(path):
    return json.loads(path.read_text())


def _force_r2(rows, mapper):
    scores = (row[mapper]["force"] if mapper in ("ridge", "mlp") else row[mapper] for row in rows)
    stats = [score["_sufficient"] for score in scores]
    n = sum(item["n"] for item in stats)
    sums, squares, errors = (np.sum([item[key] for item in stats], axis=0)
                            for key in ("sum", "sum_sq", "ss_res"))
    total = squares - sums**2 / n
    return {"force_r2": 1 - errors.sum() / total.sum(),
            "fx_r2": 1 - errors[0] / total[0], "fy_r2": 1 - errors[1] / total[1]}


def _session_metrics(rows):
    metrics = {}
    for mapper in ("ridge", "mlp"):
        latent = [row[mapper]["latent"] for row in rows]
        errors, total = (np.sum([item[key] for item in latent], axis=0) for key in ("ss_res", "ss_total"))
        metrics[f"{mapper}_latent_r2"] = 1 - errors.sum() / total.sum()
        for index, value in enumerate(1 - errors / total, start=1):
            metrics[f"{mapper}_pc{index}_r2"] = value
        for key, value in _force_r2(rows, mapper).items():
            metrics[f"{mapper}_{key}"] = value
    for name in ("latent_r2", "force_r2"):
        metrics[f"mlp_minus_ridge_{name}"] = metrics[f"mlp_{name}"] - metrics[f"ridge_{name}"]
    metrics["pca_force_r2"] = _force_r2(rows, "force_pca_reference")["force_r2"]
    for name in ("model", "constant_rate"):
        spikes = [row["spike_reconstruction"][name] for row in rows]
        n = sum(item["entry_count"] for item in spikes)
        metrics[f"{name}_spike_nll"] = sum(item["summed_nll"] for item in spikes) / n
        metrics[f"{name}_spike_rmse"] = np.sqrt(sum(item["summed_squared_error"] for item in spikes) / n)
    return metrics


def _spike_scores_match(left, right):
    for name in ("model", "constant_rate"):
        a, b = left[name], right[name]
        if a["entry_count"] != b["entry_count"]:
            return False
        # Allow floating-point differences between separate scorer processes.
        if not all(np.isclose(a[key], b[key], rtol=1e-7, atol=1e-9)
                   for key in ("nll_per_entry", "rmse")):
            return False
    return True


def summarize(output, folds, widths, seeds):
    summary = {}
    shared = {}
    for control in CONTROLS:
        directory = output / control
        comparison = directory / "comparison"
        scores = _load_json(comparison / "scores.json")
        fit = _load_json(directory / "day0/manifest.json")
        mappers = _load_json(comparison / "manifest.json")
        summary[control] = {
            "reconstruction_budget_hits": sum(cell["selected_epochs"]["reconstruction"] == fit["candidate_epochs"]
                                              for cell in fit["cells"]),
            "reconstruction_epoch_budget": fit["candidate_epochs"],
            "mlp_budget_hits": sum(cell["mlp"]["selected_epochs"] == cell["mlp"]["candidate_epochs"]
                                   for cell in mappers["cells"]),
        }
        for day, dates in DAYS.items():
            grouped = defaultdict(list)
            expected = set(product((f"Jango_{date}_001" for date in dates), folds, widths, seeds))
            seen = set()
            for row in scores[day]:
                session, fold, width, seed = key = tuple(row[k] for k in ("session", "outer_fold", "width", "seed"))
                if key not in expected or key in seen:
                    raise ValueError(f"Unexpected or duplicate {control} score: {key}")
                seen.add(key)
                ids = np.load(comparison / row["row_ids"], allow_pickle=False)
                if len(ids) != row["n_rows"] or len(np.unique(ids, axis=0)) != len(ids):
                    raise ValueError(f"Invalid held-out row IDs: {control}, {key}")
                spikes = row["spike_reconstruction"]
                if control == "shared":
                    shared[key] = ids, spikes
                elif not (np.array_equal(ids, shared[key][0]) and _spike_scores_match(spikes, shared[key][1])):
                    raise ValueError(f"Controls disagree on held-out row IDs or spike scores: {key}")
                grouped[(width, seed, session)].append(row)
            if scores["status"] != "complete" or seen != expected:
                raise ValueError(f"Incomplete {control} {day} scores")
            estimates = {}
            for width in widths:
                by_seed = {}
                for seed in seeds:
                    sessions = [_session_metrics(rows) for (w, s, _), rows in grouped.items() if (w, s) == (width, seed)]
                    by_seed[seed] = {name: float(np.mean([session[name] for session in sessions]))
                                     for name in sessions[0]}
                estimates[width] = {"per_seed": by_seed, "metrics": {}}
                for name in next(iter(by_seed.values())):
                    values = [result[name] for result in by_seed.values()]
                    estimates[width]["metrics"][name] = {
                        "mean": float(np.mean(values)),
                        "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    }
            summary[control][day] = {"cells": len(seen), "by_width": estimates}
    path = output / "summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Verified paired score coverage and wrote {path}", flush=True)


def run(output, package, profile, device="cpu", fixed_work=False):
    device = resolve_device(str(device))
    _sync_device(device)
    started = time.perf_counter()
    if not (package / "src/spike_datasets").is_dir():
        raise ValueError(f"Expected a spike-datasets checkout at {package}")
    folds, widths, seeds, epochs, mlp_epochs = (
        ((0,), (4,), (42,), 2, 2) if profile == "smoke" else ((0, 1, 2), WIDTHS, SEEDS, 100, 100)
    )
    output.mkdir(parents=True, exist_ok=False)
    unpack_fixture(FIXTURE, output / "data")
    torch.set_num_threads(1)
    rnn_fits, mlp_fits = [], []
    for control in CONTROLS:
        print(f"Running the {control} synthetic control ({profile})", flush=True)
        data = output / "data" / control
        directory = output / control
        run_preflight(data, package, directory / "preflight")
        preflight = directory / "preflight/preflight.json"
        manifest = directory / "day0/manifest.json"
        training_args = (preflight, data, package)
        if control == "shared":
            fit_day0(*training_args, manifest.parent, folds, widths, seeds, epochs,
                     reconstruction_rate_bias=True, device=device, timing=rnn_fits,
                     fixed_refit_epochs=epochs if fixed_work else None)
        else:
            behavior = directory / "day0-behavior/manifest.json"
            fit_day0(*training_args, behavior.parent, folds, widths, seeds, epochs,
                     arms=("behavior",), device=device, timing=rnn_fits,
                     fixed_refit_epochs=epochs if fixed_work else None)
            merge_behavior_manifest(output / "shared/day0/manifest.json", behavior, manifest)
            # The recording identity includes force, which intentionally differs across controls.
            merged = _load_json(manifest)
            independent = _load_json(behavior)
            for key in ("recording_sha256", "manifest_id"):
                merged[key] = independent[key]
            manifest.write_text(json.dumps(merged, indent=2) + "\n")
        compare_mappers(preflight, manifest, data, package, directory / "comparison", compare=True,
                        mlp_epochs=mlp_epochs, label=f"synthetic-{control}", device=device,
                        timings=mlp_fits, fixed_work=fixed_work)
    summarize(output, folds, widths, seeds)
    _sync_device(device)
    elapsed = time.perf_counter() - started
    benchmark = {
        "profile": profile, "device": str(device), "fixed_work": bool(fixed_work),
        "fixture_sha256": __import__("hashlib").sha256(FIXTURE.read_bytes()).hexdigest(),
        "end_to_end_seconds": elapsed,
        "rnn_fit_seconds": float(sum(item["seconds"] for item in rnn_fits)),
        "mlp_fit_seconds": float(sum(item["seconds"] for item in mlp_fits)),
        "scoring_seconds": float(sum(
            json.loads((output / control / "comparison/benchmark-timing.json").read_text())["scoring_seconds"]
            for control in CONTROLS)),
        "rnn_fit_events": rnn_fits,
        "mlp_fit_events": mlp_fits,
        "executed_rnn_epochs": int(sum(item["selection_epochs"] + item["refit_epochs"] for item in rnn_fits)),
        "executed_mlp_epochs": int(sum(item["epochs"] for item in mlp_fits)),
        "cpu_threads": torch.get_num_threads(), "platform": platform.platform(),
        "cpu_name": _cpu_name(), "precision": "float32",
        "python": platform.python_version(), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "numpy": np.__version__, "scipy": scipy.__version__,
        "h5py": h5py.__version__, "spike_datasets_revision": _git_revision(package),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    (output / "benchmark.json").write_text(json.dumps(benchmark, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spike-datasets", type=Path, default=Path(os.environ.get("SPIKE_DATASETS_PATH", "../spike-datasets")))
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the run")
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--fixed-work", action="store_true",
                        help="refit RNN and MLP for the full candidate budget for epoch-matched timing checks")
    args = parser.parse_args()
    try:
        resolve_device(args.device)
    except RuntimeError as exc:
        parser.error(str(exc))
    run(args.output_dir.resolve(), args.spike_datasets.resolve(), args.profile, args.device, args.fixed_work)


if __name__ == "__main__":
    main()
