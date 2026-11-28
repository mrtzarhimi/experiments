"""Metadata-only planning and held-in preflight for Jango RNN experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def common_unit_order(day0, later_sessions):
    common = set(day0)
    for units in later_sessions:
        common.intersection_update(units)
    return tuple(unit for unit in day0 if unit in common)


def validate_disjoint(left, right):
    overlap = set(left).intersection(right)
    if overlap:
        raise ValueError(f"split roles overlap: {sorted(overlap)}")


def trial_slices(block_bounds, spans_per_block=None):
    """Map planned blocks to flattened binned-row slices.

    ``block_bounds`` are raw half-open bounds for compatibility; when supplied,
    ``spans_per_block`` gives the authoritative number of binned rows per block.
    """
    out, offset = [], 0
    if spans_per_block is not None and len(spans_per_block) != len(block_bounds):
        raise ValueError("one span count is required per trial block")
    for index, (start, stop) in enumerate(block_bounds):
        if stop <= start:
            raise ValueError("trial block must be nonempty")
        n = stop - start if spans_per_block is None else spans_per_block[index]
        if type(n) is not int or n <= 0:
            raise ValueError("each block must contain a positive number of bins")
        out.append(slice(offset, offset + n))
        offset += n
    return tuple(out)


def _fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_preflight(data_root: Path, package_root: Path, run_dir: Path):
    sys.path.insert(0, str(package_root / "src"))
    from spike_datasets.xds import discover_sessions, inspect_session
    from spike_datasets.binning import plan_view
    from spike_datasets.splits import plan_splits
    from spike_datasets.evaluation import open_experiment

    sources = discover_sessions(data_root, "jango", revision="local")
    source_by_id = {s.session_id: s for s in sources}
    day0 = "Jango_20150730_001"
    if day0 not in source_by_id or len(sources) != 7:
        raise RuntimeError(f"expected Day-0 and six later local recordings; found {len(sources)}")
    sources = (source_by_id[day0], *(s for s in sources if s.session_id != day0))
    expected = [s.session_id for s in sources]
    metas = [inspect_session(s) for s in sources]
    units = common_unit_order(metas[0].unit_ids, [m.unit_ids for m in metas[1:]])
    if len(units) != 85:
        raise RuntimeError(f"expected 85 shared electrodes, found {len(units)}")

    plans, split_json = [], []
    for src, meta in zip(sources, metas):
        view = plan_view(meta, mode="trial", bin_width_s=0.02)
        manifest = plan_splits(view, strategy="kfold", n_splits=3, seed=42)
        split_json.append(manifest.to_json())
        plans.append((src, view, manifest))

    # Touch the package's held-in fold API only. Never request score/held-out data.
    src, view, manifest = plans[0]
    exp = open_experiment(src, view, manifest, 0)
    fold_data = exp.inner_data(0, noise_factor=0.0, noise_seed=42, with_behavior=True)
    if fold_data.fit.clean_counts.size == 0 or fold_data.validation.clean_counts.size == 0:
        raise RuntimeError("inner held-in fit and validation must both contain blocks")

    records = []
    for src, meta, (unused, view, manifest) in zip(sources, metas, plans):
        groups = []
        for group in view.groups:
            groups.append({"group_id": group.group_id, "trial_ids": list(group.trial_ids), "blocks": [
                {"trial_id": b.trial_id, "spans": [[s.start, s.stop] for s in b.spans]} for b in group.blocks
            ]})
        records.append({"session_id": src.session_id, "path": str(src.path), "sha256": _fingerprint(src.path), "unit_ids": list(meta.unit_ids), "groups": groups, "split_manifest": json.loads(manifest.to_json())})
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": 1, "day0": expected[0], "dayk": expected[1:], "bin_width_s": 0.02, "outer_folds": 3, "inner_folds": 2, "split_seed": 42, "augmentation_factor": 0.0, "shared_unit_ids_day0_order": list(units), "recordings": records}
    (run_dir / "preflight.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def main():
    p = argparse.ArgumentParser(description="Plan and validate the local Jango RNN experiment")
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("JANGO_DATA_ROOT", "/mnt/projects/second_stunt/spike_datasets/data/real/jango")))
    p.add_argument("--spike-datasets", type=Path, default=Path(os.environ.get("SPIKE_DATASETS_PATH", "/mnt/projects/second_stunt/spike_datasets")))
    p.add_argument("--run-dir", type=Path, default=Path("runs/phase1"))
    args = p.parse_args()
    result = run_preflight(args.data_root, args.spike_datasets, args.run_dir)
    print(f"Preflight complete: {len(result['recordings'])} recordings, {len(result['shared_unit_ids_day0_order'])} shared electrodes; {args.run_dir / 'preflight.json'}")

if __name__ == "__main__":
    main()
