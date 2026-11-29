"""Force-only latent prediction using frozen reconstruction encoders."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .phase3 import _load_inputs, _load_model, _latent_trials, _read_heldin
from .training import _role_blocks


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


def nested_fit(train_trials, validation_trials, alphas=(1e-4, 1e-2, 1., 100.)):
    """Each trial is (neural, force, force_mask, trial_id); nested pairs are supplied by caller."""
    xtr, ftr, idtr = make_aligned_rows(*zip(*train_trials))
    xval, fval, idval = make_aligned_rows(*zip(*validation_trials))
    transform = fit_transform(ftr); ytr=transform.transform(ftr); yval=transform.transform(fval)
    scores=[]
    for alpha in alphas:
        w,b=fit_ridge(xtr,ytr,alpha); scores.append(score_r2(yval,xval@w+b))
    alpha=float(alphas[int(np.argmax(scores))]); w,b=fit_ridge(xtr,ytr,alpha)
    return {"transform":transform,"weight":w,"bias":b,"alpha":alpha,
            "validation_r2":max(scores),"validation_scores":scores,
            "validation_ids":idval,"training_ids":idtr,
            "pca_reconstruction_r2":score_r2(fval, transform.inverse(yval))}


def main():
    p=argparse.ArgumentParser(description="Fit force-latent prediction on outer held-in trials")
    p.add_argument("--preflight", type=Path, default=Path("runs/phase1/preflight.json"))
    p.add_argument("--day0-manifest", type=Path, default=Path("runs/phase2-day0/manifest.json"))
    p.add_argument("--data-root", type=Path, default=Path("/mnt/projects/second_stunt/spike_datasets/data/real/jango"))
    p.add_argument("--spike-datasets", type=Path, default=Path("/mnt/projects/second_stunt/spike_datasets"))
    p.add_argument("--output-dir", type=Path, default=Path("runs/force-latent"))
    a=p.parse_args()
    # Real-data executor added below via shared Phase 2 protocol interfaces.
    run(a.preflight,a.day0_manifest,a.data_root,a.spike_datasets,a.output_dir)


def run(preflight_path, manifest_path, data_root, package_root, output):
    (preflight, phase2, records, sources, source0, meta0, view0, split0,
     read_span, open_experiment)=_load_inputs(preflight_path,manifest_path,data_root,package_root)
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    columns=[meta0.unit_ids.index(unit) for unit in preflight["shared_unit_ids_day0_order"]]
    cells=[]
    for cell in phase2["cells"]:
        fold=int(cell["outer_fold"]); exp=open_experiment(source0,view0,split0,fold)
        reader=lambda span,*,with_behavior: read_span(source0,span,with_behavior=with_behavior)
        role_trials=[]
        for inner_i, inner in enumerate(exp.outer_fold.inner_folds):
            pair=exp.inner_data(inner_i,noise_factor=0.,noise_seed=42,with_behavior=True)
            groups=[(inner.fit_group_ids, "fit"),(inner.validation_group_ids,"validation")]
            inner_roles=[]
            for group_ids,role in groups:
                blocks=_role_blocks(exp,group_ids,reader,columns)
                enc=_load_model(cell["checkpoints"]["reconstruction"],"reconstruction")
                neural=_latent_trials(enc,blocks)
                trials=[]
                for j,b in enumerate(blocks): trials.append((neural[j],b.targets,b.target_mask,b.trial_id))
                inner_roles.append(trials)
            role_trials.append(inner_roles)
        records_inner=[]; alphas=(1e-4,1e-2,1.,100.)
        for i,(tr,va) in enumerate(role_trials):
            result=nested_fit(tr,va,alphas); records_inner.append(result)
        # Aggregate validation scores for alpha across folds via stored selection; refit only outer held-in.
        mean_scores=np.mean([r["validation_scores"] for r in records_inner],axis=0)
        alpha=float(alphas[int(np.argmax(mean_scores))])
        selected_index=alphas.index(alpha)
        blocks=_read_heldin(exp,source0,read_span,preflight["shared_unit_ids_day0_order"],meta0.unit_ids)
        enc=_load_model(cell["checkpoints"]["reconstruction"],"reconstruction")
        neural=_latent_trials(enc,blocks); alltr=[(neural[j],b.targets,b.target_mask,b.trial_id) for j,b in enumerate(blocks)]
        xx, ff, outer_ids = make_aligned_rows(*zip(*alltr))
        transform=fit_transform(ff); z=transform.transform(ff); w,b=fit_ridge(xx,z,alpha)
        base=output/f"fold-{fold:02d}-width-{cell['width']}-seed-{cell['seed']}"; base.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(base/"artifacts.npz",weight=w,bias=b,force_mean=transform.mean,
            force_scale=transform.scale,pca_mean=transform.pca_mean,components=transform.components)
        np.savez_compressed(base/"row_ids.npz", outer_heldin=outer_ids,
            **{f"inner_{i}_fit":r["training_ids"] for i,r in enumerate(records_inner)},
            **{f"inner_{i}_validation":r["validation_ids"] for i,r in enumerate(records_inner)})
        summary={"outer_fold":fold,"width":cell["width"],"seed":cell["seed"],
          "session_id":source0.session_id,"split_id":split0.manifest_id,
          "selected_alpha":alpha,"inner_validation_r2":[r["validation_r2"] for r in records_inner],
          "inner_validation_r2_at_selected_alpha":[r["validation_scores"][selected_index] for r in records_inner],
          "inner_mean_r2_by_alpha":dict(zip(map(str,alphas),mean_scores.tolist())),
          "inner_force_pca_reconstruction_r2":[r["pca_reconstruction_r2"] for r in records_inner],
          "outer_holdout_access":False,"selection":"two inner validation folds"}
        (base/"provenance.json").write_text(json.dumps(summary,indent=2)+"\n"); cells.append(summary)
    result={"phase":"force-latent","status":"complete","cells":cells,"outer_holdout_access":False}
    (output/"manifest.json").write_text(json.dumps(result,indent=2)+"\n"); return result


if __name__ == "__main__": main()
