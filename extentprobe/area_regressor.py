"""A continuous, mask-free area estimator, and the ensemble cut it allows.

Needs a GPU and the trained MedCLIPSeg checkpoints (it extracts UniMedCLIP features
through the model), plus the probability maps in data/maps/mc/.

`area_decomposition.py` reduces the caption to one number: cutting the caption-free
9-prompt scale ensemble at the true area beats the mask-derived oracle caption on
6 of 6 targets (+2.18 DSC pooled, CI [+1.51, +2.87]). A good enough area estimator
therefore does not merely recover the leaked extent, it exceeds it.

The other two estimators are coarse:

  * the attribute-head describer predicts one of three size classes. It ties the
    oracle caption (-0.48 DSC, CI [-1.13, +0.18]) and stops there, because three
    classes is all the published caption encodes.
  * `grad`, the zero-label gradient cut, reaches log-area MAE 0.193-0.553.

Nothing forces the estimator to be three-level. This module regresses log area
directly from the same frozen UniMedCLIP patch features the attribute head uses,
on the source training split only, and applies it unchanged to every target
(MedCLIPSeg's domain-generalisation protocol, so no target is tuned on).

Ridge with the penalty chosen by leave-one-out on the training split; an auxiliary
logistic head predicts the empty-mask case, because BUSI's "No tumor" images
score DSC 1.0 only if the prediction is empty and a regressor on log area cannot
represent zero. Reported against `grad`, the attribute head, the oracle caption,
and the true-area cut, plus the geometric blend of the regressor and `grad`
(they use disjoint evidence: image content vs map shape).

Requires transformers 4.56, since it builds MedCLIPSeg.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from extentprobe.common.gpu_lease import gpu_lease
from extentprobe.common.manifest import RunManifest, proj_dir
from extentprobe.area_channel import PAIRS, dsc_native, topk
from extentprobe.attr_head import extract_features
from extentprobe.captions import read_prompts
from extentprobe.infer import checkpoint_for
from extentprobe.masks import load_mask, split_dir
from extentprobe.mcs import build_model, load_config
from extentprobe.prompt_ensemble import POOLS
from extentprobe.paths import MAPS, SCORES

MC_ROOT = MAPS / "mc"
INDEX = SCORES
METHOD = "medclipseg"
POOL = "p9"
ALPHAS = np.geomspace(1e-2, 1e5, 30)


def _load(target: str, condition: str, stem: str):
    f = MC_ROOT / target / METHOD / condition / f"{stem}.npz"
    return np.load(f) if f.exists() else None


def fit_ridge_loo(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Ridge with the penalty chosen by closed-form leave-one-out on the training set."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    U, s, Vt = np.linalg.svd(Xb, full_matrices=False)
    Uty = U.T @ y
    best = (np.inf, None, None)
    for a in ALPHAS:
        d = s / (s ** 2 + a)
        w = Vt.T @ (d * Uty)
        h = ((U * (s * d)) * U).sum(1)             # leverage
        r = (Xb @ w - y) / np.maximum(1 - h, 1e-6)  # LOO residual
        mse = float((r ** 2).mean())
        if mse < best[0]:
            best = (mse, w, float(a))
    return best[1], best[2], best[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", nargs="*", default=["Kvasir", "BUSI"])
    ap.add_argument("--batch-size", type=int, default=32)
    # QaTa-COV19 is not in the polyp/ultrasound pair list, but it is the other
    # modality available, so the estimator is checked there too.
    ap.add_argument("--extra-pairs", nargs="*", default=[],
                    help="SOURCE:TARGET pairs to add, e.g. Covid19:Covid19")
    ap.add_argument("--pool", default="", help="comma-separated ensemble conditions")
    ap.add_argument("--out", default="area_regressor.parquet")
    args = ap.parse_args()
    pool = args.pool.split(",") if args.pool else POOLS[POOL]

    all_pairs = list(PAIRS) + [tuple(x.split(":")) for x in args.extra_pairs]
    by_source: dict[str, list[tuple[str, str]]] = {}
    for s, t in all_pairs:
        by_source.setdefault(s, []).append((s, t))

    man = RunManifest(stage="area_regressor", project="honestseg",
                      out_dir=str(INDEX), seeds={}, params={"pool": POOL})
    rows: list[dict] = []
    info: dict = {}
    with gpu_lease("honestseg.area_regressor", min_free_mib=1500):
        for source in args.sources:
            if source not in by_source:
                continue
            cfg = load_config(source, output_dir="", seed=666, data_percentage=100,
                              source_dataset=source, prompt_design="original")
            model = build_model(cfg, checkpoint_for(source))

            tr = read_prompts(source, "Train_text").to_dict(orient="records")
            cfg.DATASET.TEST_PATH = str(split_dir(source, "Train")) + "/"
            Xtr, names = extract_features(model, cfg, tr, args.batch_size)
            a_tr = np.array([load_mask(source, n, "Train").mean() for n in names])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            Z = (Xtr - mu) / sd

            nz = a_tr > 0
            w, alpha, loo = fit_ridge_loo(Z[nz], np.log(a_tr[nz]))
            # empty vs non-empty: a logistic head on the same features
            we = None
            if (~nz).any() and nz.any():
                yb = torch.tensor(nz.astype(np.float32))
                xb = torch.tensor(Z, dtype=torch.float32)
                lin = torch.nn.Linear(Z.shape[1], 1)
                opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=1e-2)
                for _ in range(400):
                    opt.zero_grad()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        lin(xb).squeeze(1), yb)
                    loss.backward()
                    opt.step()
                we = lin
            info[source] = {"n_train": int(len(Xtr)), "alpha": alpha,
                            "loo_logarea_mse": loo, "n_empty_train": int((~nz).sum())}
            print(f"{source}: n={len(Xtr)} alpha={alpha:.3g} LOO log-area RMSE="
                  f"{np.sqrt(loo):.3f} empty_train={int((~nz).sum())}", flush=True)

            for _, target in by_source[source]:
                te = read_prompts(target, "Test_text_original").to_dict(orient="records")
                cfg.DATASET.TEST_PATH = str(split_dir(target, "Test")) + "/"
                Xte, te_names = extract_features(model, cfg, te, args.batch_size)
                Zt = (Xte - mu) / sd
                pred = np.exp(np.hstack([Zt, np.ones((len(Zt), 1))]) @ w)
                if we is not None:
                    with torch.no_grad():
                        p_nonempty = torch.sigmoid(
                            we(torch.tensor(Zt, dtype=torch.float32)).squeeze(1)).numpy()
                    pred = np.where(p_nonempty < 0.5, 0.0, pred)

                sc = pd.read_parquet(INDEX / f"scores_{source}__{target}.parquet")
                mask_of = dict(zip(sc[sc.condition == "oracle"]["image"].astype(str),
                                   sc[sc.condition == "oracle"]["mask"].astype(str)))
                for name, a_hat in zip(te_names, pred):
                    if name not in mask_of:
                        continue
                    stem = Path(name).stem
                    zs = [_load(target, c, stem) for c in pool]
                    zn, zo = _load(target, "null", stem), _load(target, "oracle", stem)
                    zh = _load(target, "honest_attrhead", stem)
                    if zn is None or zo is None or any(z is None for z in zs):
                        continue
                    gt = load_mask(target, mask_of[name], "Test")
                    P = np.stack([z["p_bar"].astype(np.float32) for z in zs])
                    s = P.mean(0)
                    k_half = int((s > 0.5).sum())
                    k_hat = 0 if a_hat <= 0 else int(round(float(a_hat) * s.size))
                    r = {"source": source, "dataset": target, "image": name,
                         "gt_area": float(gt.mean()), "a_hat": float(a_hat),
                         "null": dsc_native(zn["p_bar"].astype(np.float32) > 0.5, gt),
                         "oracle": dsc_native(zo["p_bar"].astype(np.float32) > 0.5, gt),
                         "ens_half": dsc_native(s > 0.5, gt),
                         "ens_reg": dsc_native(topk(s, k_hat), gt) if k_half else dsc_native(
                             np.zeros_like(s, bool), gt),
                         "ens_gt": dsc_native(topk(s, int(round(gt.mean() * s.size))), gt)}
                    if zh is not None:
                        r["honest"] = dsc_native(zh["p_bar"].astype(np.float32) > 0.5, gt)
                    rows.append(r)
                print(f"  {source}->{target}: {sum(1 for r in rows if r['dataset']==target)}",
                      flush=True)

    df = pd.DataFrame(rows)
    out = INDEX / args.out
    df.to_parquet(out, index=False)
    (INDEX / f"{Path(args.out).stem}_info.json").write_text(json.dumps(info, indent=1))
    print(f"\nwrote {out} ({len(df)} rows)\n")

    lg = lambda x: np.log(np.clip(x, 1e-6, None))
    cols = ["null", "ens_half", "honest", "ens_reg", "oracle", "ens_gt"]
    print(f"{'pair':18s} {'n':>4s} " + " ".join(f"{c:>10s}" for c in cols) + "   logMAE")
    for (src, tgt), g in df.groupby(["source", "dataset"]):
        print(f"{src}->{tgt:11s} {len(g):4d} " + " ".join(
            f"{g[c].mean()*100:10.2f}" if c in g and g[c].notna().any() else f"{'-':>10s}"
            for c in cols) + f"   {np.abs(lg(g.a_hat)-lg(g.gt_area)).mean():.3f}")
    man.results = {"info": info, "n_rows": len(df)}
    man.write(INDEX / f"manifest_{Path(args.out).stem}.json")


if __name__ == "__main__":
    main()
