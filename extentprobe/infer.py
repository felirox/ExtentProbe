"""Run a MedCLIPSeg checkpoint over a test split under one or more caption conditions,
keep the 30-sample Monte-Carlo summaries and score every image.

    python -m extentprobe.infer --source Kvasir --target ColonDB
    python -m extentprobe.infer --source Kvasir --target ColonDB --conditions oracle null
    python -m extentprobe.infer --source Kvasir --target Kvasir --conditions oracle null \
        --ckpt checkpoints/retrain/rt_nosize_s1/Kvasir/trained_models/seed1/MedCLIPSeg_unimedclip_ViT-B-16_latest.pth \
        --tag rt_nosize_s1

ExtentSeg has no text branch and is scored with `--extent`, which gives the conditions
`xs2_pred` (the model's own extent estimate, from the image alone), `xs2_true` (the
smoothed bin of the reference mask, an upper reference) and `xs2_uniform` (no extent):

    python -m extentprobe.infer --source Kvasir --target ColonDB --config-file Kvasir_ExtentSeg \
        --ckpt <checkpoint> --tag xs2f_s1 --extent pred true uniform

Outputs:
    data/maps/mc/<target>/medclipseg/<condition>/<image>.npz      (unless --no-save-maps)
    data/scores/scores_<source>__<target>[__<tag>].parquet
    data/scores/manifest_infer_<source>__<target>[__<tag>].json

The Monte-Carlo seed is fixed per batch, and the batches are the same under every
condition (the dataset sorts by file name and only the caption changes), so the
conditions being compared see the same noise.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from extentprobe import conditions as cond_mod
from extentprobe.common.cache import save_npz
from extentprobe.common.gpu_lease import gpu_lease
from extentprobe.common.manifest import RunManifest, proj_dir
from extentprobe.masks import load_mask
from extentprobe.mcs import build_loader, build_model, load_config, mc_forward
from extentprobe.paths import CHECKPOINTS, MAPS, MEDCLIPSEG_DATA
from extentprobe.scoring import boundary_f, score_pair

PROJECT = "extentprobe"
METHOD = "medclipseg"
CKPT_ROOT = CHECKPOINTS / "medclipseg"
MC_ROOT = MAPS / "mc"
BASE_MC_SEED = 20260921


def checkpoint_for(source: str) -> Path:
    """The released MedCLIPSeg checkpoint trained on `source`."""
    return (CKPT_ROOT / source / "trained_models" / "seed666" /
            "MedCLIPSeg_unimedclip_ViT-B-16_latest.pth")


def extent_bins_of(masks: torch.Tensor, edges: np.ndarray) -> torch.Tensor:
    """Extent bin of each 224-px mask, by the same rule as the training data loader."""
    a = masks.float().flatten(1).mean(1).numpy()
    return torch.tensor([0 if x <= 0 else int(np.searchsorted(edges, x, side="right")) for x in a])


def run_condition(model, cfg, target: str, condition: str, rows: list[dict],
                  batch_size: int, num_samples: int, save_maps: bool,
                  extent_mode: str | None = None, limit: int | None = None) -> list[dict]:
    """One condition over one test split; returns one score row per image.

    `limit` (quick checks only) keeps the first `limit` rows. Batches are not shortened:
    the noise is drawn per batch, so a shorter batch would give different samples."""
    loader = build_loader(cfg, rows, batch_size=batch_size)
    edges = model.extent_edges.cpu().numpy() if extent_mode else None
    out_dir = MC_ROOT / target / METHOD / condition
    if save_maps:
        out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for b_idx, batch in enumerate(loader):
        images = batch["image"].to(cfg.MODEL.DEVICE)
        texts = list(batch["text_prompt"])
        seed = BASE_MC_SEED + 1000 * b_idx
        kw, kb = {}, None
        if extent_mode:
            kb = extent_bins_of(batch["ground_truth_mask"], edges)
            kw = {"extent_bin": kb.to(cfg.MODEL.DEVICE), "extent_mode": extent_mode}
            model.last_p_hat = None
        mc = mc_forward(model, images, texts, num_samples=num_samples, seed=seed, **kw)
        p_hat = model.last_p_hat.cpu().numpy() if extent_mode and model.last_p_hat is not None else None

        for i, (img_name, mask_name) in enumerate(zip(batch["image_name"], batch["mask_name"])):
            if limit is not None and b_idx * batch_size + i >= limit:
                break
            gt = load_mask(target, str(mask_name), "Test")
            sc = score_pair(gt, mc.mean_prob[i])
            pred224 = (mc.mean_prob[i] > 0.5).astype(np.uint8)
            gt224 = batch["ground_truth_mask"][i].numpy().astype(np.uint8)

            if save_maps:
                save_npz(out_dir / f"{Path(str(img_name)).stem}.npz",
                         M=mc.mean_logit[i].astype(np.float16),
                         p_bar=mc.mean_prob[i].astype(np.float16),
                         U=mc.u_total[i].astype(np.float16),
                         U_al=mc.u_aleatoric[i].astype(np.float16),
                         U_ep=mc.u_epistemic[i].astype(np.float16),
                         gt224=gt224)

            records.append({
                "dataset": target, "method": METHOD, "condition": condition,
                "image": str(img_name), "mask": str(mask_name),
                "caption": texts[i],
                "dsc": sc.dsc, "nsd": sc.nsd,
                "bf2": boundary_f(gt224, pred224, tolerance=2),
                "bf2_band5": boundary_f(gt224, pred224, tolerance=2, band=5),
                "n_gt": sc.n_gt, "n_pred": sc.n_pred,
                "mean_U": float(mc.u_total[i].mean()),
                "mean_U_ep": float(mc.u_epistemic[i].mean()),
                "mc_seed": seed, "num_samples": num_samples,
            })
            if extent_mode:
                records[-1]["xs2_bin_true"] = int(kb[i])
                if p_hat is not None:
                    records[-1]["xs2_bin_pred"] = int(p_hat[i].argmax())
                    records[-1]["xs2_bin_exp"] = float((p_hat[i] * np.arange(p_hat.shape[1])).sum())
                    records[-1]["xs2_p_hat"] = ",".join(f"{x:.6f}" for x in p_hat[i])
        if limit is not None and (b_idx + 1) * batch_size >= limit:
            break
    return records


def check_finished(ckpt: Path, min_epochs: int) -> None:
    """MedCLIPSeg's train.py rewrites `_latest.pth` after every epoch, so a checkpoint
    existing does not mean training finished; read the epoch count from its log."""
    logf = ckpt.parent / "log.txt"
    if not logf.exists():
        print(f"note: no log.txt beside {ckpt}; cannot check that training finished", flush=True)
        return
    ep = re.findall(r"EPOCH: (\d+) \|", logf.read_text())
    done = max(map(int, ep)) if ep else 0
    if done < min_epochs:
        raise SystemExit(f"{ckpt} comes from an unfinished training (epoch {done}/{min_epochs})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="Kvasir", help="dataset whose checkpoint is used")
    ap.add_argument("--target", required=True, help="dataset whose test split is scored")
    ap.add_argument("--conditions", nargs="*", default=None,
                    help="condition names; default = every condition built for the target")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-samples", type=int, default=30)
    ap.add_argument("--no-save-maps", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="seed for building the conditions")
    ap.add_argument("--ckpt", default=None,
                    help="checkpoint of a retrained model instead of the released one; needs --tag")
    ap.add_argument("--min-epochs", type=int, default=100,
                    help="epochs the --ckpt log must show")
    ap.add_argument("--config-file", default=None,
                    help="MedCLIPSeg config under configs/ (default: the target's)")
    ap.add_argument("--extent", nargs="*", default=None, choices=["pred", "true", "uniform"],
                    help="ExtentSeg modes; the conditions become xs2_<mode>")
    ap.add_argument("--tag", default=None,
                    help="suffix of the scores file, e.g. rt_nosize_s1 -> scores_<src>__<tgt>__<tag>.parquet")
    ap.add_argument("--cpu", action="store_true",
                    help="run on the CPU. torch draws the variational noise from the CPU "
                         "generator, so the samples differ from a GPU run with the same seed")
    ap.add_argument("--limit", type=int, default=None,
                    help="quick check: score only the first N images and write nothing")
    args = ap.parse_args()
    if (args.ckpt is None) != (args.tag is None):
        ap.error("--ckpt and --tag must be given together")

    index = proj_dir(PROJECT, "index")
    cset = cond_mod.build(args.target, seed=args.seed)
    paths = cond_mod.write_jsonl(cset)
    wanted = args.conditions or list(cset.conditions)
    if args.extent:
        # ExtentSeg reads no caption; the `null` rows only supply the image list
        wanted = [f"xs2_{m}" for m in args.extent]
        for c in wanted:
            paths[c] = paths["null"]
    # conditions written by the other caption scripts live in the same folder
    for c in wanted:
        if c not in paths:
            cand = Path(cond_mod.CAPTION_ROOT) / args.target / f"{c}.jsonl"
            if not cand.exists():
                ap.error(f"unknown condition {c!r}: not built here and no {cand}")
            paths[c] = str(cand)

    dry_run = args.limit is not None
    if dry_run:
        print(f"quick check: first {args.limit} image(s) only; nothing will be written", flush=True)
    ckpt = Path(args.ckpt).resolve() if args.ckpt else checkpoint_for(args.source)
    if args.ckpt:
        check_finished(ckpt, args.min_epochs)
    stage = f"infer_{args.source}__{args.target}" + (f"__{args.tag}" if args.tag else "")
    man = RunManifest(stage=stage, project=PROJECT,
                      out_dir=str(index), seeds={"mc_base": BASE_MC_SEED,
                                                 "conditions": args.seed},
                      params={"source": args.source, "target": args.target,
                              "conditions": wanted, "batch_size": args.batch_size,
                              "num_samples": args.num_samples,
                              "checkpoint": str(ckpt)})
    man.add_input("checkpoint", ckpt)

    import contextlib
    lease = contextlib.nullcontext(None) if args.cpu else gpu_lease(f"infer {args.source}->{args.target}")
    with lease as smi:
        man.params["gpu_at_start"] = smi
        cfg = load_config(args.config_file or args.target, output_dir="", seed=666,
                          data_percentage=100, source_dataset=args.source,
                          prompt_design="original")
        if args.cpu:
            cfg.MODEL.DEVICE = "cpu"
            man.params["device"] = "cpu"
        if args.config_file:
            # a training config names the source's data folders; score the target's test split
            cfg.DATASET.NAME = args.target
        cfg.DATASET.TEST_PATH = str(MEDCLIPSEG_DATA / args.target / "Test_Folder") + "/"
        model = build_model(cfg, ckpt)

        all_rows: list[dict] = []
        for c in wanted:
            t0 = time.time()
            rows = cond_mod.read_jsonl(paths[c])
            mode = c[4:] if args.extent else None
            recs = run_condition(model, cfg, args.target, c, rows,
                                 args.batch_size, args.num_samples,
                                 save_maps=not (args.no_save_maps or dry_run),
                                 extent_mode=mode, limit=args.limit)
            all_rows.extend(recs)
            print(f"{args.source}->{args.target:9s} {c:14s} n={len(recs):4d} "
                  f"DSC={float(np.mean([r['dsc'] for r in recs]))*100:6.2f} ({time.time()-t0:5.1f}s)",
                  flush=True)

    df = pd.DataFrame(all_rows)
    if dry_run:
        cols = [c for c in ("condition", "image", "dsc", "nsd", "mc_seed") if c in df]
        print(df[cols].to_string(index=False), flush=True)
        return
    out = index / (f"scores_{args.source}__{args.target}"
                   + (f"__{args.tag}" if args.tag else "") + ".parquet")
    # merge with the conditions already scored in this table; a condition scored again
    # replaces its old rows
    if out.exists():
        prev = pd.read_parquet(out)
        keep = prev[~prev["condition"].isin(set(df["condition"]))]
        df = pd.concat([keep, df], ignore_index=True)
        df = df.sort_values(["condition", "image"]).reset_index(drop=True)
    df.to_parquet(out, index=False)
    man.results = {"n_rows": len(df),
                   "mean_dsc_by_condition":
                       {k: float(v) * 100 for k, v in df.groupby("condition")["dsc"].mean().items()}}
    man.write(index / (f"manifest_infer_{args.source}__{args.target}"
                       + (f"__{args.tag}" if args.tag else "") + ".json"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
