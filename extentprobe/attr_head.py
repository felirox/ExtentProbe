"""The attribute-head describer: an annotation-free caption source (condition (iii)).

Needs a GPU and a trained MedCLIPSeg checkpoint (it extracts UniMedCLIP features).

Linear heads on frozen UniMedCLIP patch tokens, trained on the training split's
masks, predict the same slots Algorithm 1 fills from the ground-truth mask. At test
time the describer sees the image and nothing else, and its predictions are
rendered back into the dataset's own caption template, so the only difference
between condition (i) and condition (iii) is where the attribute values came from.

Following MedCLIPSeg's domain-generalisation protocol, the describer is trained on
the source training split only and applied unchanged to every target. Tuning it
per target would make the domain-generalisation comparison circular.

    python -m extentprobe.attr_head --source Kvasir --targets ColonDB ClinicDB CVC300 BKAI
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from extentprobe.common.cache import save_json, save_npz
from extentprobe.common.gpu_lease import gpu_lease
from extentprobe.common.manifest import RunManifest, proj_dir
from extentprobe.common.seeding import seed_everything
from extentprobe.captions import CELLS, read_prompts, schema_for
from extentprobe.describers import render
from extentprobe.masks import load_mask, mask_facts, split_dir
from extentprobe.mcs import build_loader, build_model, load_config
from extentprobe.conditions import CAPTION_ROOT
from extentprobe.paths import CHECKPOINTS, OUTPUTS

PROJECT = "honestseg"
CKPT_ROOT = CHECKPOINTS / "medclipseg"
FEAT_ROOT = OUTPUTS / "feats"

LOC_CLASSES = list(CELLS)                       # 9 cells; 'multi' folds to the largest component
SIZE_CLASSES = ["small", "medium", "large"]
COUNT_CLASSES = [0, 1, 2, 3, 4]                 # 0 = empty mask, 4 = "four or more"

# Size is a mask-area bucket. The cut-points are the tertiles of the training
# split's area distribution, computed once and stored, so the describer never
# sees a test-split statistic.


def mask_targets(dataset: str, split: str, image_ids: list[str],
                 area_cuts: tuple[float, float] | None = None):
    """Attribute labels derived from the split's own masks."""
    rows = []
    for iid in image_ids:
        mf = mask_facts(load_mask(dataset, iid, split), iid)
        rows.append({"image": iid, "area_frac": mf.area_frac,
                     "cell": mf.cell_of_largest, "ncomp": mf.n_components})
    df = pd.DataFrame(rows)
    if area_cuts is None:
        nz = df.loc[df.area_frac > 0, "area_frac"]
        area_cuts = (float(nz.quantile(1 / 3)), float(nz.quantile(2 / 3))) if len(nz) else (0.0, 1.0)
    df["size"] = np.where(df.area_frac <= area_cuts[0], "small",
                          np.where(df.area_frac <= area_cuts[1], "medium", "large"))
    # 0 must be reachable: BUSI ships 107 empty-mask training images and 13 test
    # ones, and a describer clipped to >= 1 could never say "No tumor", which is
    # the clinically important case and scores DSC 1.0 when called right.
    df["count"] = df.ncomp.clip(0, COUNT_CLASSES[-1])
    return df, area_cuts


@torch.no_grad()
def extract_features(model, cfg, rows: list[dict], batch_size: int = 32):
    """Mean-pooled frozen UniMedCLIP patch tokens, one vector per image."""
    loader = build_loader(cfg, rows, batch_size=batch_size)
    feats, names = [], []
    for batch in loader:
        images = batch["image"].to(cfg.MODEL.DEVICE)
        texts = list(batch["text_prompt"])
        tok = model.tokenizer(texts).to(model.device)
        emb = model.text_model.transformer.embeddings.word_embeddings(tok).type(model.dtype)
        img_feats, _ = model.encode_text_image(tok, emb, images)
        # img_feats is [B, 1 + P, D]; drop the class token and mean-pool the patches
        f = img_feats[:, 1:, :].mean(dim=1)
        feats.append(f.float().cpu().numpy())
        names.extend([str(n) for n in batch["image_name"]])
    return np.concatenate(feats, 0), names


class Heads(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.location = nn.Linear(dim, len(LOC_CLASSES))
        self.size = nn.Linear(dim, len(SIZE_CLASSES))
        self.count = nn.Linear(dim, len(COUNT_CLASSES))

    def forward(self, x):
        return {"location": self.location(x), "size": self.size(x), "count": self.count(x)}


def train_heads(feats: np.ndarray, targets: pd.DataFrame, seed: int = 0,
                epochs: int = 300, lr: float = 1e-3) -> tuple[Heads, dict]:
    seed_everything(seed)
    x = torch.tensor(feats, dtype=torch.float32)
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    y = {
        "location": torch.tensor([LOC_CLASSES.index(c) if c in LOC_CLASSES else
                                  LOC_CLASSES.index("center") for c in targets.cell]),
        "size": torch.tensor([SIZE_CLASSES.index(s) for s in targets["size"]]),
        "count": torch.tensor([COUNT_CLASSES.index(int(c)) for c in targets["count"]]),
    }
    m = Heads(x.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3)
    lossf = nn.CrossEntropyLoss()
    for _ in range(epochs):
        opt.zero_grad()
        out = m(x)
        loss = sum(lossf(out[k], y[k]) for k in y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = m(x)
        acc = {k: float((out[k].argmax(1) == y[k]).float().mean()) for k in y}
    return m, {"train_accuracy": acc, "n_train": int(x.shape[0]),
               "feature_dim": int(x.shape[1]), "epochs": epochs, "lr": lr, "seed": seed}


@torch.no_grad()
def predict_captions(m: Heads, feats: np.ndarray, names: list[str], dataset: str,
                     norm: tuple[np.ndarray, np.ndarray]) -> list[dict]:
    mu, sd = norm
    x = torch.tensor((feats - mu) / (sd + 1e-6), dtype=torch.float32)
    out = m(x)
    schema = schema_for(dataset)
    rows = []
    for i, name in enumerate(names):
        attrs = {
            "location": LOC_CLASSES[int(out["location"][i].argmax())],
            "size": SIZE_CLASSES[int(out["size"][i].argmax())],
            "count": COUNT_CLASSES[int(out["count"][i].argmax())],
            "colour": "", "shape": "",
        }
        rows.append({"Image": name, "Ground Truth": name,
                     "Description": render(attrs, schema),
                     "pred_location": attrs["location"]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="Kvasir")
    ap.add_argument("--targets", nargs="+",
                    default=["Kvasir", "ColonDB", "ClinicDB", "CVC300", "BKAI"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    index = proj_dir(PROJECT, "index")
    man = RunManifest(stage="attr_head", project=PROJECT, out_dir=str(index),
                      seeds={"train": args.seed},
                      params={"source": args.source, "targets": args.targets})

    ckpt = (CKPT_ROOT / args.source / "trained_models" / "seed666" /
            "MedCLIPSeg_unimedclip_ViT-B-16_latest.pth")

    with gpu_lease("honestseg.attr_head") as smi:
        man.params["gpu_at_start"] = smi
        cfg = load_config(args.source, output_dir="", seed=666, data_percentage=100,
                          source_dataset=args.source, prompt_design="original")
        model = build_model(cfg, ckpt)

        # Train on the source training split only.
        train_rows = read_prompts(args.source, "Train_text").to_dict(orient="records")
        cfg.DATASET.TEST_PATH = str(split_dir(args.source, "Train")) + "/"
        tr_feats, tr_names = extract_features(model, cfg, train_rows)
        tr_targets, area_cuts = mask_targets(args.source, "Train", tr_names)
        mu, sd = tr_feats.mean(0), tr_feats.std(0)
        heads, stats = train_heads(tr_feats, tr_targets, seed=args.seed)
        stats["area_cuts"] = list(area_cuts)
        print(f"attr-head trained on {args.source} train: {stats['train_accuracy']}")

        # Describe every target test split.
        summary = {"source": args.source, "train": stats, "targets": {}}
        for tgt in args.targets:
            te_rows = read_prompts(tgt, "Test_text_original").to_dict(orient="records")
            cfg.DATASET.TEST_PATH = str(split_dir(tgt, "Test")) + "/"
            te_feats, te_names = extract_features(model, cfg, te_rows)
            caps = predict_captions(heads, te_feats, te_names, tgt, (mu, sd))

            truth, _ = mask_targets(tgt, "Test", te_names)
            alpha = float(np.mean([c["pred_location"] == t
                                   for c, t in zip(caps, truth.cell)]))
            out = CAPTION_ROOT / tgt / "honest_attrhead.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as fh:
                for r in caps:
                    fh.write(json.dumps({k: r[k] for k in
                                         ("Image", "Ground Truth", "Description")}) + "\n")
            summary["targets"][tgt] = {"n": len(caps), "location_accuracy_alpha": alpha,
                                       "captions": str(out),
                                       "example": caps[0]["Description"]}
            print(f"  {tgt:9s} n={len(caps):4d} location accuracy alpha={alpha:.3f} "
                  f"e.g. {caps[0]['Description']!r}")

    # Keyed by source and merged with any existing record: the describer is trained
    # per source (Kvasir for the polyp targets, BUSI for breast ultrasound), and a
    # run for one source must not erase another's.
    out_json = index / "attr_head.json"
    book = {}
    if out_json.exists():
        prev = json.loads(out_json.read_text())
        book = prev if "by_source" not in prev and all(
            isinstance(v, dict) and "train" in v for v in prev.values()) else prev.get("by_source", {})
        if "source" in prev:                       # flat single-source layout
            book = {prev["source"]: {k: v for k, v in prev.items() if k != "source"}}
    book[args.source] = {k: v for k, v in summary.items() if k != "source"}
    save_json(out_json, {"by_source": book})
    man.results = {t: v["location_accuracy_alpha"] for t, v in summary["targets"].items()}
    man.write(index / "manifest_attr_head.json")
    print(f"wrote {index / 'attr_head.json'}")


if __name__ == "__main__":
    main()
