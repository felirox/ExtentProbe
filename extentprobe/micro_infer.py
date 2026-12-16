"""CPU inference for supplementary tables: RecLMIS distinct-text mismatched prompts,
BUSI perturbation word-restoration, and validation-split threshold rule selection.

Runs on CPU (`CUDA_VISIBLE_DEVICES=""`) after `scripts/get_data.sh`,
`scripts/get_checkpoints.sh`, `scripts/setup_medclipseg.sh`, and `scripts/setup_reclmis.sh`,
writing the per-image score tables into `data/scores/`:
  1. `reclmis_micro1_scores.parquet` and `reclmis_shuffled_lvit.csv`:
     RecLMIS on QaTa-COV19 (n=2,113) under native-register zero-collision `shuffled_lvit`.
  2. `medclipseg_busi_restoration.parquet`:
     Published MedCLIPSeg on BUSI (n=78) across released perturbation captions and
     attribute-restored variants (`ml_restored_*`, `od_restored_*`).
  3. `kvasir_val_area_rules_barepool.parquet` and `busi_val_area_rules_barepool.parquet`:
     Evaluation of all 12 label-free threshold rules on Kvasir-SEG Val (n=100) and
     BUSI Val (n=78) across the bare size prompts (`null`, `x_bare_small/medium/large`).

Usage:
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m extentprobe.micro_infer
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import hashlib
import json
import os
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from extentprobe.area_channel import dsc_native, topk
from extentprobe.area_rules import (
    KS,
    SIDE,
    _boundary,
    _compactness,
    k_agree,
    k_criterion,
    k_drop,
    k_grad,
    k_otsu,
    k_plateau,
)
from extentprobe.mcs import build_loader, load_config, mc_forward, mcs_path
from extentprobe.paths import CAPTIONS, CHECKPOINTS, MAPS, MEDCLIPSEG_DATA, RECLMIS_REPO, ROOT, SCORES
from extentprobe.prompt_ensemble import best_dsc

OUT_DIR = SCORES
CKPT_DIGESTS_JSON = ROOT / "paper/data/ckpt_digests.json"
BASE_MC_SEED = 20260921
CPU_MC_SAMPLES = 1
CPU_WORKERS = 4

CKPTS = {
    "reclmis_covid19": CHECKPOINTS / "reclmis/covid19.pth",
    "medclipseg_busi": CHECKPOINTS / "medclipseg/BUSI/trained_models/seed666/MedCLIPSeg_unimedclip_ViT-B-16_latest.pth",
    "medclipseg_kvasir": CHECKPOINTS / "medclipseg/Kvasir/trained_models/seed666/MedCLIPSeg_unimedclip_ViT-B-16_latest.pth",
}

EXPECTED_SHA256 = {
    "reclmis_covid19": "9227ee7b424100f8695b59ff8aa744933ac996654852be4cf1f0335c16d72ee8",
    "medclipseg_busi": "14fe67e2145e18b42ea7a4a3c52b751ed34cffdf69c4189c98b7fd293c5e5b31",
    "medclipseg_kvasir": "dfc76ba75d0aa4b6ec8e05fee72909aa8b399baebc97ae9427cad70c4fc4df1c",
}


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_cpu_environment_and_ckpts() -> dict:
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "Must run with CUDA_VISIBLE_DEVICES='' (strictly zero GPU)"
    assert not torch.cuda.is_available(), "CUDA must be hidden in zero-GPU CPU mode"
    n_threads = int(os.environ.get("OMP_NUM_THREADS", "2"))
    torch.set_num_threads(n_threads)

    ref_digests = json.loads(CKPT_DIGESTS_JSON.read_text())["files"]
    ref_sha_set = {entry["sha256"] for entry in ref_digests}
    verified_ckpts = {}
    for key, p in CKPTS.items():
        digest = sha256_file(p)
        assert digest == EXPECTED_SHA256[key], f"{key} SHA-256 mismatch: {digest} != {EXPECTED_SHA256[key]}"
        assert digest in ref_sha_set, f"{key} SHA-256 not found in ckpt_digests.json"
        verified_ckpts[key] = {"path": str(p), "bytes": p.stat().st_size, "sha256": digest}

    print(
        f"[env] Verified zero-GPU CPU mode (OMP_NUM_THREADS={n_threads}, torch_threads={torch.get_num_threads()}) & all 3 checkpoint SHA-256s",
        flush=True,
    )
    return {
        "device": "cpu",
        "omp_num_threads": n_threads,
        "torch_version": torch.__version__,
        "checkpoints": verified_ckpts,
    }


# ==============================================================================
# G-Micro1: RecLMIS native-register zero-collision shuffled_lvit on CPU
# ==============================================================================


def pad_lvit_text(desc: str) -> str:
    count = len(desc.split())
    if count < 9:
        return desc + " EOF XXX" * (9 - count)
    return desc


def build_zero_collision_derangement(captions: list[str], seed: int = 0) -> np.ndarray:
    n = len(captions)
    counts = pd.Series(captions).value_counts()
    assert int(counts.iloc[0]) <= n // 2, f"Max multiplicity {counts.iloc[0]} > {n // 2}"
    caps_arr = np.asarray(captions, dtype=object)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    for i in range(n):
        if caps_arr[perm[i]] == caps_arr[i]:
            valid_js = np.flatnonzero((caps_arr[perm] != caps_arr[i]) & (caps_arr != caps_arr[perm[i]]))
            assert len(valid_js) > 0, f"No valid swap partner at index {i}"
            j = int(rng.choice(valid_js))
            perm[i], perm[j] = perm[j], perm[i]
    assert sorted(perm.tolist()) == list(range(n))
    assert int(np.sum(perm == np.arange(n))) == 0
    assert int(np.sum(caps_arr[perm] == caps_arr)) == 0
    return perm


def run_g_micro1() -> dict:
    t0 = time.time()
    rec_root = RECLMIS_REPO
    cap_dir = CAPTIONS / "Covid19"
    stored_dir = SCORES / "reclmis_scores"

    lvit_rows = [
        json.loads(line)
        for line in (cap_dir / "x_lvit_original.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(lvit_rows) == 2113
    orig_caps = [str(r["Description"]) for r in lvit_rows]
    mask_keys = [str(r["Image"]) for r in lvit_rows]
    perm = build_zero_collision_derangement(orig_caps, seed=0)
    shuf_caps = [orig_caps[p] for p in perm]
    shuf_src_imgs = [mask_keys[p].removeprefix("mask_") for p in perm]

    orig_map = dict(zip(mask_keys, orig_caps))
    shuf_map = dict(zip(mask_keys, shuf_caps))
    shuf_src_by_img = {mk.removeprefix("mask_"): src for mk, src in zip(mask_keys, shuf_src_imgs)}
    orig_by_img = {mk.removeprefix("mask_"): cap for mk, cap in zip(mask_keys, orig_caps)}

    # Monkey-patch .cuda() in-memory so RecLMIS runs on CPU
    orig_tensor_cuda = torch.Tensor.cuda
    orig_module_cuda = torch.nn.Module.cuda
    torch.Tensor.cuda = lambda self, device=None, *a, **kw: self
    torch.nn.Module.cuda = lambda self, device=None: self

    old_cwd = os.getcwd()
    sys.path.insert(0, str(rec_root))
    try:
        os.chdir(rec_root)
        import Config_covid19 as rec_cfg
        from Load_Dataset import ImageToImage2D, ValGenerator
        from nets.RecLMIS import RecLMIS
        from sklearn.metrics import jaccard_score
        from torch.utils.data import DataLoader, Subset

        checkpoint = torch.load(str(CKPTS["reclmis_covid19"]), map_location="cpu")
        config_vit = rec_cfg.get_ViT_config()
        model = RecLMIS(rec_cfg, config_vit, n_channels=rec_cfg.n_channels, n_classes=rec_cfg.n_labels)
        load_res = model.load_state_dict(checkpoint["state_dict"], strict=False)
        model.eval()
        tf_test = ValGenerator(output_size=[rec_cfg.img_size, rec_cfg.img_size])
        test_dataset_dir = str(rec_root / "datasets" / "Covid19" / "Test_Folder") + "/"

        # 1) 32-image CPU spot check of x_lvit_original against stored reclmis_scores/x_lvit_original.csv
        ds_orig = ImageToImage2D(
            test_dataset_dir,
            rec_cfg.task_name,
            {k: pad_lvit_text(v) for k, v in orig_map.items()},
            tf_test,
            image_size=rec_cfg.img_size,
            data_name=rec_cfg.task_name,
            token_len=rec_cfg.token_len,
            config=rec_cfg,
            mode="val",
        )
        st_orig = pd.read_csv(stored_dir / "x_lvit_original.csv").set_index("image")
        spot_diffs = []
        with torch.no_grad():
            for sb, names in DataLoader(Subset(ds_orig, list(range(32))), batch_size=32, shuffle=False):
                out_p, _, _ = model(sb["image"], sb["label"], sb["text_token"], sb["text_mask"], mode="test")
                pred_b = (out_p > 0.5).float().numpy()
                labs_b = sb["label"].numpy()
                for idx_i, im_n in enumerate(names):
                    l_i = labs_b[idx_i].reshape(-1).astype(np.float32)
                    p_i = pred_b[idx_i].reshape(-1).astype(np.float32)
                    d_i = float(2.0 * np.sum(l_i * p_i) / (np.sum(l_i) + np.sum(p_i) + 1e-5))
                    spot_diffs.append(abs(d_i - float(st_orig.loc[str(im_n), "dice"])))
        spot_mean_diff_pct = float(np.mean(spot_diffs) * 100.0)
        assert spot_mean_diff_pct < 0.05, f"CPU spot check drift too large: {spot_mean_diff_pct:.4f}pt"
        print(f"[G-Micro1] 32-image CPU spot-check vs stored x_lvit_original.csv: mean_abs_diff={spot_mean_diff_pct:.4f}pt", flush=True)

        # 2) Full 2,113-image CPU evaluation of zero-collision native-register `shuffled_lvit`
        ds_shuf = ImageToImage2D(
            test_dataset_dir,
            rec_cfg.task_name,
            {k: pad_lvit_text(v) for k, v in shuf_map.items()},
            tf_test,
            image_size=rec_cfg.img_size,
            data_name=rec_cfg.task_name,
            token_len=rec_cfg.token_len,
            config=rec_cfg,
            mode="val",
        )
        loader = DataLoader(ds_shuf, batch_size=32, shuffle=False)
        recs = []
        n_batches = len(loader)
        with torch.no_grad():
            for b_idx, (sb, names) in enumerate(loader, 1):
                out_p, _, _ = model(sb["image"], sb["label"], sb["text_token"], sb["text_mask"], mode="test")
                pred_b = (out_p > 0.5).float().numpy()
                labs_b = sb["label"].numpy()
                for idx_i, im_n in enumerate(names):
                    img_name = str(im_n)
                    lab = labs_b[idx_i].reshape(rec_cfg.img_size, rec_cfg.img_size)
                    pred_bin = pred_b[idx_i].reshape(rec_cfg.img_size, rec_cfg.img_size)
                    tmp_lbl = lab.astype(np.float32)
                    tmp_pred = pred_bin.astype(np.float32)
                    dice_rec = float(2.0 * np.sum(tmp_lbl * tmp_pred) / (np.sum(tmp_lbl) + np.sum(tmp_pred) + 1e-5))
                    iou_rec = float(jaccard_score(tmp_lbl.reshape(-1), tmp_pred.reshape(-1)))
                    gt_bool = lab > 0
                    pr_bool = pred_bin > 0.5
                    tp = int(np.logical_and(gt_bool, pr_bool).sum())
                    fp = int(np.logical_and(~gt_bool, pr_bool).sum())
                    fn = int(np.logical_and(gt_bool, ~pr_bool).sum())
                    tn = int(np.logical_and(~gt_bool, ~pr_bool).sum())
                    denom = int(gt_bool.sum() + pr_bool.sum())
                    dsc_exact = 1.0 if denom == 0 else float(2.0 * tp / denom)
                    recs.append(
                        {
                            "condition": "shuffled_lvit",
                            "image": img_name,
                            "caption": shuf_map[f"mask_{img_name}"],
                            "dice": dice_rec,
                            "dsc_exact": dsc_exact,
                            "iou": iou_rec,
                            "n_gt": int(gt_bool.sum()),
                            "n_pred": int(pr_bool.sum()),
                            "tp": tp,
                            "fp": fp,
                            "fn": fn,
                            "tn": tn,
                            "px": int(rec_cfg.img_size * rec_cfg.img_size),
                        }
                    )
                if b_idx % 15 == 0 or b_idx == n_batches:
                    print(
                        f"[G-Micro1] shuffled_lvit batch {b_idx}/{n_batches} ({len(recs)}/2113, {time.time()-t0:.1f}s)",
                        flush=True,
                    )

        df_shuf = pd.DataFrame(recs).sort_values("image").reset_index(drop=True)
        csv_out = df_shuf[["image", "dice", "iou", "caption"]].copy()
        csv_out["orig_caption"] = csv_out["image"].map(orig_by_img)
        csv_out["donor_image"] = csv_out["image"].map(shuf_src_by_img)
        assert int((csv_out["caption"] == csv_out["orig_caption"]).sum()) == 0
        csv_out.to_csv(OUT_DIR / "reclmis_shuffled_lvit.csv", index=False)
        df_shuf.to_parquet(OUT_DIR / "reclmis_micro1_scores.parquet", index=False)

        summary = {
            "device": "cpu",
            "missing_keys": list(load_res.missing_keys),
            "unexpected_keys": list(load_res.unexpected_keys),
            "shuffled_lvit_seed": 0,
            "shuffled_lvit_same_text_collisions": 0,
            "spot_check_32_x_lvit_original_mean_abs_diff_pct": round(spot_mean_diff_pct, 5),
            "shuffled_lvit_n": len(df_shuf),
            "shuffled_lvit_mean_dice_pct": float(df_shuf["dice"].mean() * 100.0),
            "shuffled_lvit_mean_dsc_exact_pct": float(df_shuf["dsc_exact"].mean() * 100.0),
            "shuffled_lvit_mean_iou_pct": float(df_shuf["iou"].mean() * 100.0),
            "wall_seconds": round(time.time() - t0, 2),
        }
        (OUT_DIR / "reclmis_micro1_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(
            f"[G-Micro1] DONE shuffled_lvit n=2113 DSC={summary['shuffled_lvit_mean_dice_pct']:.2f}% ({summary['wall_seconds']}s)",
            flush=True,
        )
        return summary
    finally:
        os.chdir(old_cwd)
        if str(rec_root) in sys.path:
            sys.path.remove(str(rec_root))
        torch.Tensor.cuda = orig_tensor_cuda
        torch.nn.Module.cuda = orig_module_cuda


# ==============================================================================
# G-Micro2: BUSI Word-Restoration + Strict Val Threshold Selection on CPU
# ==============================================================================

PAT_BUSI_ORIG = re.compile(
    r"^(?P<count>\w+)\s+"
    r"(?P<size>small|medium|large)\s+"
    r"(?P<shape>\S+?)\s+"
    r"(?P<dx>benign|malignant|regular|irregular)\s+"
    r"(?P<noun>tumors?)\s+at\s+the\s+(?P<loc>.+?)\s+in\s+the\s+breast\s+ultrasound\s+image\.$",
    re.I,
)
PAT_BUSI_ML = re.compile(
    r"^(?P<count>\w+)\s+"
    r"(?P<size>small|medium|large)\s+"
    r"(?P<shape>\S+?)\s+"
    r"(?P<dx>benign|malignant|regular|irregular)\s+"
    r"(?P<noun>tumors?)\s+in\s+the\s+breast\s+ultrasound\s+image\.$",
    re.I,
)
PAT_BUSI_OD = re.compile(
    r"^(?P<count>\w+)\s+"
    r"(?P<size>small|medium|large)\s+"
    r"(?P<shape>\S+?)\s+"
    r"(?P<dx>benign|malignant|regular|irregular)\s+"
    r"(?P<noun>tumors?)\s+with\s+irregular\s+boundaries\s+and\s+complex\s+internal\s+texture\s+"
    r"at\s+the\s+(?P<loc>.+?)\s+in\s+the\s+breast\s+ultrasound\s+image\.$",
    re.I,
)


def build_busi_restoration_frames(prompt_dir: Path) -> tuple[dict[str, list[dict]], dict]:
    orig_df = pd.read_excel(prompt_dir / "Test_text_original.xlsx")
    ml_df = pd.read_excel(prompt_dir / "Test_text_missing_location.xlsx")
    od_df = pd.read_excel(prompt_dir / "Test_text_overdescriptive.xlsx")

    orig_map = dict(zip(orig_df["Image"].astype(str), orig_df["Description"].astype(str)))
    gt_map = dict(zip(orig_df["Image"].astype(str), orig_df["Ground Truth"].astype(str)))
    ml_map = dict(zip(ml_df["Image"].astype(str), ml_df["Description"].astype(str)))
    od_map = dict(zip(od_df["Image"].astype(str), od_df["Description"].astype(str)))
    assert set(orig_map) == set(ml_map) == set(od_map)

    conds: dict[str, list[dict]] = {
        "orig_rerun": [],
        "missing_location": [],
        "ml_restored_size": [],
        "ml_restored_shape": [],
        "ml_restored_size_shape": [],
        "overdescriptive": [],
        "od_restored_size": [],
        "od_stripped_irreg_suffix": [],
        "od_restored_size_and_no_irreg": [],
    }
    stats = {
        "n_total": len(orig_df),
        "n_lesion": 0,
        "n_normal": 0,
        "ml_size_changed_count": 0,
        "ml_shape_changed_count": 0,
        "ml_shape_redrawn_to_irregular_on_benign": 0,
        "od_size_changed_count": 0,
        "od_loc_changed_count": 0,
    }

    for img in orig_df["Image"].astype(str):
        gt_name = gt_map[img]
        raw_o, raw_ml, raw_od = orig_map[img], ml_map[img], od_map[img]
        so, sml, sod = raw_o.strip(), raw_ml.strip(), raw_od.strip()

        def add(cname: str, desc: str):
            conds[cname].append({"Image": img, "Ground Truth": gt_name, "Description": desc})

        add("orig_rerun", raw_o)
        add("missing_location", raw_ml)
        add("overdescriptive", raw_od)

        if so.lower().startswith("no tumor"):
            stats["n_normal"] += 1
            add("ml_restored_size", raw_ml)
            add("ml_restored_shape", raw_ml)
            add("ml_restored_size_shape", raw_ml)
            add("od_restored_size", raw_od)
            add("od_stripped_irreg_suffix", raw_od)
            add("od_restored_size_and_no_irreg", raw_od)
            continue

        stats["n_lesion"] += 1
        mo = PAT_BUSI_ORIG.match(so)
        mml = PAT_BUSI_ML.match(sml)
        mod = PAT_BUSI_OD.match(sod)
        assert mo and mml and mod, f"BUSI parse failed on {img}"

        o_size, o_shape, o_loc = mo.group("size").lower(), mo.group("shape"), mo.group("loc")
        ml_cnt, ml_size, ml_shape, ml_dx, ml_noun = (
            mml.group("count"),
            mml.group("size").lower(),
            mml.group("shape"),
            mml.group("dx"),
            mml.group("noun"),
        )
        od_cnt, od_size, od_shape, od_dx, od_noun, od_loc = (
            mod.group("count"),
            mod.group("size").lower(),
            mod.group("shape"),
            mod.group("dx"),
            mod.group("noun"),
            mod.group("loc"),
        )

        if ml_size != o_size:
            stats["ml_size_changed_count"] += 1
        if ml_shape.lower() != o_shape.lower():
            stats["ml_shape_changed_count"] += 1
        if ml_shape.lower() == "irregular" and ml_dx.lower() == "benign":
            stats["ml_shape_redrawn_to_irregular_on_benign"] += 1
        if od_size != o_size:
            stats["od_size_changed_count"] += 1
        if od_loc.lower() != o_loc.lower():
            stats["od_loc_changed_count"] += 1

        add("ml_restored_size", f"{ml_cnt} {o_size} {ml_shape} {ml_dx} {ml_noun} in the breast ultrasound image.")
        add("ml_restored_shape", f"{ml_cnt} {ml_size} {o_shape} {ml_dx} {ml_noun} in the breast ultrasound image.")
        add("ml_restored_size_shape", f"{ml_cnt} {o_size} {o_shape} {ml_dx} {ml_noun} in the breast ultrasound image.")
        add(
            "od_restored_size",
            f"{od_cnt} {o_size} {od_shape} {od_dx} {od_noun} with irregular boundaries and complex internal texture at the {od_loc} in the breast ultrasound image.",
        )
        add(
            "od_stripped_irreg_suffix",
            f"{od_cnt} {od_size} {o_shape} {od_dx} {od_noun} at the {od_loc} in the breast ultrasound image.",
        )
        add(
            "od_restored_size_and_no_irreg",
            f"{od_cnt} {o_size} {o_shape} {od_dx} {od_noun} at the {od_loc} in the breast ultrasound image.",
        )

    return conds, stats


def build_medclipseg_cpu_model(cfg, ckpt: Path):
    cfg.MODEL.DEVICE = "cpu"
    with mcs_path():
        from trainers import build_medclipseg_unimedclip

        model = build_medclipseg_unimedclip(cfg)
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        model.load_state_dict(sd["model"])
        model.eval().to("cpu")
    cfg.DATASET["RGB"] = False
    return model


def load_gt_mask(label_dir: Path, name: str) -> np.ndarray:
    p = label_dir / name
    if not p.exists():
        m = sorted(label_dir.glob(Path(name).stem + ".*"))
        assert m, f"Missing label {name} in {label_dir}"
        p = m[0]
    return np.array(Image.open(p).convert("L")) > 127


def _score_unique_busi_shard(args: tuple) -> dict[tuple[str, str], dict]:
    """Worker: score a shard of unique (Image, Description) BUSI test pairs with 1 thread on CPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    shard_id, unique_rows, test_dir_str, num_samples = args
    test_dir = Path(test_dir_str)
    label_dir = test_dir / "label"

    cfg = load_config(
        "BUSI", output_dir="", seed=666, data_percentage=100, source_dataset="BUSI", prompt_design="original"
    )
    model = build_medclipseg_cpu_model(cfg, CKPTS["medclipseg_busi"])
    cfg.DATASET.NAME = "BUSI"
    cfg.DATASET.TEST_PATH = str(test_dir) + "/"

    loader = build_loader(cfg, unique_rows, batch_size=16)
    out: dict[tuple[str, str], dict] = {}
    t0 = time.time()
    for b_idx, batch in enumerate(loader):
        images = batch["image"]
        texts = list(batch["text_prompt"])
        seed = BASE_MC_SEED + 10000 * shard_id + 100 * b_idx
        mc = mc_forward(model, images, texts, num_samples=num_samples, seed=seed)
        for i, (img_name, mask_name) in enumerate(zip(batch["image_name"], batch["mask_name"])):
            gt = load_gt_mask(label_dir, str(mask_name))
            prob = mc.mean_prob[i]
            pred_224 = (prob > 0.5).astype(np.uint8)
            if pred_224.shape != gt.shape:
                pred_nat = cv2.resize(pred_224, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST).astype(
                    bool
                )
            else:
                pred_nat = pred_224.astype(bool)
            n_gt = int(gt.sum())
            n_pred = int(pred_nat.sum())
            if n_gt == 0 and n_pred == 0:
                dsc_val = 1.0
            elif n_gt == 0 or n_pred == 0:
                dsc_val = 0.0
            else:
                dsc_val = float(2.0 * int(np.logical_and(gt, pred_nat).sum()) / (n_gt + n_pred))
            cap_clean = str(texts[i]).strip()
            out[(str(img_name), cap_clean)] = {
                "mask": str(mask_name),
                "dsc": dsc_val,
                "n_gt": n_gt,
                "n_pred": n_pred,
                "gt_empty": int(n_gt == 0),
                "h": int(gt.shape[0]),
                "w": int(gt.shape[1]),
                "mc_seed": seed,
                "num_samples": num_samples,
            }
    print(f"[G-Micro2-Worker] BUSI shard {shard_id} scored {len(out)} unique pairs in {time.time()-t0:.1f}s", flush=True)
    return out


def _eval_val_worker(args: tuple) -> tuple[str, pd.DataFrame, dict]:
    """Worker: evaluate 12 label-free threshold rules strictly on Val_Folder with 1 CPU thread."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    source_tag, ckpt_key, val_dir_str, num_samples = args
    cfg = load_config(
        source_tag, output_dir="", seed=666, data_percentage=100, source_dataset=source_tag, prompt_design="original"
    )
    model = build_medclipseg_cpu_model(cfg, CKPTS[ckpt_key])
    df_val, sum_val = eval_val_barepool_area_rules_cpu(
        model, cfg, source_tag=source_tag, val_dir=Path(val_dir_str), num_samples=num_samples, batch_size=16
    )
    return source_tag, df_val, sum_val


def eval_val_barepool_area_rules_cpu(
    model,
    cfg,
    source_tag: str,
    val_dir: Path,
    num_samples: int = CPU_MC_SAMPLES,
    batch_size: int = 32,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate all 12 label-free threshold rules strictly on Val_Folder (zero test peeking!)."""
    t0 = time.time()
    cfg.DATASET.NAME = source_tag
    cfg.DATASET.TEST_PATH = str(val_dir) + "/"
    img_dir = val_dir / "img"
    label_dir = val_dir / "label"
    imgs = sorted(p.name for p in img_dir.iterdir() if p.is_file())

    stored_mc_val_null = MAPS / "mc_val" / source_tag / "medclipseg/null"
    bare_prompts = {
        "x_bare_small": "a small region in the image.",
        "x_bare_medium": "a medium region in the image.",
        "x_bare_large": "a large region in the image.",
    }
    prob_maps: dict[str, dict[str, np.ndarray]] = {"null": {}, **{k: {} for k in bare_prompts}}
    mask_names: dict[str, str] = {}
    for img_name in imgs:
        if (label_dir / img_name).exists():
            mask_names[img_name] = img_name
        else:
            m = sorted(label_dir.glob(Path(img_name).stem + ".*"))
            assert m
            mask_names[img_name] = m[0].name
        f_npz = stored_mc_val_null / f"{Path(img_name).stem}.npz"
        if f_npz.exists():
            prob_maps["null"][img_name] = np.load(f_npz)["p_bar"].astype(np.float32)

    if len(prob_maps["null"]) != len(imgs):
        bare_prompts = {"null": "a medical image", **bare_prompts}

    for cond_name, prompt_text in bare_prompts.items():
        rows = [{"Image": im, "Ground Truth": mask_names[im], "Description": prompt_text} for im in imgs]
        loader = build_loader(cfg, rows, batch_size=batch_size)
        for b_idx, batch in enumerate(loader):
            images = batch["image"]
            texts = list(batch["text_prompt"])
            seed = BASE_MC_SEED + 1000 * b_idx
            mc = mc_forward(model, images, texts, num_samples=num_samples, seed=seed)
            for i, img_name in enumerate(batch["image_name"]):
                prob_maps[cond_name][str(img_name)] = mc.mean_prob[i].astype(np.float32)

    pool_keys = ["x_bare_small", "x_bare_medium", "x_bare_large"]
    rule_names = ["half", "otsu", "drop", "plateau", "agree", "grad", "compact", "gradimg", "gradcomp", "contrast", "gradwin", "gdrop"]
    rows_out = []
    for img_name in imgs:
        gt = load_gt_mask(label_dir, mask_names[img_name])
        P = np.stack([prob_maps[c][img_name] for c in pool_keys])
        s = P.mean(0)
        p_null = prob_maps["null"][img_name]
        sd = np.sort(s.ravel())[::-1]

        im_gray = cv2.imread(str(img_dir / img_name), cv2.IMREAD_GRAYSCALE)
        extra_image = cv2.resize(im_gray, (SIDE, SIDE)).astype(np.float32) / 255.0 if im_gray is not None else s

        k_half = int((s > 0.5).sum())
        if k_half == 0:
            ks = {r: 0 for r in rule_names}
        else:
            kd, kg = k_drop(sd), k_grad(s)
            gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3)
            gmap = np.sqrt(gx * gx + gy * gy)
            ix = cv2.Sobel(extra_image, cv2.CV_32F, 1, 0, ksize=3)
            iy = cv2.Sobel(extra_image, cv2.CV_32F, 0, 1, ksize=3)
            imap = np.sqrt(ix * ix + iy * iy)
            tot = float(s.sum())
            n_px = s.size

            def _grad_of(g):
                def f(m):
                    b = _boundary(m)
                    return float(g[b].mean()) if b.any() else -np.inf

                return f

            def _compact(m):
                return _compactness(m)

            def _contrast(m):
                k = int(m.sum())
                if k == 0 or k == n_px:
                    return -np.inf
                si = float(s[m].sum())
                return si / k - (tot - si) / (n_px - k)

            k_null_area = int((p_null > 0.5).sum())
            win = KS[(KS >= max(k_null_area // 4, 1)) & (KS <= max(k_null_area * 4, 2))]
            ks = {
                "half": k_half,
                "otsu": k_otsu(s),
                "drop": kd,
                "plateau": k_plateau(sd),
                "agree": k_agree(s, P),
                "grad": kg,
                "compact": k_criterion(s, _compact),
                "gradimg": k_criterion(s, _grad_of(imap)),
                "gradcomp": k_criterion(s, lambda m: _grad_of(gmap)(m) * _compact(m)),
                "contrast": k_criterion(s, _contrast),
                "gradwin": k_criterion(s, _grad_of(gmap), win if len(win) else KS),
                "gdrop": int(round(np.sqrt(max(kd, 1) * max(kg, 1)))),
            }
        ks["gt"] = int(round(gt.mean() * s.size))
        row = {
            "source": source_tag,
            "dataset": f"{source_tag}_Val",
            "image": img_name,
            "gt_area": float(gt.mean()),
            "gt_empty": int(not gt.any()),
            "dsc__null": float(dsc_native(p_null > 0.5, gt)),
            "best__ens": float(best_dsc(s, gt)),
        }
        for rname, kval in ks.items():
            row[f"ens__{rname}"] = float(dsc_native(topk(s, kval), gt))
            row[f"k__{rname}"] = int(kval)
        rows_out.append(row)

    df_val = pd.DataFrame(rows_out)
    rule_means = {r: float(df_val[f"ens__{r}"].mean() * 100.0) for r in rule_names}
    ranked = sorted(rule_means.items(), key=lambda kv: kv[1], reverse=True)
    val_summary = {
        "split": f"{source_tag} Val_Folder",
        "n": len(df_val),
        "null_dsc_pct": float(df_val["dsc__null"].mean() * 100.0),
        "gt_area_cut_dsc_pct": float(df_val["ens__gt"].mean() * 100.0),
        "best_cut_dsc_pct": float(df_val["best__ens"].mean() * 100.0),
        "selected_rule": ranked[0][0],
        "selected_rule_val_dsc_pct": ranked[0][1],
        "ranked_rules_pct": dict(ranked),
        "num_samples_barepool": num_samples,
        "seconds": round(time.time() - t0, 2),
    }
    print(
        f"[Val-Select-CPU] {source_tag} Val (n={len(df_val)}) winner={ranked[0][0]} "
        f"({ranked[0][1]:.2f}% vs null {val_summary['null_dsc_pct']:.2f}%; top-3={ranked[:3]}) ({val_summary['seconds']}s)",
        flush=True,
    )
    return df_val, val_summary


def run_g_micro2() -> dict:
    import multiprocessing as mp

    t0 = time.time()
    data_ext = MEDCLIPSEG_DATA
    prompt_base = MEDCLIPSEG_DATA
    perturb_dir = SCORES / "perturbation_audit"

    summary: dict = {
        "device": "cpu",
        "num_samples": CPU_MC_SAMPLES,
        "cpu_workers": CPU_WORKERS,
        "busi": {},
        "val_rule_selection": {},
    }

    # Build all 9 BUSI restoration conditions & deduplicate unique (Image, Description) pairs (702 -> 483)
    busi_conds, busi_parse_stats = build_busi_restoration_frames(prompt_base / "BUSI" / "Prompts_Folder")
    unique_map: dict[tuple[str, str], dict] = {}
    for rows in busi_conds.values():
        for r in rows:
            key = (str(r["Image"]), str(r["Description"]).strip())
            if key not in unique_map:
                unique_map[key] = {"Image": str(r["Image"]), "Ground Truth": str(r["Ground Truth"]), "Description": str(r["Description"]).strip()}
    unique_list = [unique_map[k] for k in sorted(unique_map.keys())]
    mid = len(unique_list) // 2
    busi_shard0 = unique_list[:mid]
    busi_shard1 = unique_list[mid:]
    busi_test_str = str(data_ext / "BUSI" / "Test_Folder")

    print(
        f"[G-Micro2-CPU] Launching {CPU_WORKERS} parallel single-thread CPU workers: "
        f"BUSI unique pairs={len(unique_list)} ({len(busi_shard0)}+{len(busi_shard1)}), BUSI Val=78x3, Kvasir Val=100x3...",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=CPU_WORKERS, mp_context=ctx) as ex:
        fut_b0 = ex.submit(_score_unique_busi_shard, (0, busi_shard0, busi_test_str, CPU_MC_SAMPLES))
        fut_b1 = ex.submit(_score_unique_busi_shard, (1, busi_shard1, busi_test_str, CPU_MC_SAMPLES))
        fut_bv = ex.submit(_eval_val_worker, ("BUSI", "medclipseg_busi", str(data_ext / "BUSI" / "Val_Folder"), CPU_MC_SAMPLES))
        fut_kv = ex.submit(_eval_val_worker, ("Kvasir", "medclipseg_kvasir", str(data_ext / "Kvasir" / "Val_Folder"), CPU_MC_SAMPLES))

        pair_scores = {}
        pair_scores.update(fut_b0.result())
        pair_scores.update(fut_b1.result())
        _, df_busi_val, sum_busi_val = fut_bv.result()
        _, df_kv_val, sum_kv_val = fut_kv.result()

    # Reconstruct full 9-condition BUSI DataFrame from exact deduplicated pair_scores
    recs = []
    sum_busi = {}
    for cond_name, rows in busi_conds.items():
        c_recs = []
        for r in rows:
            im = str(r["Image"])
            cap = str(r["Description"]).strip()
            sc = pair_scores[(im, cap)]
            c_recs.append(
                {
                    "source": "BUSI",
                    "dataset": "BUSI",
                    "condition": cond_name,
                    "image": im,
                    "mask": sc["mask"],
                    "caption": cap,
                    "dsc": sc["dsc"],
                    "n_gt": sc["n_gt"],
                    "n_pred": sc["n_pred"],
                    "gt_empty": sc["gt_empty"],
                    "h": sc["h"],
                    "w": sc["w"],
                    "mc_seed": sc["mc_seed"],
                    "num_samples": sc["num_samples"],
                }
            )
        df_c = pd.DataFrame(c_recs)
        recs.append(df_c)
        les = df_c[df_c["gt_empty"] == 0]
        emp = df_c[df_c["gt_empty"] == 1]
        sum_busi[cond_name] = {
            "n": len(df_c),
            "dice_all": float(df_c["dsc"].mean() * 100.0),
            "dice_lesion": float(les["dsc"].mean() * 100.0) if len(les) else None,
            "n_empty": len(emp),
            "fp_empty": int((emp["n_pred"] > 0).sum()) if len(emp) else 0,
            "num_samples": CPU_MC_SAMPLES,
        }
        print(
            f"[G-Micro2-CPU] BUSI->BUSI {cond_name:28s} n={len(df_c):3d} "
            f"all={sum_busi[cond_name]['dice_all']:6.2f}% "
            f"lesion={sum_busi[cond_name]['dice_lesion']:6.2f}% "
            f"fp={sum_busi[cond_name]['fp_empty']}",
            flush=True,
        )

    df_busi = pd.concat(recs, ignore_index=True)

    for c_check, p_name in [("orig_rerun", "original"), ("missing_location", "missing_location"), ("overdescriptive", "overdescriptive")]:
        p_csv = perturb_dir / f"BUSI__BUSI__{p_name}.csv"
        if p_csv.exists():
            p_df = pd.read_csv(p_csv).sort_values("image").reset_index(drop=True)
            cur = df_busi[df_busi["condition"] == c_check].sort_values("image").reset_index(drop=True)
            mean_diff = float((cur["dsc"].mean() - p_df["dsc"].mean()) * 100.0)
            sum_busi[c_check]["cpu_minus_gpu30mc_pts"] = round(mean_diff, 4)
            print(f"[Micro2-CPU] BUSI {c_check}: CPU-{CPU_MC_SAMPLES}MC minus GPU-30MC = {mean_diff:+.3f}pt", flush=True)

    df_busi.to_parquet(OUT_DIR / "medclipseg_busi_restoration.parquet", index=False)
    df_busi_val.to_parquet(OUT_DIR / "busi_val_area_rules_barepool.parquet", index=False)
    df_kv_val.to_parquet(OUT_DIR / "kvasir_val_area_rules_barepool.parquet", index=False)

    summary["busi"] = {
        "parse_stats": busi_parse_stats,
        "unique_image_caption_pairs_scored": len(unique_list),
        "total_condition_rows": int(len(df_busi)),
        "conditions": sum_busi,
    }
    summary["val_rule_selection"]["BUSI"] = sum_busi_val
    summary["val_rule_selection"]["Kvasir"] = sum_kv_val
    summary["wall_seconds"] = round(time.time() - t0, 2)
    (OUT_DIR / "busi_perturbation_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    env_info = verify_cpu_environment_and_ckpts()
    g1 = run_g_micro1()
    g2 = run_g_micro2()
    finished_at = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    manifest = {
        "started_at": started_at,
        "finished_at": finished_at,
        "total_wall_seconds": round(time.time() - t_all, 2),
        "environment": env_info,
        "reclmis_wall_seconds": g1["wall_seconds"],
        "medclipseg_wall_seconds": g2["wall_seconds"],
    }
    (OUT_DIR / "manifest_micro_infer.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"[DONE] CPU micro-inference completed in {manifest['total_wall_seconds']}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
