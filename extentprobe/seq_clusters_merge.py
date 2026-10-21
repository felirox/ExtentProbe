"""Merge clusters that contain byte-identical decoded images (md5 of RGB) within and across targets
(union-find over the clu05/clu06/clu07 labels of seq_clusters.parquet). Exact copies are one observation.
Writes data/scores/seq_clusters_v2.parquet (same columns) and seq_clusters_v2_summary.json."""
# The module docstring is written into the summary JSON as its "rule" field.
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from extentprobe.paths import MEDCLIPSEG_DATA, SCORES
I = SCORES; D = MEDCLIPSEG_DATA
S = pd.read_parquet(I / "seq_clusters.parquet")
md5 = []
for t, im in zip(S["T"], S["image"]):
    f = D / t / "Test_Folder" / "img" / str(im)
    md5.append(hashlib.md5(np.asarray(Image.open(f).convert("RGB")).tobytes()).hexdigest() if f.exists() else None)
S["md5"] = md5
assert S["md5"].notna().all(), S[S["md5"].isna()].head()
out = S[["T", "image"]].copy(); summ = {}
for c in ["clu05", "clu06", "clu07"]:
    lab = (S["T"] + "|" + S[c].astype(str)).tolist(); par = {l: l for l in lab}
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for _, g in S.groupby("md5"):
        ls = [(t + "|" + str(v)) for t, v in zip(g["T"], g[c])]
        for l in ls[1:]: par[find(l)] = find(ls[0])
    out[c] = [find(l) for l in lab]
    summ[c] = {t: int(out[out["T"] == t][c].nunique()) for t in sorted(out["T"].unique())}
    summ[c]["shared481"] = int(out[out["T"].isin(["ClinicDB", "CVC300", "ColonDB"])][c].nunique())
out.to_parquet(I / "seq_clusters_v2.parquet", index=False)
(I / "seq_clusters_v2_summary.json").write_text(json.dumps({"rule": __doc__, "counts": summ,
    "n_md5_groups_with_copies": int((S["md5"].value_counts() > 1).sum())}, indent=1))
print(json.dumps(summ, indent=1))
