# RecLMIS: reproduction and extent necessity

Paper: Table B.1 rows "RecLMIS reproduction" (K-REC0) and "RecLMIS extent necessity" (K-REC3).
The record also states, before either was run, that the matched caption in MedCLIPSeg's
wording had been partly run by mistake; the paper reports that condition as an observation.

- Written: research plan, section 8, 22 Sep 2026, before either was run.
- First commit containing the bars: `e19ee2a`, 2026-09-22 23:06 (UTC+05:30)
  (`geo/honestseg/reclmis_audit.py`); the plan page was first committed in `e484275`,
  2026-09-23 15:27 (UTC+05:30).

Quoted verbatim from the dated research record. `[…]` marks a passage left out because it is not part of the criterion (scheduling notes, cross-references to other pages of the record). File paths refer to the research repository, not to this one.

## Research plan, section 8 (as first committed, `e484275`)

> ## 8. K-REC — the second architecture (preregistered 2026-09-22, with one honest exception)
>
> RecLMIS (TMI 2024, MIT, weights released) is the second architecture […]. It matters more than "another model"
> because of a provenance fact established the same day: **MedCLIPSeg's QaTa
> captions are a pure surface rewrite of LViT's released annotations** — 2113/2113
> images matched, 0/2113 identical strings, 2113/2113 identical content signatures.
> RecLMIS trains on LViT's register; MedCLIPSeg trains on the rewrite. Two published
> models, same content, two registers:
>
> | | tested on LViT original | tested on MedCLIPSeg rewrite |
> |---|---|---|
> | **RecLMIS** (trained on LViT) | its own arm — Gate 0 | cross-register |
> | **MedCLIPSeg** (trained on rewrite) | cross-register (`x_lvit_original`) | its own arm — `oracle` |
>
> | id | claim | pass | kill |
> |---|---|---|---|
> | K-REC0 | the released RecLMIS checkpoint reproduces its published QaTa number on the register it was trained on | Dice within **1.0** of the published **85.22** (mIoU 77.00) | reproduction failed — **no RecLMIS probe result is reported at all**, and the second architecture is sought elsewhere (MedCLIP-SAMv2) |
> | K-REC2 | MedCLIPSeg is register-invariant: same content, LViT's wording | `x_lvit_original` within **1.0 DSC** of `oracle` (83.41) | a pure rewrite of someone else's annotation moves the published number → the QaTa result is partly a property of MedCLIPSeg's own rewording, which must then be reported as a limitation of that paper's number |
> | K-REC3 | if K-REC0 passes, the extent channel is architecture-general | on RecLMIS, `x_abllobe` costs ≥ 50 % of (own-register − `null`) | extent dominance is MedCLIPSeg-specific; W1 is reported single-architecture |
>
> **Honest exception, recorded before any of this is read.** The RecLMIS
> cross-register arm (RecLMIS on MedCLIPSeg's rewrite) was run *first*, by mistake —
> the working copy was populated with MedCLIPSeg's `Test_text_original.xlsx` before
> I had realised the two registers differ — and I watched its running mean reach
> ~0.838 before writing this section. **It is therefore an observation, not a test,
> and is reported as one.** K-REC0 and K-REC2 are genuinely unseen at the time of
> writing: neither has been run.
>
> Two patches to the released RecLMIS code, both recorded, neither touching the
> segmentation path: `nets/transformer/mutihead_attention.py` imported
> `fairseq.utils.softmax` (fairseq is absent from `requirements.txt` and does not
> build here, so the one call is inlined verbatim — `F.softmax(x, dim=-1,
> dtype=torch.float32)`); and the image filenames differ between the two
> distributions of the same dataset (MedCLIPSeg keeps a `mask_` prefix on images,
> RecLMIS strips it), handled with a symlink farm rather than modified source data.
> A third defect is noted for the write-up: a bare `except` in `RecLMIS.forward`
> swallows the fairseq `ImportError` and re-raises it as an `UnboundLocalError` on
> a variable the test path returns, so the released code fails confusingly rather
> than at the missing import.

## Audit script at `e19ee2a`: the lines that apply the bars

```python
  33  PUBLISHED_DICE = 85.22          # RecLMIS Table I, QaTa-COV19
   ...
 106  
 107      if "x_lvit_original" in w:
 108          g0 = w["x_lvit_original"].mean() * 100
 109          gap = g0 - PUBLISHED_DICE
 110          verdict = "PASS" if abs(gap) <= 1.0 else "KILL"
 111          print(f"\nK-REC0  Gate 0: RecLMIS on its own register = {g0:.2f} "
 112                f"vs published {PUBLISHED_DICE}  ->  {gap:+.2f}  **{verdict}**")
 113          out["K-REC0"] = {"dice": g0, "published": PUBLISHED_DICE,
 114                           "gap": gap, "verdict": verdict}
 115  
   ...
 172  
 173      # K-REC3 was preregistered on `x_abllobe`, which is written in MedCLIPSeg's
 174      # register while RecLMIS reads LViT's; the verdict recorded below stands as
 175      # written. These two are the register-matched versions of the same quantity,
 176      # reported alongside it, not in place of it.
 177      share("x_abllobe_lvit", "x_lvit_original", "null",
 178            "extent necessity (register-matched)", "necessity")
 179      share("x_lobeonly_lvit", "x_lvit_original", "null",
 180            "extent sufficiency (register-matched)", "sufficiency")
 181      share("x_abllobe", "x_lvit_original", "null",
 182            "extent necessity (K-REC3 as preregistered)", "necessity")
 183  
 184      if {"x_lvit_original", "x_abllobe", "null"} <= set(w.columns):
 185          own = w["x_lvit_original"].mean(); abl = w["x_abllobe"].mean(); nul = w["null"].mean()
 186          share = (own - abl) / (own - nul) * 100
 187          verdict = "PASS" if share >= 50 else "KILL"
 188          print(f"\nK-REC3  extent share of the text benefit on RecLMIS = {share:.1f} % "
 189                f"(bar 50 %)  **{verdict}**")
 190          out["K-REC3"] = {"share_pct": float(share), "verdict": verdict}
```
