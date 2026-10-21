# Extent input of ExtentSeg: against its extent-free control

Paper: Table B.1 row "Extent input of ExtentSeg" (K-XF1 in the record: ExtentSeg's `xs2_pred`
minus the control `xs0f`, at least +0.5 with an interval excluding zero). The control
(`configs/Kvasir_ExtentSeg_noextent.yaml` here) has the extent input removed and keeps the
area loss.

- Written: research plan of 23 Sep 2026, before any output of the control.
- First commit containing the bar: `d7160da`, 2026-09-23 21:13 (UTC+05:30), in the reader
  `geo/honestseg/xs2_audit.py` (`extentseg_audit.py --control` here).

Quoted verbatim from the dated research record. `[…]` marks a passage left out because it is not part of the criterion (scheduling notes, cross-references to other pages of the record). File paths refer to the research repository, not to this one.

## Reader at `d7160da`: the bars of the module and of the control read

```python
  15  Bars, all fixed before any Stage 2 output (Stage 2 Spec §4; plan §4.2–§4.3), pooled over
  16  the four DG targets (ClinicDB, CVC300, BKAI, ColonDB; n=581), paired bootstrap 10 000,
  17  seed 0:
  18  
  19      K-XS2a  xs2_pred − best Stage 1 honest arm (fine3/fine20 pred, higher DG mean):
  20              PASS iff point ≥ 0 and CI lower ≥ −0.5
  21      K-XS2b  xs2_pred − xs2_offset: PASS iff point ≥ 2.0 and CI excludes 2.0
  22      K-XS2L  xs2_pred − RELEASED leaked `oracle`: PASS iff CI excludes 0 (above)
  23      K-XS3   xs2_fixed − xs2_pred: PASS iff point ≥ +1.0 and CI excludes 0;
  24              images whose bin moves (start ≠ final) reported per target
  25      K-XF    xs2f_pred − xs2_pred: PASS iff point ≥ +0.5 and CI excludes 0
  26  Descriptive: xs2_true − xs2_pred (estimator gap), extent-head exact / ±1-bin accuracy and
  27  MAE in bins per target, xs2_uniform against T-null (crutch readout).
  28  
   ...
 290  def control(args):
 291      """K-XF0: xs0f − xs0 ≥ +0.5 pooled DG (n=581), CI excluding 0 (area loss helps with no extent input).
 292      K-XF1: xs2f_pred − xs0f ≥ +0.5, CI excluding 0 (extent input adds on top of the loss).
 293      xs0/xs0f are scored on `xs2_uniform` (their training never saw anything else); `xs2_pred` is
 294      printed as a descriptive check only. Descriptive: xs0 − T-null (null caption), paired."""
   ...
 307      if c0 is not None and c0f is not None:
 308          a, b = dg_only(wide(c0f))["xs2_uniform"], dg_only(wide(c0))["xs2_uniform"]
 309          r = paired(a, b, rng)
 310          v = None if r is None else ("PASS" if r[0] >= 0.5 and r[1] > 0 else "MISS")
 311          out["K-XF0"] = show("K-XF0", r, f"{v} {args.c0f_tag} − {args.c0_tag} (bar: point ≥ +0.5, CI excludes 0)")
 312      else:
 313          print("K-XF0   not readable yet")
 314      if xf is not None and c0f is not None:
 315          r = paired(dg_only(wide(xf))["xs2_pred"], dg_only(wide(c0f))["xs2_uniform"], rng)
 316          v = None if r is None else ("PASS" if r[0] >= 0.5 and r[1] > 0 else "MISS")
 317          out["K-XF1"] = show("K-XF1", r, f"{v} {args.f_tag} pred − {args.c0f_tag} (bar: point ≥ +0.5, CI excludes 0)")
```
