# ExtentSeg against the published model, and its area loss

Paper: Table B.1 rows "ExtentSeg against the published model" (K-XS2L in the record; the
registered model is `xs2`, ExtentSeg without the area loss) and "Area loss of ExtentSeg"
(K-XF, `xs2f` minus `xs2`).

- Written: architecture plan, bars dated 23 Sep 2026 01:28 IST, before any output of the
  model existed.
- First commit containing them: `e484275`, 2026-09-23 15:27 (UTC+05:30).

Quoted verbatim from the dated research record. `[…]` marks a passage left out because it is not part of the criterion (scheduling notes, cross-references to other pages of the record). File paths refer to the research repository, not to this one.

## Architecture plan, section 4.2 (`e484275`)

> ### 4.2 Stage 2 — drop the text encoder (~1 day)
> Replace the text branch with the extent embedding at the same injection points.
> > **Bar (K-XS2).** ≥ Stage 1 pooled DG, and an ablation showing **feature-level
> > injection beats a global logit offset by ≥ 2.0 DSC** — the direct prediction of K-THR.
> > If the global offset matches feature injection, K-THR's reading was wrong and the
> > whole mechanistic story needs revisiting.
>
> […]
>
> > **Added bars — preregistered 2026-09-23 01:28, before any Stage 2 output exists.**
> > - **K-XS2L (the headline K-XS1 missed).** Honest Stage 2 beats the released
> >   checkpoint's *leaked* caption: `xs2_pred` − released `oracle`, pooled DG n=581,
> >   paired CI excluding 0. Released DG oracle = 75.00. A miss is reported as a miss;
> >   K-XS2a/b stand on their own.
> > - **K-XF (angle F, area-matching loss).** `xs2f_s1` = Stage 2 + a log-area penalty
> >   (weight 0.1) tying the soft predicted area to the conditioned bin's centre, on
> >   true-extent training samples only (`configs/Kvasir_xs2f.yaml`). Bar: `xs2f_pred −
> >   xs2_pred` ≥ +0.5 pooled DG, CI excluding 0. Descriptive: the steering slope of
> >   predicted area on the conditioned bin under `true`, both models.
> > - **Crutch readout (descriptive).** `xs2_uniform` against T-null (73.36 pooled): does
> >   training with its own estimate and 10 % extent dropout avoid the image-branch
> >   atrophy that the leaked caption causes (T-orig null 69.54)?
