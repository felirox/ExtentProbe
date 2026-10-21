# Retraining on BUSI and QaTa-COV19: R0–R4 and ρ, with Amendment 1

Paper: Table B.1 row "R0–R4 and ρ"; Table A.1 row "Retraining, BUSI and QaTa-COV19".
B- marks a BUSI criterion and Q- a QaTa-COV19 one.

- Written: declaration of 5 Oct 2026, before any BUSI or QaTa-COV19 model was trained.
- Committed: `9f31c22`, 2026-10-05 16:14 (UTC+09:00); a one-line hash correction in `e2c2051`,
  2026-10-05 16:15 (UTC+09:00).
- Amendment 1 (verdict population for BUSI, the R4 decision rule, the QaTa seeds, R²_cap of
  the training captions, the secondary BUSI population): written and committed in
  `0e94675`, 2026-10-05 16:40 (UTC+09:00), before the first BUSI training began.

Quoted verbatim from the dated research record. `[…]` marks a passage left out because it is not part of the criterion (scheduling notes, cross-references to other pages of the record). File paths refer to the research repository, not to this one.

## Declaration header (`9f31c22`)

> # HonestSeg Retraining Generalisation — Declaration (2026-10-05)
>
> **Declared before any BUSI or QaTa model is trained.** Nothing in this page has been
> measured on a retrained BUSI or QaTa model. The bars below are fixed now; a bar that fails
> is reported as failed, and no arm, seed, condition or criterion is dropped after the fact.
>
> Parent rules: [[HonestSeg Win Plan 2026-09-22]] §10 (K-RT0–K-RT4, Kvasir). […]

## Analysis (`9f31c22`)

> ## Analysis (fixed)
>
> - Unit: per-image DSC (points). Primary population: **all test images** — BUSI n=78
>   (includes the 13 normals, as the paper's existing BUSI numbers do), QaTa n=2113.
>   Pre-specified BUSI sensitivity population: the 65 lesion images (reported next to every
>   BUSI verdict; the verdict itself rests on n=78).
> - Per arm, each image's DSC under each condition is **averaged over that arm's seeds**
>   first; dataset-level numbers are the mean over images of those seed means.
> - Text gain per image: g = `oracle` − `null`. Ratio of an arm to Original:
>   mean(g_arm) / mean(g_orig), CI by **paired bootstrap over images, 10 000 resamples,
>   `numpy.default_rng(0)`**, resampling the same image indices for numerator and
>   denominator (as `krt_audit.boot_ratio`). Differences (ρ, R4) use the same paired
>   bootstrap of the per-image difference.
> - Steering span: per image, predicted-area fraction (`n_pred` / image pixels, at the 0.5
>   threshold, `index/image_dims.json`) under the large constant minus under the small
>   constant, averaged over images and seeds. BUSI: `x_size_large` − `x_size_small`;
>   QaTa: `x_lobe_6` ("all left lung and all right lung") − `x_lobe_1` ("the lower right
>   lung") in the fixed frame of `conditions_covid.py`. Released-checkpoint spans for
>   reference: BUSI +0.059, QaTa +0.077.
> - Verdict wording follows `krt_audit.py`: PASS (point and CI on the right side), PARTIAL
>   (point on the right side, CI spans the bar), FAIL (point on the wrong side).

## Criteria (`9f31c22`)

> ## Criteria
>
> Kvasir bars from [[HonestSeg Win Plan 2026-09-22]] §10 are carried over verbatim; the only
> changes are the dataset, the extent attribute (size word → lung-zone phrase on QaTa) and
> the reference checkpoint. Prefix B- = BUSI, Q- = QaTa.
>
> | id | claim | PASS | FAIL |
> |---|---|---|---|
> | B-R0 / Q-R0 | the released recipe reproduces the released model | Original's mean-over-seeds `oracle` DSC within **±1.5** of the released checkpoint (BUSI 85.73, n=78; QaTa 83.41, n=2113) | outside ±1.5 → every comparison below is **within-recipe** (arm vs Original) and no retrained number is attributed to the published model |
> | B-R1 / Q-R1 | the extent *axis* is taught by the extent attribute | blind arm's steering span **< 25 %** of Original's (point; CI reported) | ≥ 25 % → the axis survives without the attribute in training |
> | B-R2 / Q-R2 | the text *benefit* is mostly the extent attribute | blind arm keeps **≤ 50 %** of Original's text gain, bootstrap CI of the ratio excluding 0.5 | point > 50 % → the benefit is not mostly the extent attribute on this dataset (fungible or other slot) |
> | B-R3 / Q-R3 | the extent attribute alone suffices to train the channel | only-arm keeps **≥ 75 %** of Original's text gain (PASS needs CI lower bound > 0.75) | point < 75 % |
> | B-R4 | uncorrelated text is learned as nothing | Mismatched `oracle` − `null` within **±1.0** DSC **and** its `null` within **±1.0** of Text-free's `null` (seed means; CIs reported) | either outside ±1.0 → a model trained on mismatched text still responds to text |
> | B-ρ / Q-ρ | the leaky attribute is a crutch for the image branch | reliance gap ρ = blind arm's `null` DSC − Original's `null` DSC **> 0**, CI excluding 0 | ρ ≤ 0 |
>
> R1 is unreadable (reported as such, not as a pass) if Original's own span CI includes 0 —
> there is then no axis to remove. ρ was descriptive on Kvasir (+2.39 [+1.62, +3.16], 3 seeds);
> here it is declared. Text-free − Original under `null` (the "text crutch") is reported
> descriptively for both datasets.
>
> **Seeds and timing of reads.** BUSI verdicts are read once all 3 seeds of the arms they
> depend on are scored. QaTa: a seed-1 read is labelled *provisional*; the verdict is final
> at 3 seeds. If QaTa seeds 2–3 are not run, the paper reports the seed-1 numbers labelled
> "single seed" and does not call them verdicts.

## Written prediction (`9f31c22`)

> ## Written prediction (before any data)
>
> - **BUSI.** B-R0 PASS (Kvasir reproduced within 1.2). B-R1 PASS — Kvasir Size-blind kept
>   1.2 % of the span; the BUSI vocabulary has the same three size words. B-R2: **uncertain,
>   leaning PARTIAL/FAIL on n=78.** Inference-time necessity of the size word on the
>   released BUSI model is only 35.5 %, and the presence statement on the 13 normals is kept
>   by Size-blind, which adds a non-size share to its gain. Expected ratio 0.40–0.65 on n=78,
>   lower on the 65 lesion images. B-R3: point ≥ 75 % predicted (released `x_sizeonly`
>   sufficiency 81 %; Kvasir Size-only 89.7 %), PASS vs PARTIAL decided by n=78 width; the
>   normals' kept presence statement helps this arm too. B-R4: gain within ±1.0 predicted;
>   the null-vs-null part is a coin-flip at n=78. B-ρ: > 0 predicted, CI may include 0.
> - **QaTa.** Q-R0 PASS. Q-R1 PASS (the ladder varies only the zone phrase, which Zone-blind
>   never saw). Q-R2 **PASS predicted but not safe**: zone-blind keeps laterality and count,
>   which correlate with extent (bilateral ≈ larger), so a residual of 25–45 % is expected.
>   Q-R3 PASS (released `x_lobeonly` sufficiency ≈ 91 %). Q-ρ > 0.

## Amendment 1 (`0e94675`)

> ## Amendment 1 (2026-10-05, before any BUSI/QaTa training)
>
> Written 16:40 JST after a methodology review. **State at writing (VERIFIED):** no `brt_*` or
> `qrt_*` directory exists under `rout/geo/honestseg/retrain/`; the queue log shows only
> `rt_shuffled_s2` (Kvasir, work package A) training, at epoch ~25 of 100. No BUSI or QaTa
> epoch has run and no retrained BUSI/QaTa number exists. The text above is unchanged; where
> this section conflicts with it, this section governs.
>
> 1. **BUSI verdict population.** B-R1, B-R2, B-R3 and B-ρ are *read* on the **65 lesion
>    images** — the size word exists only on lesion captions, and on the released checkpoint
>    the 13 normals score 100 under every BUSI-frame caption (oracle, `x_size_*`,
>    `x_sizeonly`, `abl_size`) and 69.2 under `null`, so they carry **36.6 %** of the n=78 text
>    gain (5.13 of 14.00 DSC; VERIFIED from `scores_BUSI__BUSI.parquet`). B-R0 and B-R4 are read
>    on **n=78**. Every BUSI criterion is printed for **both** populations in the same table;
>    neither is dropped. (This replaces "the verdict itself rests on n=78" in *Analysis*.)
> 2. **B-R4 decision rule.** Both quantities — Mismatched (`oracle` − `null`) and Mismatched
>    `null` − Text-free `null` — are per-image seed means with paired bootstrap CIs (10 000,
>    seed 0). **PASS:** both points within ±1.0 **and** both 95 % CIs inside ±2.0.
>    **PARTIAL:** both points within ±1.0 but a CI crosses ±2.0. **FAIL:** a point outside
>    ±1.0. The 13 normals' contribution to each quantity is printed separately.
> 3. **QaTa seeds.** Seeds 2 and 3 are run for all four arms **regardless of the seed-1
>    result**. Seed-1 reads are provisional and **not quoted in the paper**. A technical
>    failure (crash, OOM, partial checkpoint) is re-queued: the queue now retries a failed
>    training up to 3 times and re-scores missing targets in a final pass. (Replaces "If QaTa
>    seeds 2–3 are not run …".)
> 4. **R²_cap of the Zone-blind captions (computed now, before any QaTa read).** Caption-only
>    5-fold bag-of-words ridge R² for log lesion area (`caption_leak_score.py` functions,
>    unchanged; script `scratchpad/p1fix/rtgen_leak_score.py`, output
>    `index/rtgen_caption_leak.json`), Train captions, lesion images, shuffled-caption null in
>    brackets:
>
>    | set | R²_cap | MI/H tercile |
>    |---|---|---|
>    | QaTa Original | 0.745 (−0.001) | 0.531 |
>    | **QaTa Zone-blind** | **0.473** (−0.001) | 0.189 |
>    | QaTa Zone-only | 0.709 (−0.001) | 0.476 |
>    | QaTa Text-free | 0 | 0 |
>    | BUSI Original | 0.720 (−0.008) | 0.709 |
>    | BUSI Size-blind | 0.292 (−0.011) | 0.414 |
>    | BUSI Size-only (strict) | 0.659 (−0.005) | 0.448 |
>    | BUSI Mismatched | −0.013 (−0.008) | 0.280 |
>
>    Laterality and count alone predict QaTa lesion area with R²_cap = 0.47 — Zone-blind is
>    *not* extent-free, so Q-R2 is a weaker test than Kvasir K-RT2. **If Q-R2 fails**, the
>    paper says: "on QaTa the zone phrase is not the sole extent carrier; laterality and count,
>    which alone predict area with R²_cap = 0.47, retain Y % of the benefit" — **not** the
>    Kvasir "fungible slot" sentence. If Q-R2 passes, the sentence adds that it passed despite
>    a residual caption leak of R²_cap = 0.47.
> 5. **PARTIAL outcomes** (point on the predicted side, CI spans the bar) are reported as
>    "consistent with the colonoscopy result but underpowered" and are **not counted** in any
>    "N of M criteria met" sentence. Calibration caveat (VERIFIED on the released checkpoint,
>    paired bootstrap 10 000, seed 0): BUSI ratio CI widths are 0.47 (n=78) to 0.73 (65
>    lesion) for necessity, (`oracle` − `abl_size`)/(`oracle` − `null`), and 0.28 (n=78) to
>    0.37 (65 lesion) for sufficiency, (`x_sizeonly` − `null`)/(`oracle` − `null`). A ratio
>    bar at 0.5 or 0.75 is therefore expected to be straddled on BUSI unless the point is far
>    from it.
> 6. **One strict size-only test condition.** `x_sizeonly_strict` is the single strict
>    size-only BUSI test condition for every paper number. `x_sizeword_only` […]is continuity only and enters no criterion.
> 7. **Secondary BUSI population: Test ∪ Val (n=156; 130 lesion, 26 normal).** BUSI Val (78
>    images, 65 lesion, 13 normal) is scored as target `BUSIVal` with the **released Val
>    captions as `oracle`** and the same nine conditions (built by the same functions:
>    `conditions.build`, `conditions_size.build`, `rtgen_captions.busi_sizeonly`; the BUSI
>    test files are re-derived and checked identical first). VERIFIED in `train.py`: Val is
>    never trained on; each epoch it is used only to log the val loss/Dice and to decide
>    whether to overwrite `_best_dice.pth`; `_latest.pth` (the scored checkpoint) is saved
>    unconditionally every epoch; `scheduler.step()` takes no metric. Note that during
>    training the Val pass uses the *arm's own* Val captions (e.g. Size-blind Val captions),
>    which affects only the logged numbers. Reported **beside** test-only; test-only stays
>    primary. Files: `scores_BUSI__BUSIVal__brt_<arm>_s<k>.parquet`. Data aliases:
>    `rwork/MedCLIPSeg/data/BUSIVal/Prompts_Folder/Test_text_original.xlsx` = BUSI
>    `Val_text.xlsx`; `{rwork/MedCLIPSeg/data, rdata_ext/medclipseg/extracted}/BUSIVal/Test_Folder`
>    → the BUSI `Val_Folder`; `captions.BUSI_DATASETS` now lists `BUSIVal`. Queue v2 scores
>    every BUSI arm on both targets.
> 8. **Two clarifications.** (a) Normals add zero span to B-R1: with an empty prediction under
>    both constants their area difference is 0, so at n=78 they only shrink the span of every
>    arm by the same factor 65/78, which cancels in the ratio — harmless to a bar under 1.
>    (b) A B-R0 FAIL does not change items 1–2: the populations and the B-R4 rule stay as
>    stated; B-R0 FAIL only makes the comparisons within-recipe.
>
> **Prediction restated for the new BUSI verdict population (before data).** On the 65
> lesion images the released checkpoint's inference-time sufficiency is 0.70 [0.49, 0.87] and
> its Size-blind-equivalent share (`abl_size` − `null`)/(`oracle` − `null`) is 0.44
> [−0.05, 0.69]. Predicted: B-R2 point ≤ 0.5 but CI spanning it → PARTIAL; B-R3 point near
> 0.75, PARTIAL or FAIL; B-R1 PASS; B-ρ point > 0, CI likely including 0. QaTa predictions:
> Q-R2 is now uncertain (R²_cap of Zone-blind 0.47); predicted residual 35–60 %, i.e. PARTIAL
> or FAIL; the others unchanged.
>
> […]
