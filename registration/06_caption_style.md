# Caption style

Paper: Table B.1 row "Caption style" (K-PARA1 in the record: all four content-preserving
restyles within 1.0 point of the terse rewrite, each paired interval within ±1.5).

- Written: research plan, section 7, 22 Sep 2026, before any rewritten caption was generated.
- First commit containing the bars: `e19ee2a`, 2026-09-22 23:06 (UTC+05:30)
  (`geo/honestseg/paraphrase_audit.py`, `caption_style_audit.py` here); the plan page was
  first committed in `e484275`, 2026-09-23 15:27 (UTC+05:30).

Quoted verbatim from the dated research record. `[…]` marks a passage left out because it is not part of the criterion (scheduling notes, cross-references to other pages of the record). File paths refer to the research repository, not to this one.

## Research plan, section 7 (as first committed, `e484275`)

> ## 7. K-PARA — meaning or template? (preregistered 2026-09-22, before any run)
>
> Registered after the K-EXT verdict and before a single paraphrase condition was
> generated or scored. Thresholds below are not edited after the data lands.
>
> **The empty cell.** Every probe so far varies the *word* inside a fixed frame
> (`x_sizeonly_*`, `x_lobe_*`, `x_word_tiny`, `x_gib_1`). None varies the *frame*
> while holding the word. Two readings of the whole audit survive that gap:
>
> - **(A) semantic extent** — the model reads how much lesion the sentence claims,
>   so any sentence naming the same extent scores the same.
> - **(B) template matching** — the model matches the training template, whose one
>   varying slot happens to quantise mask area. Restating the same extent in an
>   unseen frame would then lose most of the benefit. That is a second and
>   shallower leak, and it would change the paper's claim.
>
> **Why QaTa can decide it.** The released QaTa text is already a mixture of two
> registers carrying identical content: LViT's terse original (366/2113 test,
> 1197/5716 train) and a paraphrase into `involving N regions with involvement of`
> (1670/2113 test, 4486/5716 train). Both are in-distribution. A third and fourth
> register are rendered from the same parsed content and have never been seen.
>
> **Construction.** `geo/honestseg/conditions_paraphrase.py`. Each caption is parsed
> to a canonical content tuple — QaTa `(laterality, count, {lung: set of thirds})`,
> which *is* the extent quantiser; polyp/BUSI the `captions.py` slot set — and
> re-rendered. Nothing is added. Parse coverage is 2113/2113 on QaTa after
> normalising six typos present in the released annotations (`lower rught lung`,
> `upper midlle left lung`, `oneinfected areas`, ...). Any attribute outside the
> slot set (BUSI's `irregular`) is dropped in **every** style equally, so
> `x_para_terse` is a *reconstruction floor*, not the original: `oracle` −
> `x_para_terse` measures what the parser loses, and the style contrasts are read
> against `x_para_terse`, not against `oracle`.
>
> | condition | register | seen in training? |
> |---|---|---|
> | `x_para_terse` | LViT's terse original | yes (21 %) |
> | `x_para_verbose` | MedCLIPSeg's paraphrase | yes (79 %) |
> | `x_para_clinical` | `Findings: infection of X. Bilateral, two foci.` | **no** |
> | `x_para_list` | `all left lung; all right lung` — no sentence | **no** |
> | `x_para_clinical_frame` | unseen frame, content slots emptied | **no** |
> | `x_para_list_frame` | unseen degenerate frame, emptied | **no** |
>
> | id | claim | pass | kill |
> |---|---|---|---|
> | K-PARA1 | the channel is semantic, not a template | all four content-preserving restyles within **1.0 DSC** of `x_para_terse` pooled, each paired CI inside ±1.5 | any unseen register loses > 1.0 DSC with CI excluding 0 → reading (B): report template matching as a second leak and re-partition the 12.74 DSC of per-image benefit into template vs content |
> | K-PARA2 | the frame alone is worth nothing | both `_frame` controls land within 1.0 DSC of the matching ablation (`x_abllobe` 72.84 on QaTa) | a `_frame` control scoring above its ablation means the unseen frame itself carries extent, which must be explained before any restyle result is read |
> | K-PARA3 | the two *seen* registers are interchangeable | `x_para_terse` vs `x_para_verbose` within 1.0 DSC | a gap between two in-distribution registers carrying identical content is itself reading (B), on the easiest possible case |
>
> **Either outcome is reportable.** (A) strengthens the paper: the leak is semantic
> extent, and the honest substitutes replace it because they supply the same
> quantity. (B) weakens the *model* further, not the audit: it would mean the
> published text gain is not even extent comprehension but frame recognition, and
> the honest describer works because it emits the training template.
>
> Run on Covid19 (2113) and the six polyp/US targets (759).

## Audit script at `e19ee2a`: the lines that apply the bars

```python
 119              print(f"  {'('+c+')':24s} {np.concatenate(v).mean()*100:6.2f}")
 120  
 121      print("\n--- preregistered verdicts (thresholds fixed before any run) ---")
 122      k1 = [c for c in SEEN + UNSEEN
 123            if abs(verdict[c]["delta_vs_terse"]) > 1.0
 124            and not (verdict[c]["ci"][0] < 0 < verdict[c]["ci"][1])]
 125      print(f"K-PARA1  content-preserving restyles within 1.0 DSC of {REF}: "
 126            f"{'PASS -> the channel is semantic extent' if not k1 else 'KILL -> template matching: ' + ', '.join(k1)}")
 127      k3 = abs(verdict['x_para_verbose']['delta_vs_terse'])
 128      print(f"K-PARA3  two SEEN registers interchangeable: "
 129            f"{'PASS' if k3 <= 1.0 else 'KILL'} (|delta| = {k3:.2f})")
 130      print("K-PARA2  _frame controls vs their ablation: see the per-pair table above")
```
