# Retraining on Kvasir-SEG: R0–R4

Paper: Section 4 (retraining arms), Table B.1 rows "R0–R4 and ρ". In the record these
criteria are K-RT0 to K-RT4; the paper calls them R0 to R4.

- Written: research plan, section 10, dated 22 Sep 2026 about 16:30 IST, while the first
  Original run was training.
- First commit containing the bars: `e19ee2a`, 2026-09-22 23:06 (UTC+05:30), in the audit script
  that reads them (`geo/honestseg/krt_audit.py`). The plan page itself was first committed
  in `e484275`, 2026-09-23 15:27 (UTC+05:30).

Quoted verbatim from the dated research record. `[…]` marks a passage left out because it is not part of the criterion (scheduling notes, cross-references to other pages of the record). File paths refer to the research repository, not to this one.

## Research plan, section 10 (as first committed, `e484275`)

> ## 10. K-RT — counterfactual retraining: do the captions *manufacture* the extent channel? (preregistered 2026-09-22 ~16:30, nothing trained yet except a 1-epoch smoke test)
>
> Every result in §§1–9 is inference-time on released weights. The causal claim
> the paper wants — *the annotation protocol (size word = quantised mask area)
> manufactures the text benefit* — needs an intervention on the **training**
> captions. MedCLIPSeg's training reads `Train_text.xlsx`/`Val_text.xlsx` from
> `DATASET.TEXT_PROMPT_PATH`, which is a command-line override, so no released
> code changes. `geo/honestseg/counterfactual_train_captions.py` writes five
> sibling prompt folders for Kvasir (800 train / 100 val) using the *same*
> `ablate`/`only` functions as the inference arms, so train- and test-time
> interventions are string-identical:
>
> | arm | training caption | what it tests |
> |---|---|---|
> | T-orig | released captions, unchanged | reproduction; 3 seeds (1,2,3) |
> | T-nosize | size word blanked | is the channel *taught*? 3 seeds |
> | T-sizeonly | every slot blanked except size | is size alone enough to train it? 1 seed, extend if decisive |
> | T-shuffled | derangement of captions across images (seed 0) | text carries only the dataset prior |
> | T-null | constant `a medical image` | text-free reference for the image branch |
>
> Recipe otherwise as released: `configs/Kvasir.yaml`, 100 epochs, batch 24,
> lr 3e-4, `_latest.pth` scored (the released checkpoint is the `latest`, not the
> `best_dice`). Every retrained model is scored with the existing `infer.py`
> (`--ckpt/--tag`) under `null / shuffled / oracle / x_sizeonly / abl_size /
> constant small|medium|large` on the five polyp targets (n=681 pooled); paired
> bootstrap, 10 000 resamples, seed 0, exactly as before.
>
> | id | claim | pass | kill |
> |---|---|---|---|
> | K-RT0 | the released recipe reproduces the released model | mean-over-3-seeds `oracle` DSC pooled over the 5 polyp targets within **±1.5** of the released seed666 checkpoint's 78.2-ish pooled oracle | not reproducible → every K-RT comparison is **within-recipe** (T-x vs T-orig) and no sentence may attribute the retrained numbers to the published model |
> | K-RT1 | the extent *axis* is taught by the size word | in T-nosize, the constant-word steering span (`large` − `small` predicted-area fraction, same captions) is **< 25 %** of T-orig's span | the axis survives without ever seeing a size word in training → the text encoder carries it natively; this must then agree with K-ZS1 and the story becomes "generic scale axis + leaky captions that exploit it" |
> | K-RT2 | the text *benefit* is mostly the size word | T-nosize's pooled (`oracle` − `null`) ≤ **50 %** of T-orig's, bootstrap CI of the ratio excluding 0.5 | text benefit persists without size → the leak is **fungible**: some other slot took over. Diagnostic (not a kill of the paper): run `abl_*` on T-nosize to name the slot. |
> | K-RT3 | size alone suffices to train the channel | T-sizeonly retains ≥ **75 %** of T-orig's pooled (`oracle` − `null`) | size in isolation is not enough → the frame or the other slots matter in training even if not at test |
> | K-RT4 | uncorrelated text is learned as nothing | T-shuffled: (`oracle` − `null`) within **±1.0** and `null` within ±1.0 of T-null's `null` | a model trained on mismatched text still responds to text → memorised caption statistics, report as such |
>
> Not preregistered, reported descriptively: T-null vs T-orig-under-`null` (does
> caption training *hurt* the image branch — a text crutch?), and the domain-
> generalisation numbers per target (the dataset-prior share may move).
>
> Order: smoke test (1 epoch) → T-orig s1 → T-nosize s1 → T-null → T-sizeonly →
> T-shuffled → T-orig s2,s3 → T-nosize s2,s3. Each verdict is read only after all
> seeds it depends on are in. A second architecture (RecLMIS on QaTa, lobe phrase
> stripped; 5 716 train images, early-stopping) follows only if K-RT2 passes on
> MedCLIPSeg, because its training is roughly an order of magnitude costlier.

## Audit script at `e19ee2a`: the lines that apply the bars

```python
 197      print("\n" + "=" * 78)
 198      orig = arm_seeds("orig")
 199      if orig and released is not None:
 200          vals = [float(pooled(t)["oracle"].mean()) * 100 for t in orig]
 201          rel = float(wide(released)["oracle"].mean()) * 100
 202          gap = float(np.mean(vals)) - rel
 203          verdict = "PASS" if abs(gap) <= 1.5 else "KILL"
 204          print(f"K-RT0  T-orig oracle (mean of {len(vals)} seed(s): "
 205                f"{', '.join(f'{v:.2f}' for v in vals)}) = {np.mean(vals):.2f} "
 206                f"vs released {rel:.2f}  ->  {gap:+.2f}  (bar ±1.5)  **{verdict}**")
 207          if verdict == "KILL":
 208              print("       => every K-RT comparison below is WITHIN-RECIPE (T-x vs T-orig);\n"
 209                    "          no retrained number may be attributed to the published model.")
 210          out["K-RT0"] = {"seeds": vals, "mean": float(np.mean(vals)), "released": rel,
 211                          "gap": gap, "bar": 1.5, "verdict": verdict,
 212                          "n_seeds": len(vals), "complete": len(vals) == 3}
 213          if len(vals) < 3:
 214              print(f"       (preregistered as the mean over 3 seeds; {len(vals)} in hand — "
 215                    f"provisional)")
 216      else:
 217          print("K-RT0  not readable yet (needs T-orig and the released scores).")
 218  
 219      # ---- the rules that compare an arm against T-orig
 220      def against_orig(arm: str, rule: str, bar: float, mode: str):
 221          """mode 'le': pass if ratio <= bar.  mode 'ge': pass if ratio >= bar."""
 222          tags, otags = arm_seeds(arm), arm_seeds("orig")
 223          if not tags or not otags:
 224              print(f"{rule:7s} not readable yet (needs T-{arm} and T-orig).")
 225              return
 226          a = pd.concat([pooled(t)["oracle"] - pooled(t)["null"] for t in tags], axis=1).mean(1)
 227          o = pd.concat([pooled(t)["oracle"] - pooled(t)["null"] for t in otags], axis=1).mean(1)
 228          keys = a.index.intersection(o.index)
 229          num, den = a.loc[keys].to_numpy() * 100, o.loc[keys].to_numpy() * 100
 230          r, lo, hi = boot_ratio(num, den, rng)
 231          ok = (r <= bar and hi < bar) if mode == "le" else (r >= bar and lo > bar)
 232          verdict = "PASS" if ok else ("KILL" if (r > bar if mode == "le" else r < bar)
 233                                       else "PARTIAL (point over the bar, CI spans it)")
 234          print(f"{rule:7s} T-{arm} keeps {r*100:.1f} % of T-orig's text benefit "
 235                f"({num.mean():+.2f} vs {den.mean():+.2f} DSC, n={len(keys)}), "
 236                f"CI [{lo*100:.1f}, {hi*100:.1f}] %  (bar {mode} {bar*100:.0f} %)  **{verdict}**")
 237          out[rule] = {"arm": arm, "ratio": r, "ci": [lo, hi], "bar": bar, "mode": mode,
 238                       "benefit_arm": float(num.mean()), "benefit_orig": float(den.mean()),
 239                       "n": int(len(keys)), "seeds_arm": tags, "seeds_orig": otags,
 240                       "verdict": verdict}
 241          if rule == "K-RT2" and verdict.startswith("KILL"):
 242              print("       => the leak is FUNGIBLE: some other slot took over. Run the abl_*\n"
 243                    "          arms on T-nosize to name it (diagnostic, not a kill of the paper).")
 244  
 245      print()
 246      # K-RT1 — is the extent AXIS taught?
 247      otags = arm_seeds("orig")
 248      ntags = arm_seeds("nosize")
 249      if otags and ntags:
 250          so = float(np.mean([out["models"][t]["steering_span"] for t in otags]))
 251          sn = float(np.mean([out["models"][t]["steering_span"] for t in ntags]))
 252          ratio = sn / so if so else float("nan")
 253          verdict = "PASS" if ratio < 0.25 else "KILL"
 254          print(f"K-RT1  steering span (area frac, large−small): T-orig {so:+.4f}, "
 255                f"T-nosize {sn:+.4f}  ->  {ratio*100:.1f} % (bar < 25 %)  **{verdict}**")
 256          if verdict == "KILL":
 257              print("       => the axis survives without a size word in training: the text encoder\n"
 258                    "          carries it natively. Must agree with K-ZS1.")
 259          out["K-RT1"] = {"span_orig": so, "span_nosize": sn, "ratio": ratio,
 260                          "bar": 0.25, "verdict": verdict}
 261      else:
 262          print("K-RT1  not readable yet (needs T-orig and T-nosize).")
 263  
 264      against_orig("nosize", "K-RT2", 0.50, "le")      # is the BENEFIT mostly the size word?
 265      against_orig("sizeonly", "K-RT3", 0.75, "ge")    # does size alone suffice to train it?
 266  
 267      # K-RT4 — is uncorrelated text learned as nothing?
 268      stags, ntags2 = arm_seeds("shuffled"), arm_seeds("null")
 269      if stags and ntags2:
 270          sw = pooled(stags[0])
 271          nw = pooled(ntags2[0])
 272          gain = float((sw["oracle"] - sw["null"]).mean()) * 100
 273          nn, nn2 = float(sw["null"].mean()) * 100, float(nw["null"].mean()) * 100
 274          ok = abs(gain) <= 1.0 and abs(nn - nn2) <= 1.0
 275          print(f"K-RT4  T-shuffled (oracle−null) = {gain:+.2f} (bar ±1.0); its null "
 276                f"{nn:.2f} vs T-null's null {nn2:.2f} ({nn-nn2:+.2f}, bar ±1.0)  "
 277                f"**{'PASS' if ok else 'KILL'}**")
 278          if not ok:
 279              print("       => a model trained on mismatched text still responds to text:\n"
 280                    "          memorised caption statistics. Report as such.")
 281          out["K-RT4"] = {"gain": gain, "null_shuffled": nn, "null_null": nn2,
 282                          "verdict": "PASS" if ok else "KILL"}
 283      else:
```
