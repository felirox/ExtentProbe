# Registered criteria

Appendix A of the paper lists, for each family of registered criteria, where the criteria
were written, the first commit that contains them and the runs and reads they govern. This
folder holds the text of those criteria, quoted from the dated research record, with the
commit and its time. Commit times are in India Standard Time (UTC+5:30) for September 2026
and Japan Standard Time (UTC+9) for October 2026.

| File | Criteria in the paper (Table B.1) | IDs in the record | First commit |
| --- | --- | --- | --- |
| [01_retraining_kvasir.md](01_retraining_kvasir.md) | R0–R4, Kvasir-SEG | K-RT0 … K-RT4 | `e19ee2a` |
| [02_retraining_busi_qata.md](02_retraining_busi_qata.md) | R0–R4 and ρ, BUSI and QaTa-COV19, with Amendment 1 | B-R0 … B-ρ, Q-R0 … Q-ρ | `9f31c22`, `0e94675` |
| [03_extentseg_vs_published.md](03_extentseg_vs_published.md) | ExtentSeg against the published model; area loss | K-XS2L, K-XF | `e484275` |
| [04_extentseg_control.md](04_extentseg_control.md) | Extent input of ExtentSeg | K-XF1 | `d7160da` |
| [05_reclmis.md](05_reclmis.md) | RecLMIS reproduction and extent necessity | K-REC0, K-REC3 | `e19ee2a` |
| [06_caption_style.md](06_caption_style.md) | Caption style | K-PARA1 | `e19ee2a` |

The quotations are verbatim. Passages that are not part of a criterion, such as scheduling
notes and links to other pages of the record, are replaced by `[…]`. Run tags in the text
map to the configurations of this repository as follows: `rt_`, `brt_` and `qrt_` are the
Kvasir-SEG, BUSI and QaTa-COV19 retraining runs; `xs2` is ExtentSeg without the area loss,
`xs2f` ExtentSeg, and `xs0f` its extent-free control.
