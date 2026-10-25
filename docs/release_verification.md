# Submission synchronization check

Verified 25 October 2026 against the current Medical Image Analysis submission.

The repository's numerical source, figure generators, cached example maps and
displayed images match that manuscript. All ten figures and the graphical abstract
were rebuilt with the repository code. Each resulting PDF renders pixel-identically
to its corresponding submission figure at 220 dpi. The README/gallery PNGs were
then rendered from those rebuilt PDFs; their source and image hashes are recorded
in [assets/manifest.json](assets/manifest.json).

## Reproduction checks

- All 281 shipped per-image score tables were compared with the study's source
  tables after joining by image and caption condition. Dice, surface Dice, mask
  counts and the available boundary metrics agree exactly. Source tables can also
  contain exploratory conditions outside the released paper; those are not required
  to reproduce the manuscript.
- `paper/numbers.tex` matches the submission byte for byte: 686 main-result macros
  and 2161 sensitivity macros, with 350 asserted reference values.
- `make reproduce` succeeded in an isolated copy. Recomputed audits, sensitivity
  analyses and numbers regenerate exactly the same `paper/numbers.tex`.
- The identity, SHA-256 digest and byte size of all 55 recorded checkpoints agree
  with the manuscript's records. The multi-gigabyte weight files were not rehashed
  or re-downloaded in this synchronization pass.
- `make figures` now builds all ten manuscript figures, including the standalone
  architecture diagram, and the graphical abstract. It uses cached probability
  maps and original dataset files; it does not retrain models.
- A built wheel includes `extentprobe.common`, which the inference modules import.

## Changes in this update

The example frames and captions follow the revised paper: the caption-edit example
uses CVC-ClinicDB, and the colonoscopy examples use frames without burned-in scanner
text. Displayed Dice scores use the native-resolution per-image score tables.
The architecture diagram and caption-generation figure follow the current layout.
The cached maps needed for the new examples are included.

All ten figures and the graphical abstract are available in the gallery. Existing
README image URLs are preserved. The README's example description, registration
timing explanation and manuscript status are corrected. `make docs-assets` refreshes
the gallery after a figure rebuild; the Tectonic executable is configurable.

This check covers the paper-related release files. It does not constitute a new
training run, a fresh external bibliography audit or confirmation that the paper
has been submitted. No dataset images, model checkpoints, internal correspondence
or journal submission forms are added to the code repository.
