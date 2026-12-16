"""Render the current paper PDFs for the README and figure gallery.

Run after `make figures`. Requires Poppler's pdftoppm; does not copy dataset files.
The manifest ties each displayed image to its generated source PDF.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "paper/figs"
ASSETS = ROOT / "docs/assets"
# Keep existing README asset names (`captions_protocol`, `extentseg`) for stable links.
FIGURES = [
    (1, "teaser", "teaser", "Prompted target extent and predicted mask size"),
    (2, "generation", "caption_generation", "Mask-derived prompt construction"),
    (3, "protocol", "captions_protocol", "Counterfactual prompt interventions"),
    (4, "extentseg", "extentseg", "ExtentSeg numeric area probe"),
    (5, "leak", "caption_leakage", "Grouped extent predictability from text"),
    (6, "decomposition", "decomposition", "Prior and image-specific prompt gain"),
    (7, "attributes", "attributes", "Single-attribute isolation and deletion"),
    (8, "mechanism_doseresponse", "mechanism_doseresponse", "Spatial mechanism and extent-error dose response"),
    (9, "retraining", "retraining", "Counterfactual retraining across five arms"),
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    rows = [*FIGURES, (None, "graphical_abstract", "graphical_abstract", "Graphical abstract")]
    manifest = {"description": "Rendered from the current generated paper PDFs", "figures": []}
    gallery = [
        "# Manuscript figures",
        "",
        "PNG previews rendered at 220 dpi from the nine manuscript PDFs in `paper/figs/` and the graphical abstract.",
        "Run `make docs-assets` after `make figures` to rebuild the PDFs and refresh this gallery.",
        "The figures are excluded from the software license; see `README.md`.",
        "",
    ]
    for number, stem, asset, title in rows:
        pdf = FIGS / (f"fig_{stem}.pdf" if number else "graphical_abstract.pdf")
        if not pdf.is_file():
            raise FileNotFoundError(f"{pdf.name}: run make figures first")
        png = ASSETS / f"{asset}.png"
        subprocess.run(
            ["pdftoppm", "-r", "220", "-singlefile", "-png", str(pdf), str(png.with_suffix(""))],
            check=True,
            capture_output=True,
        )
        with Image.open(png) as image:
            width, height = image.size
        manifest["figures"].append(
            {
                "number": number,
                "title": title,
                "source": str(pdf.relative_to(ROOT)),
                "image": str(png.relative_to(ROOT)),
                "pdf_sha256": digest(pdf),
                "png_sha256": digest(png),
                "width": width,
                "height": height,
            }
        )
        heading = f"Figure {number}: {title}" if number else title
        gallery.extend([f"## {heading}", "", f"![{heading}](assets/{asset}.png)", ""])
    (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (ROOT / "docs/figures.md").write_text("\n".join(gallery))
    print(f"Refreshed {len(rows)} images, docs/figures.md and docs/assets/manifest.json")


if __name__ == "__main__":
    main()
