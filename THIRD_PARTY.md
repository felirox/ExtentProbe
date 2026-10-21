# Third-party software and data

ExtentProbe calls two research codebases and uses captions and datasets released by others. Their code and data are not copied into `extentprobe/`, and the root license does not replace their terms.

| Project | Use in ExtentProbe | Integration | Terms |
| --- | --- | --- | --- |
| [MedCLIPSeg](https://github.com/HealthX-Lab/MedCLIPSeg) | The audited model; base of ExtentSeg | Pinned checkout (commit `31d2220`) plus `medclipseg/extentseg.patch` | [Apache License 2.0](https://github.com/HealthX-Lab/MedCLIPSeg/blob/main/LICENSE); the patch keeps these terms |
| [RecLMIS](https://github.com/ShawnHuang497/RecLMIS) | Second audited model (QaTa-COV19) | Pinned checkout (commit `d3265c8`) plus `reclmis/reclmis.patch` | [MIT License](https://github.com/ShawnHuang497/RecLMIS/blob/main/LICENSE); the patch keeps these terms |
| [MedVLSM](https://github.com/naamiinepal/medvlsm) | Source of the colonoscopy and BUSI captions released with MedCLIPSeg | Captions edited by the caption interventions | MIT License |
| [LViT](https://github.com/HUANGLIZI/LViT) | Source of the QaTa-COV19 captions | Captions edited by the caption interventions | MIT License |
| UniMedCLIP, OpenAI CLIP | Backbones loaded by MedCLIPSeg and RecLMIS | Downloaded by those projects | Upstream terms |

`scripts/setup_medclipseg.sh` and `scripts/setup_reclmis.sh` create the checkouts and apply the patches. The released checkpoints are downloaded by `scripts/get_checkpoints.sh` and remain under their authors' terms.

## Datasets

The images and masks of Kvasir-SEG, CVC-ClinicDB, CVC-300, CVC-ColonDB, BKAI-IGH, BUSI and QaTa-COV19 are not redistributed. `scripts/get_data.sh` downloads the copies distributed with MedCLIPSeg. Each dataset has its own licence and terms of use, which users must read and follow. The score tables in `data/scores/` refer to images by file name only. The probability maps in `data/maps/`, used for the figures, include 224-pixel copies of the reference masks of the images shown in the paper.

## Paper figures

The figures in `docs/assets/` are reproduced from the manuscript. They are not covered by the software license.

## License boundary

The root `LICENSE` covers original ExtentProbe software and documentation unless a file or directory says otherwise. It does not relicense external software, datasets, captions, pretrained weights, the paper or its figures.
