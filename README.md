# Visual Navigation to a Target Object with Active Recognition Verification and Uncertainty Estimation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24656454.svg)](https://doi.org/10.5281/zenodo.24656454)

**Version 1.0.0 — research software and archived experimental results.** This package supports a master's thesis in Computer Science (F3), Kharkiv National University of Radio Electronics. It contains research notebooks and archived experiment outputs, not a deployed UAV controller. No physical flight, new independent camera views, or measured end-to-end acceleration were demonstrated.

## Method
YOLO11n (640 input) produces initial detections; a logistic calibrator estimates correctness. Intermediate candidates (0.15 ≤ calibrated score < 0.65) are checked using two fixed, dependent virtual crops (960 and 640 pixels) and logistic models M0–M2. AV stops after M1 when a threshold is reached; unavailable required views or intermediate final scores remain uncertain. Initial boxes are kept.

## Quick verification without GPU
```bash
python -m pip install -r requirements-audit.txt
python scripts/audit_e10.py
```
The audit recalculates logistic scores and AV decisions from archived features, verifies frozen input hashes, selected IDs and aggregated evaluation metrics from recorded matching outcomes. It does not repeat inference or independently rematch every prediction to original ground truth.

## Repository contents
- `notebooks/`: cleared and path-parameterized copies of the original E01–E10 Colab workflows and notebook 01 for dataset exploration and preparation.
- `configs/`: original immutable E09 frozen protocol.
- `data/`: original group/split manifests, four example images/labels.
- `results/`: preserved E05–E10 tables, including extracted E08–E10 results; E05 includes comparisons for E02–E04, not all E01–E04 training logs.
- `figures/`: archived plots and thesis example panels.
- `scripts/`: CPU audit and workspace preparation helpers.
- `docs/`: reproduction and release notes.

## Main archived outcomes
| Metric | E10 |
|---|---:|
| Images / GT boxes | 287 / 1331 |
| AV accepted | 399 |
| True positives / false positives / false negatives | 306 / 93 / 1025 |
| Precision / Recall / F1 | 0.76692 / 0.22990 / 0.35376 |
| Intermediate candidates | 1527 |
| Uncertain intermediate candidates | 1238 (81.07%) |
| AV planned views / M2 planned views | 2833 / 3054 |
| Calculated reduction in additional processing | 7.24% |

The gain over equal-acceptance B4 is three TP in E10, but AV has two fewer TP in E09. B1/B2 have higher F1 on E10. These results do not establish universal superiority. ECE falls from 0.005003 to 0.003456 on E10. Geometric centering is measured in the image plane.

## Related conference abstracts
- Bezsonnyi V. L., Shevchenko O. Yu. *Метод візуальної навігації БПЛА до місць несанкціонованого розміщення відходів з активною перевіркою розпізнавання та оцінюванням невизначеності*. Problems of Informatization, 19–20 November 2026, vol. 4, pp. 96–99.
- Bezsonnyi V. L., Tretiakov O. V., Doronin Ye. V. *Метод візуальної навігації БПЛА до цільових об’єктів у зоні надзвичайної ситуації з активною перевіркою розпізнавання та оцінюванням невизначеності*. Same volume, pp. 99–102.
Proceedings DOI (volume, not individual abstracts): https://doi.org/10.32620/PI.26.t4 . These abstracts present conceptual work before the final E01–E10 results.

## License and citation

Copyright (C) 2026 Vitalii Bezsonnyi.

The author's research software (notebooks and scripts) is licensed under the GNU Affero General Public License, version 3 only (`AGPL-3.0-only`); see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md). Third-party software, source data and derived materials retain their applicable terms; see [DATA_SOURCES.md](DATA_SOURCES.md). The software license does not relicense third-party data. No model weights or complete image dataset are distributed in this release.

Author: Vitalii Bezsonnyi ([ORCID 0000-0001-8089-7724](https://orcid.org/0000-0001-8089-7724)). Cite the versioned software using [CITATION.cff](CITATION.cff). Repository: https://github.com/bezsonny/visual-navigation-active-verification. Archived software (version 1.0.0): https://doi.org/10.5281/zenodo.24656454. Concept DOI (all versions): https://doi.org/10.5281/zenodo.24656453. The tag `v1.0.0` and the archived release remain unchanged; these links were added to the `main` branch after publication.

For limitations and exact reconstruction requirements, see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). For changes in this release, see [CHANGELOG.md](CHANGELOG.md).
