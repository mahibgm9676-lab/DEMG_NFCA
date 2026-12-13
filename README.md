# DEMG-NFCA: concept drift index for neutrosophic formal concept analysis

Code, figures, and example for the manuscript "A Concept Drift Index for Neutrosophic Formal Concept Analysis with Data-Driven Scaling and Two-Score Attribute Screening" by Uma Maherswari Thathappagaari and Kaspar S, Vellore Institute of Technology, Vellore, India.

## Contents

| Path | What it holds | Where it is used in the paper |
|---|---|---|
| `src/demg_nfca_v2.py` | The method on the small example: attribute scores, reduction, data-driven thresholds over all attributes (set `SCOPE = 'reduced'` for the M′-scope variant), binary contexts, concepts, CDI. Needs numpy only. | Sections 3 and 4 (CDI = 0.1042 for the example) |
| `src/verify_example.py` | Independent recomputation of every number in the example. | Section 4, Tables 4 to 8 |
| `src/drift_lib.py` | Real-data study on the electricity data (D3): triples from raw records, rescaling and shift tests, missing readings, binarisation rules, screening, sensitivity, case study. | Sections 5 and 6 |
| `comparison/comp.py`, `comparison/comp2.py` | Simulation of the fixed-threshold rules against the data-driven rule. `comp2.py` writes `comparison_results.json`. | Section 4.7, Table 9 |
| `notebooks/DEMGNFCA.ipynb` | The method class and the v2 script in notebook form. | Section 3 |
| `src/demg_nfca_v1_class.py` | Earlier class version with fixed thresholds (0.5, 0.3, 0.3). Kept for the record. | Not used for any result |
| `figures/` | Figures 1 to 3 of the manuscript (PNG). | Figures 1 to 3 |

## Run

```
pip install -r requirements.txt
python src/demg_nfca_v2.py          # example, prints CDI = 0.1042
python src/verify_example.py        # independent check of the example
python comparison/comp2.py          # Table 9 (takes a few seconds)
```

`drift_lib.py` downloads the electricity data from the UCI repository the first time it runs (`load_electricity()`). The functions `run_phase1`, `run_screening`, and `run_case` run the experiments of Section 6 on D3.

## Data

The data are not stored here. They are public and are cited in the manuscript:

- Beijing Multi-Site Air Quality, S. Chen, UCI Machine Learning Repository, https://doi.org/10.24432/C5RK5G (CC BY 4.0)
- ElectricityLoadDiagrams20112014, A. Trindade, UCI Machine Learning Repository, https://doi.org/10.24432/C58C86 (CC BY 4.0)
- Air Quality Data in India (2015-2020), R. Rao, Kaggle, https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india (originally published by the Central Pollution Control Board, Government of India)

## Citation

See `CITATION.cff`. After the Zenodo release, cite the DOI that Zenodo assigns to the release.

## Licence

Code: MIT (see `LICENSE`). The datasets keep the licences of their sources.
