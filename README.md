# DEMG-NFCA: concept drift index for neutrosophic formal concept analysis

Code, figures, and example for the manuscript "A Concept Drift Index for Neutrosophic Formal Concept Analysis with Data-Driven Scaling and Two-Score Attribute Screening" by Uma Maherswari Thathappagaari and Kaspar S, Vellore Institute of Technology, Vellore, India.

## Contents

| Path | What it holds | Where it is used in the paper |
|---|---|---|
| `src/demg_nfca_v2.py` | The method on the small example: attribute scores, reduction, data-driven thresholds over all attributes (set `SCOPE = 'reduced'` for the M′-scope variant), binary contexts, concepts, CDI. Needs numpy only. | Sections 3 and 4 (CDI = 0.1042 for the example) |
| `src/verify_example.py` | Independent recomputation of every number in the example. | Section 4, Tables 4 to 8 |
| `src/drift_lib.py` | Real-data study on all three datasets: D3 electricity (rescaling and shift tests, missing readings, binarisation rules, screening, sensitivity, case study, year-pair permutation tests), D2 India (exact permutation tests, power) and D1 Beijing (permutation tests by screening threshold). | Sections 5 and 6 |
| `src/run_real_data.py` | Command-line runner: `d3_phase1`, `d3_screening`, `d3_case`, `d3_phase2`, `d2`, `d1`. Each step prints the tables it reproduces. | Section 6 |
| `comparison/comp.py`, `comparison/comp2.py` | Simulation of the fixed-threshold rules against the data-driven rule. `comp2.py` writes `comparison_results.json`. | Section 4.7, Table 9 |
| `notebooks/DEMGNFCA.ipynb` | The method class and the v2 script in notebook form. | Section 3 |
| `notebooks/Reproduce_Tables_11_12_13.ipynb` | Colab notebook that reruns modules 1 to 3 on D3 and compares 160 values with Tables 11, 12, 13 and S2. | Section 6.1 to 6.3 |
| `Results/` | Saved outputs (txt and csv) of the real-data runs: modules 1 to 3, D3 year pairs, D2 and D1. These are the values printed in Tables 11 to 18 and S2 to S12. | Section 6 |
| `src/demg_nfca_v1_class.py` | Earlier class version with fixed thresholds (0.5, 0.3, 0.3). Kept for the record. | Not used for any result |
| `figures/` | Figures 1 to 3 of the manuscript (PNG). | Figures 1 to 3 |
| `conexp/` | The two binary contexts of the worked example in Burmeister format (`example_t1.cxt`, `example_t2.cxt`). Open them in ConExp to redraw the lattices of Fig. 3. | Fig. 3, Table 7 |

## Run

```
pip install -r requirements.txt
python src/demg_nfca_v2.py          # example, prints CDI = 0.1042
python src/verify_example.py        # independent check of the example
python comparison/comp2.py          # Table 9 (takes a few seconds)
```

`drift_lib.py` downloads the electricity data from the UCI repository the first time it runs (`load_electricity()`). The functions `run_phase1`, `run_screening`, `run_case` and `run_phase2` run the experiments of Section 6 on D3. `run_d2` and `run_d1` run the India and Beijing studies. D1 is fetched from the UCI repository and D2 from Kaggle (`kagglehub`, or a manual upload of `city_day.csv`). Run `python src/run_real_data.py d3_phase2`, `d2` or `d1` to reproduce a step.

## Data

The data are not stored here. They are public and are cited in the manuscript:

- Beijing Multi-Site Air Quality, S. Chen, UCI Machine Learning Repository, https://doi.org/10.24432/C5RK5G (CC BY 4.0)
- ElectricityLoadDiagrams20112014, A. Trindade, UCI Machine Learning Repository, https://doi.org/10.24432/C58C86 (CC BY 4.0)
- Air Quality Data in India (2015-2020), R. Rao, Kaggle, https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india (originally published by the Central Pollution Control Board, Government of India)

## Citation

See `CITATION.cff`. After the Zenodo release, cite the DOI that Zenodo assigns to the release.

## Licence

Code: MIT (see `LICENSE`). The datasets keep the licences of their sources.
