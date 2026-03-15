# Bamboo T-connection analysis

This repository-style layout splits the original monolithic analysis script into a clean, recruiter-friendly pipeline focused on:
- reproducible data loading and feature engineering
- analytical model comparison
- data-driven regression modelling
- dimensional analysis
- characteristic design checks
- load-displacement post-processing

## Folder layout

```text
/home/dommal/T-connection bamboo
├── config.py
├── data_loader.py
├── theory_models.py
├── regression_models.py
├── dimensional_analysis.py
├── characteristic_models.py
├── load_displacement.py
├── reporting.py
├── run_pipeline.py
├── requirements.txt
├── data/
│   ├── DM Summary.xlsx
│   ├── Batch 1-3.csv
│   ├── Batch 4.csv
│   ├── Batch 5.csv
│   ├── Batch 6.csv
│   └── Batch 7.csv
└── results/
    ├── executive_summary.md
    ├── pipeline_manifest.csv
    ├── tables/
    └── figures/
```

## Recommended run order

The fastest way to reproduce everything is:

```bash
python run_pipeline.py
```

Internally, the pipeline is organised as:
1. `data_loader.py` – loads the workbook and creates engineered features
2. `theory_models.py` – fits the NS and EW analytical models
3. `regression_models.py` – compares power-law regression candidates
4. `dimensional_analysis.py` – fits pi-group models
5. `characteristic_models.py` – builds lower-bound / characteristic predictions
6. `load_displacement.py` – summarises normalised load-displacement curves
7. `reporting.py` – writes CSV tables and a markdown summary for GitHub

## Why this structure presents better on GitHub

- each script has a single responsibility
- `run_pipeline.py` shows the full end-to-end workflow clearly
- summary CSVs in `results/tables/` make the project easy to review without rerunning code
- saved figures in `results/figures/` make the modelling results skimmable for recruiters
- the modular layout is easier to test, extend, and discuss in interviews

## Notes

- The code uses the exact base paths you requested:
  - data: `/home/dommal/T-connection bamboo/data`
  - results: `/home/dommal/T-connection bamboo/results`
- In this environment the raw data files were not available, so the pipeline was structured and validated syntactically, but numeric results will only be produced when you run it in your WSL setup with the real data files present.
