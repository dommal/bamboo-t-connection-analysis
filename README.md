# Bamboo T-connection analysis

This repo contains analysis of a typical bamboo connection pull-in capacity 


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
- `run_pipeline.py` shows the full end-to-end workflow
- summary CSVs in `results/tables/` 



