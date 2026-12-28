# Mohs Hardness Predictor

**The data is a synthetic Kaggle benchmark ([playground-series-s3e25](https://www.kaggle.com/competitions/playground-series-s3e25)). The model has not been validated on real minerals.**

## Overview and features
Estimates Mohs hardness from 11 compositional features. Prediction form, performance dashboard, per-browser history and an About page.

## Architecture
React (Vite, Tailwind, Recharts) → FastAPI → `ml/model/model.joblib`; history in SQLite.

## Data
10,407 labelled rows, 11 numeric features, no missing values. Rows per range: 1–2: 2,516; 3–4: 2,133; 5–6: 5,366; 7–8: 303; 9–10: 89. Ranges are [1,3), [3,5), [5,7), [7,9), [9,10].

## Production model: the original
`HistGradientBoostingRegressor` (absolute-error loss), no scaling or imputation, selected in `project.ipynb`.

| Holdout, seed 42 (2,082 rows) | Value |
|---|---|
| MAE | 0.868 |
| MedAE | 0.529 |
| RMSE | 1.244 |
| R² | 0.430 |
| MAE by range, 1–2 to 9–10 | 1.24, 0.99, 0.56, 1.75, 3.27 |

The served model is refit on all rows, so these scores describe the same settings trained on 80%.

## Experiments
**Experiment 2 (earlier, `ml/experiment_weighted.py`).** Square-root inverse-frequency weights. Holdout MAE 0.890, 9–10 MAE 2.01, 5–6 MAE 0.69. Kept as `model_weighted.joblib`, not in production.

**Experiment 3 (`ml/experiment.py`, `ml/report.py`).** Nested CV with identical folds. **Only 2 of 3 planned repeats were completed.**

| CV | MAE | RMSE | R² | 9–10 MAE |
|---|---|---|---|---|
| Original | 0.888 | 1.275 | 0.424 | 3.81 |
| Stack | 0.875 | 1.242 | 0.454 | 3.35 |
| Average | 0.878 | 1.236 | 0.459 | 3.30 |
| XGBoost | 0.880 | 1.243 | 0.452 | 3.18 |
| Weighted | 0.904 | 1.279 | 0.421 | 2.37 |

Replacement rule: MAE at least 0.020 lower with the paired 95% interval below zero, RMSE and R² no worse, no range more than 0.10 worse, no worse MAE on the re-evaluation split, model under about 50 MB. The stack gained 0.013, below the threshold, so nothing replaced the original.

The re-evaluation split (seed 2026) reuses rows seen in earlier work and is **not an independent external test set**. Full results: `results/experiment3/REPORT.md`.

## Run locally (from the repo root)
    pip install -r backend/requirements.txt
    uvicorn backend.main:app --reload
    cd frontend && npm install && npm run dev

Tests: `pip install pytest httpx && python -m pytest backend/tests`

## Model safety
- `python ml/export.py` verifies the production model and writes nothing.
- Switching needs `python ml/export.py --promote weighted --approve`.
- Experiment scripts never write production files. Their extra packages are in `ml/requirements-experiments.txt`. Rerunning `experiment.py` then `report.py` can add the third repeat and rewrites the Experiment 3 report.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | /api/health | Model status |
| GET | /api/model-info | Parameters and feature ranges |
| GET | /api/metrics | Production metrics and charts |
| POST | /api/predict | JSON with the 11 features |
| GET, DELETE | /api/history | List or clear this browser's history |

## Deploy
1. Render: create a Blueprint from this repo (`render.yaml`).
2. Vercel: root directory `frontend`, set `VITE_API_URL` to the Render URL.
3. Set `CORS_ORIGINS` on Render to the Vercel URL, without a trailing slash.

## Known limitations
- Synthetic data; no validation on real minerals.
- Only 89 rows are 9–10, and errors there are large.
- Experiment 3 is incomplete, with limited tuning (5 configurations per family).
- The dashboard's "original" and "Current" values are identical because the original is in production.
- History uses a browser ID, not authentication, and is lost on restarts of Render's free tier.
- No browser or frontend tests have been run.
