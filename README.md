# Synthetic Malware Data Generation Using CTGAN

A tabular Generative AI prototype pipeline for **synthetic data generation (CTGAN & TVAE)**, **quality/privacy evaluation**, and **downstream severity classification** (`RandomForest`, `XGBoost`, `MLP`).

> Author: **Monu Kumar**

---

## Project Structure

```text
.
├── .vscode/                  # Recommended extensions, settings, debug config
├── src/
│   ├── 01_load_data.py       # Stage 1: Load dataset (currently demo load_diabetes)
│   ├── 02_preprocess.py      # Stage 2: Clean, leak-free train/val/test split & severity binning
│   ├── 03_train_ctgan.py     # Stage 3: Train CTGAN & TVAE (SDV 2.x), generate synthetic CSVs
│   ├── 04_eval_quality.py    # Stage 4: SDV quality, KS test, JS div, correlations, NN privacy check
│   └── 05_train_models.py    # Stage 5: Compare RF, XGBoost & MLP across 5 setups incl. TSTR
├── .gitignore
└── requirements.txt
```

`data/`, `models/`, and `outputs/` are created automatically when you run the scripts and are excluded from git.

---

## Setup

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

*(Note: `src/03_train_ctgan.py` and `src/04_eval_quality.py` target **SDV 2.x**.)*

---

## Run the Pipeline

```bash
python src/01_load_data.py
python src/02_preprocess.py
python src/03_train_ctgan.py
python src/04_eval_quality.py
python src/05_train_models.py
```

Outputs generated in `outputs/`:
- `quality_summary.csv`
- `feature_distributions.png`
- `correlation_heatmaps.png`
- `model_comparison.csv`
- `model_comparison_f1.png`

---

## Prototype Benchmark Results (`load_diabetes` demo dataset)

### Synthetic Data Quality

| Generator | SDV Quality (↑) | Mean KS (↓) | Mean JS Div (↓) | Corr Similarity (↑) | Exact Duplicates (↓) | Min NN Dist (↑) | Mean NN Dist |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CTGAN | 0.7230 | 0.2606 | 0.0905 | 0.8641 | 0 | **0.9702** | 2.7752 |
| TVAE | **0.8253** | **0.2020** | **0.0320** | **0.9565** | 0 | 0.3483 | 1.5815 |

### Downstream 4-Class Classification (Untouched Real Test Set: 67 rows)

| Setup | Train Rows | RandomForest Macro F1 | XGBoost Macro F1 | MLP Macro F1 |
| --- | :---: | :---: | :---: | :---: |
| Real only | 309 | 0.4290 | **0.4739** | 0.4292 |
| Real + CTGAN | 1309 | 0.4063 | 0.3904 | 0.3787 |
| Real + TVAE | 1309 | **0.4994** | 0.4515 | **0.4667** |
| CTGAN only (TSTR) | 1000 | 0.3584 | 0.4494 | 0.2421 |
| TVAE only (TSTR) | 1000 | 0.3849 | 0.3621 | 0.3243 |

---

## Next Steps

1. Replace the `load_diabetes` demo loader in `src/01_load_data.py` with **BODMAS** (`bodmas.npz` + `bodmas_metadata.csv`).
2. Add feature selection (reducing 2,381 features to a CTGAN-friendly subset) and a documented severity annotation methodology (`0=Low`, `1=Medium`, `2=High`, `3=Critical`).
3. Scale up training rows and tune synthetic-to-real augmentation ratios (`0.5x`, `1x`, `2x`).
