# Synthetic Malware Data Generation Using CTGAN

A tabular Generative AI pipeline for **synthetic malware feature generation (CTGAN & TVAE)**, **quality/privacy evaluation**, and **downstream classification** (`RandomForest`, `XGBoost`, `MLP`).

> Author: **Monu Kumar**

---

## Project Structure

```text
.
├── .vscode/                    # Recommended extensions, settings, debug config
├── src/
│   ├── 01_load_data.py         # Demo Stage 1: load_diabetes dataset
│   ├── 02_preprocess.py        # Demo Stage 2: leak-free split & severity binning
│   ├── 01_load_bodmas.py       # BODMAS Stage 1: load & inspect bodmas.npz + metadata
│   ├── 02_preprocess_bodmas.py # BODMAS Stage 2: split, impute, drop constants & top-K features
│   ├── 03_train_ctgan.py       # Stage 3: Train CTGAN & TVAE (SDV 2.x), generate synthetic CSVs
│   ├── 04_eval_quality.py      # Stage 4: SDV quality, KS test, JS div, correlations, NN privacy check
│   └── 05_train_models.py      # Stage 5: Compare RF, XGBoost & MLP across 5 setups incl. TSTR
├── .gitignore
└── requirements.txt
```

`data/`, `models/`, and `outputs/` are created automatically and excluded from git.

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

## Option 1: Run on Real BODMAS Dataset (Recommended)

1. Download **`bodmas.npz`** (~250 MB) and **`bodmas_metadata.csv`** (~12 MB) from the official BODMAS page:
   - https://whyisyoung.github.io/BODMAS/
2. Place both files inside `data/raw/`.
3. Run:

```bash
python src/01_load_bodmas.py
python src/02_preprocess_bodmas.py
python src/03_train_ctgan.py
python src/04_eval_quality.py
python src/05_train_models.py
```

### Configurable Modes in `src/02_preprocess_bodmas.py`
- `TASK = "binary"` *(default)* — ground-truth `0=Benign`, `1=Malware`
- `TASK = "family"` — top-N malware families from `bodmas_metadata.csv`
- `TASK = "severity"` — requires a documented `data/raw/severity_mapping.csv` with columns `family,severity,justification` (`0=Low`, `1=Medium`, `2=High`, `3=Critical`), since BODMAS does not ship validated severity labels natively
- `SPLIT_MODE = "stratified"` *(default)* or `"temporal"` (chronological split for concept drift analysis)
- `TOP_K_FEATURES = 30`, `MAX_TRAIN_ROWS = 1750`, `MAX_VAL_ROWS = 375`, `MAX_TEST_ROWS = 375` (2,500 total real samples, stratified 70/15/15; increase for larger experiments)

---

## Option 2: Run the Quick Demo Prototype (`load_diabetes`)

```bash
python src/01_load_data.py
python src/02_preprocess.py
python src/03_train_ctgan.py
python src/04_eval_quality.py
python src/05_train_models.py
```

### Demo Prototype Benchmark Results (`load_diabetes`)

| Generator | SDV Quality (↑) | Mean KS (↓) | Mean JS Div (↓) | Corr Similarity (↑) | Exact Duplicates (↓) | Min NN Dist (↑) | Mean NN Dist |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CTGAN | 0.7230 | 0.2606 | 0.0905 | 0.8641 | 0 | **0.9702** | 2.7752 |
| TVAE | **0.8253** | **0.2020** | **0.0320** | **0.9565** | 0 | 0.3483 | 1.5815 |

| Setup | Train Rows | RandomForest Macro F1 | XGBoost Macro F1 | MLP Macro F1 |
| --- | :---: | :---: | :---: | :---: |
| Real only | 309 | 0.4290 | **0.4739** | 0.4292 |
| Real + CTGAN | 1309 | 0.4063 | 0.3904 | 0.3787 |
| Real + TVAE | 1309 | **0.4994** | 0.4515 | **0.4667** |
| CTGAN only (TSTR) | 1000 | 0.3584 | 0.4494 | 0.2421 |
| TVAE only (TSTR) | 1000 | 0.3849 | 0.3621 | 0.3243 |

---

## Outputs Generated

In `outputs/`:
- `quality_summary.csv`
- `feature_distributions.png`
- `correlation_heatmaps.png`
- `model_comparison.csv`
- `model_comparison_f1.png`
