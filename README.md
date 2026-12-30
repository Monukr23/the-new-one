# Synthetic Malware Data Generation Using CTGAN & TVAE

A tabular Generative AI pipeline for **synthetic malware feature generation (`CTGAN` & `TVAE`)**, **statistical quality & privacy evaluation**, and **downstream malware detection** (`RandomForest`, `XGBoost`, `MLP`) using the real **BODMAS** dataset.

> Author: **Monu Kumar**

---

## Project Structure

```text
.
├── .vscode/                    # Recommended extensions, settings, debug config
├── frontend/                   # Interactive SynthMal web UI (HTML/CSS/JS, offline SVG charts)
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── src/
│   ├── 01_load_data.py         # Demo Stage 1: load_diabetes dataset
│   ├── 02_preprocess.py        # Demo Stage 2: leak-free split & severity binning
│   ├── 01_load_bodmas.py       # BODMAS Stage 1: load & inspect bodmas.npz + metadata
│   ├── 02_preprocess_bodmas.py # BODMAS Stage 2: sample 2,500 rows, split 70/15/15 & top-30 features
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

## Run on Real BODMAS Dataset

1. Download **`bodmas.npz`** (~250 MB) and **`bodmas_metadata.csv`** (~12 MB) from https://whyisyoung.github.io/BODMAS/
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
- `TOTAL_SAMPLES = 2500`, `TOP_K_FEATURES = 30` (samples 2,500 rows first, then splits 70/15/15 → `1,750` train / `375` val / `375` test)

---

## Real BODMAS Results (2,500 Stratified Samples, Top 30 Features)

### Synthetic Data Quality & Privacy (`outputs/quality_summary.csv`)

| Generator | SDV Quality (↑) | Mean KS (↓) | Mean JS Div (↓) | Corr Similarity (↑) | Exact Duplicates (↓) | Min NN Dist (↑) | Mean NN Dist |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CTGAN | 0.7392 | 0.2757 | 0.0164 | 0.9374 | **0** | **0.8923** | **3.2857** |
| TVAE | **0.8252** | **0.1563** | **0.0100** | **0.9558** | **0** | 0.2089 | 1.3288 |

### Binary Malware Detection on Untouched Real Test Set (375 rows)

| Setup | Train Rows | RandomForest Acc / F1 / AUC | XGBoost Acc / F1 / AUC | MLP Acc / F1 / AUC |
| --- | :---: | :---: | :---: | :---: |
| **Real only** | 1,750 | **0.9787** / **0.9782** / 0.9964 | **0.9733** / **0.9728** / 0.9947 | 0.9547 / 0.9538 / 0.9867 |
| **Real + CTGAN** | 3,500 | 0.9733 / 0.9727 / 0.9954 | 0.9627 / 0.9619 / 0.9937 | 0.9413 / 0.9406 / 0.9898 |
| **Real + TVAE** | 3,500 | 0.9733 / 0.9727 / **0.9972** | 0.9680 / 0.9673 / **0.9962** | **0.9600** / **0.9591** / **0.9942** |
| **CTGAN only (TSTR)** | 1,750 | 0.6613 / 0.5812 / 0.7594 | 0.6187 / 0.5109 / 0.6847 | 0.7547 / 0.7407 / 0.8363 |
| **TVAE only (TSTR)** | 1,750 | **0.9280** / **0.9256** / 0.9793 | **0.9253** / **0.9229** / **0.9837** | **0.9067** / **0.9029** / 0.9445 |

### Key Findings
- **Top 30 BODMAS features preserve strong signal:** Random Forest reached **97.87% accuracy / 0.9782 Macro F1 / 0.9964 ROC-AUC** on just 1,750 real training samples.
- **TVAE excels at fidelity & ML utility (TSTR):** Beat CTGAN across all statistical fidelity metrics (`SDV 0.8252`, `KS 0.1563`, `JS 0.0100`, `Corr 0.9558`) and reached **92.80% accuracy / 0.9256 Macro F1** training *only* on synthetic data (`TSTR`).
- **Clear fidelity vs. privacy trade-off:** Neither model memorized exact rows (`0` duplicates), while **CTGAN** generated significantly farther/more diverse samples (`Min NN Dist = 0.8923` vs `0.2089` — **4.3× farther** from the closest real sample).
- **`Real + TVAE` improved ROC-AUC on all 3 classifiers** (RF `0.9964 → 0.9972`, XGBoost `0.9947 → 0.9962`, MLP `0.9867 → 0.9942`) and boosted MLP Macro F1 (`0.9538 → 0.9591`).

---

## Prior Demo Prototype (`load_diabetes`, 442 rows)

| Generator | SDV Quality (↑) | Mean KS (↓) | Mean JS Div (↓) | Corr Similarity (↑) | Exact Duplicates (↓) | Min NN Dist (↑) | Mean NN Dist |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CTGAN | 0.7230 | 0.2606 | 0.0905 | 0.8641 | 0 | **0.9702** | 2.7752 |
| TVAE | **0.8253** | **0.2020** | **0.0320** | **0.9565** | 0 | 0.3483 | 1.5815 |

| Setup | Train Rows | RandomForest Macro F1 | XGBoost Macro F1 | MLP Macro F1 |
| --- | :---: | :---: | :---: | :---: |
| Real only | 309 | 0.4290 | **0.4739** | 0.4292 |
| Real + CTGAN | 1,309 | 0.4063 | 0.3904 | 0.3787 |
| Real + TVAE | 1,309 | **0.4994** | 0.4515 | **0.4667** |
| CTGAN only (TSTR) | 1,000 | 0.3584 | 0.4494 | 0.2421 |
| TVAE only (TSTR) | 1,000 | 0.3849 | 0.3621 | 0.3243 |

---

## Outputs Generated

In `outputs/`:
- `quality_summary.csv`
- `feature_distributions.png`
- `correlation_heatmaps.png`
- `model_comparison.csv`
- `model_comparison_f1.png`

---

## Interactive Frontend (SynthMal)

Open `frontend/index.html` directly in your browser (or use the VS Code **Live Server** extension) — no `npm install` or external charting CDN required.

- Toggle between **BODMAS (2,500)** and **Demo (`load_diabetes`, 442)** results
- Explore the 6-step pipeline architecture with data-flow metadata
- Switch classifier chart metrics (`Macro F1`, `Accuracy`, `ROC-AUC`, `Precision`, `Recall`) and filter by model
- Inspect the **Fidelity vs. Privacy** trade-off scatter plot and statistical comparison bars
- Sort the results table, export CSV, copy a viva summary, print a clean report, or load your own local `outputs/*.csv` files

