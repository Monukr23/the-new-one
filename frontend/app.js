/* ============================================================
   SynthMal — Interactive Data & Visualization Logic
   Zero external chart dependencies (works 100% offline).
   ============================================================ */

const DEFAULT_DATA = {
  bodmas: {
    key: "bodmas",
    name: "BODMAS (2,500 stratified samples)",
    splitLabel: "1,750 / 375 / 375",
    featuresLabel: "30 features",
    subtitle:
      "Comparing <strong>CTGAN</strong> and <strong>TVAE</strong> on pre-extracted Windows PE feature vectors from the <strong>BODMAS</strong> dataset — measuring statistical fidelity, memorization privacy, and downstream detection utility across 375 untouched real test samples.",
    pipeline: [
      {
        id: 1,
        title: "Real Malware Dataset",
        file: "01_load_bodmas.py",
        heading: "1. Safe Pre-Extracted BODMAS Vectors",
        description:
          "Loads numeric Windows PE feature arrays (X, y) and metadata (SHA-256, timestamp, malware family) from the public BODMAS archive — zero executable viruses ever touch disk.",
        meta: [
          ["Full archive", "134,435 x 2,381"],
          ["Benign / Malware", "77,142 / 57,293"],
          ["Malware families", "581"],
          ["Source files", "bodmas.npz + CSV"],
        ],
      },
      {
        id: 2,
        title: "Preprocess & Split",
        file: "02_preprocess_bodmas.py",
        heading: "2. Sample 2,500 First & Leak-Free Feature Selection",
        description:
          "Samples exactly 2,500 stratified rows before freeing the full archive from RAM, splits 70/15/15, then runs NaN/Inf imputation, constant-column removal, and top-30 Random Forest feature selection on the training split only.",
        meta: [
          ["Train / Val / Test", "1,750 / 375 / 375"],
          ["Feature reduction", "2,381 -> 30"],
          ["Imputation", "Train medians only"],
          ["Task label", "0=Benign, 1=Malware"],
        ],
      },
      {
        id: 3,
        title: "Train Generators",
        file: "03_train_ctgan.py",
        heading: "3. CTGAN & TVAE Generative Models (SDV 2.x)",
        description:
          "Trains both CTGANSynthesizer (adversarial network) and TVAESynthesizer (variational autoencoder) strictly on train_real.csv. Validation and test rows are never shown to either generator.",
        meta: [
          ["Training input", "1,750 x 31"],
          ["Epochs / Batch", "300 / 500"],
          ["Library", "SDV 2.2.1"],
          ["Saved artifacts", "models/*.pkl"],
        ],
      },
      {
        id: 4,
        title: "Synthetic Dataset",
        file: "data/processed/*.csv",
        heading: "4. Artificial Tabular Feature Records",
        description:
          "Samples 1,750 new synthetic rows (1:1 ratio with real training data) from each trained generator. Every row contains realistic numerical features — never executable malware code.",
        meta: [
          ["CTGAN output", "1,750 rows x 31"],
          ["TVAE output", "1,750 rows x 31"],
          ["Augmentation ratio", "1:1 (real:syn)"],
          ["Exact copies", "0 for both models"],
        ],
      },
      {
        id: 5,
        title: "ML Classifiers",
        file: "05_train_models.py",
        heading: "5. RandomForest, XGBoost & MLP Evaluation",
        description:
          "Trains three diverse classifiers across five experimental configurations: Real only (baseline), Real + CTGAN, Real + TVAE, CTGAN only (TSTR), and TVAE only (TSTR). MLP uses StandardScaler inside a Pipeline.",
        meta: [
          ["Models", "RF, XGBoost, MLP"],
          ["Setups compared", "5 (incl. TSTR)"],
          ["Test set", "375 untouched real"],
          ["Target metric", "Macro F1 & ROC-AUC"],
        ],
      },
      {
        id: 6,
        title: "Quality & Privacy",
        file: "04_eval_quality.py",
        heading: "6. Fidelity, Utility & Memorization Checks",
        description:
          "Evaluates generated tables beyond accuracy using SDV Quality (SDMetrics), Kolmogorov-Smirnov test, Jensen-Shannon divergence, correlation similarity, exact duplicate count, and Nearest-Neighbor distance from real rows.",
        meta: [
          ["Fidelity winner", "TVAE (0.8252 SDV)"],
          ["Privacy winner", "CTGAN (0.8923 NN)"],
          ["Best TSTR F1", "0.9256 (TVAE + RF)"],
          ["Best AUC overall", "0.9972 (Real+TVAE)"],
        ],
      },
    ],
    quality: [
      {
        Generator: "CTGAN",
        SDV_Quality: 0.7392,
        Mean_KS: 0.2757,
        Mean_JS: 0.0164,
        Corr_Sim: 0.9374,
        Exact_Duplicates: 0,
        Min_NN_Dist: 0.8923,
        Mean_NN_Dist: 3.2857,
      },
      {
        Generator: "TVAE",
        SDV_Quality: 0.8252,
        Mean_KS: 0.1563,
        Mean_JS: 0.01,
        Corr_Sim: 0.9558,
        Exact_Duplicates: 0,
        Min_NN_Dist: 0.2089,
        Mean_NN_Dist: 1.3288,
      },
    ],
    models: [
      { Setup: "Real only", Train_Rows: 1750, Model: "RandomForest", Accuracy: 0.9787, Macro_Precision: 0.9769, Macro_Recall: 0.9798, Macro_F1: 0.9782, ROC_AUC: 0.9964 },
      { Setup: "Real only", Train_Rows: 1750, Model: "XGBoost", Accuracy: 0.9733, Macro_Precision: 0.9715, Macro_Recall: 0.9744, Macro_F1: 0.9728, ROC_AUC: 0.9947 },
      { Setup: "Real only", Train_Rows: 1750, Model: "MLP", Accuracy: 0.9547, Macro_Precision: 0.9519, Macro_Recall: 0.9565, Macro_F1: 0.9538, ROC_AUC: 0.9867 },
      { Setup: "Real + CTGAN", Train_Rows: 3500, Model: "RandomForest", Accuracy: 0.9733, Macro_Precision: 0.9727, Macro_Recall: 0.9727, Macro_F1: 0.9727, ROC_AUC: 0.9954 },
      { Setup: "Real + CTGAN", Train_Rows: 3500, Model: "XGBoost", Accuracy: 0.9627, Macro_Precision: 0.9606, Macro_Recall: 0.9634, Macro_F1: 0.9619, ROC_AUC: 0.9937 },
      { Setup: "Real + CTGAN", Train_Rows: 3500, Model: "MLP", Accuracy: 0.9413, Macro_Precision: 0.9381, Macro_Recall: 0.9458, Macro_F1: 0.9406, ROC_AUC: 0.9898 },
      { Setup: "Real + TVAE", Train_Rows: 3500, Model: "RandomForest", Accuracy: 0.9733, Macro_Precision: 0.9727, Macro_Recall: 0.9727, Macro_F1: 0.9727, ROC_AUC: 0.9972 },
      { Setup: "Real + TVAE", Train_Rows: 3500, Model: "XGBoost", Accuracy: 0.968, Macro_Precision: 0.966, Macro_Recall: 0.9689, Macro_F1: 0.9673, ROC_AUC: 0.9962 },
      { Setup: "Real + TVAE", Train_Rows: 3500, Model: "MLP", Accuracy: 0.96, Macro_Precision: 0.9587, Macro_Recall: 0.9595, Macro_F1: 0.9591, ROC_AUC: 0.9942 },
      { Setup: "CTGAN only (TSTR)", Train_Rows: 1750, Model: "RandomForest", Accuracy: 0.6613, Macro_Precision: 0.7227, Macro_Recall: 0.6089, Macro_F1: 0.5812, ROC_AUC: 0.7594 },
      { Setup: "CTGAN only (TSTR)", Train_Rows: 1750, Model: "XGBoost", Accuracy: 0.6187, Macro_Precision: 0.6545, Macro_Recall: 0.5603, Macro_F1: 0.5109, ROC_AUC: 0.6847 },
      { Setup: "CTGAN only (TSTR)", Train_Rows: 1750, Model: "MLP", Accuracy: 0.7547, Macro_Precision: 0.7559, Macro_Recall: 0.7364, Macro_F1: 0.7407, ROC_AUC: 0.8363 },
      { Setup: "TVAE only (TSTR)", Train_Rows: 1750, Model: "RandomForest", Accuracy: 0.928, Macro_Precision: 0.9311, Macro_Recall: 0.9217, Macro_F1: 0.9256, ROC_AUC: 0.9793 },
      { Setup: "TVAE only (TSTR)", Train_Rows: 1750, Model: "XGBoost", Accuracy: 0.9253, Macro_Precision: 0.9278, Macro_Recall: 0.9194, Macro_F1: 0.9229, ROC_AUC: 0.9837 },
      { Setup: "TVAE only (TSTR)", Train_Rows: 1750, Model: "MLP", Accuracy: 0.9067, Macro_Precision: 0.9125, Macro_Recall: 0.8974, Macro_F1: 0.9029, ROC_AUC: 0.9445 },
    ],
    insight:
      "<strong>Key finding:</strong> <strong>TVAE-only (TSTR)</strong> reached <strong>0.9256 Macro F1</strong> on untouched real malware data — only 5.3 points below real training — and <strong>Real + TVAE</strong> improved <strong>ROC-AUC across all three classifiers</strong> (RF 0.9972, XGBoost 0.9962, MLP 0.9942). Meanwhile, <strong>CTGAN</strong> kept samples <strong>4.3x farther</strong> from the closest real sample (0.8923 vs 0.2089), illustrating the fidelity-vs-privacy trade-off.",
  },

  demo: {
    key: "demo",
    name: "Demo Prototype (load_diabetes, 442 rows)",
    splitLabel: "309 / 66 / 67",
    featuresLabel: "10 features",
    subtitle:
      "Initial end-to-end prototype run on scikit-learn's <strong>load_diabetes</strong> dataset (4-class quartile-binned severity labels) built to validate CTGAN, TVAE, evaluation metrics, and leak-free splitting before switching to BODMAS.",
    pipeline: [
      {
        id: 1,
        title: "Demo Dataset",
        file: "01_load_data.py",
        heading: "1. Built-In load_diabetes Sanity Check",
        description:
          "Used scikit-learn's clean tabular dataset (442 rows, 10 numeric features) to verify the entire pipeline before downloading and processing BODMAS.",
        meta: [
          ["Rows x Columns", "442 x 11"],
          ["Missing values", "0"],
          ["Target type", "Quartile-binned 0-3"],
          ["Saved CSV", "diabetes_dataset.csv"],
        ],
      },
      {
        id: 2,
        title: "Preprocess & Split",
        file: "02_preprocess.py",
        heading: "2. Leak-Free 70/15/15 Split & Severity Binning",
        description:
          "Removed duplicates, split data into train/val/test first, then learned quartile cutoffs from the training split only to form 4 balanced classes (0=Low to 3=Critical).",
        meta: [
          ["Train / Val / Test", "309 / 66 / 67"],
          ["Feature selection", "All 10 kept"],
          ["Leak prevention", "Bins fit on train"],
          ["Classes", "0, 1, 2, 3"],
        ],
      },
      {
        id: 3,
        title: "Train Generators",
        file: "03_train_ctgan.py",
        heading: "3. CTGAN & TVAE on 309 Training Rows",
        description:
          "Trained both synthesizers for 300 epochs (batch size 100) using SDV 2.2.1 strictly on the 309 real training rows.",
        meta: [
          ["Training input", "309 x 11"],
          ["Epochs / Batch", "300 / 100"],
          ["Library", "SDV 2.2.1"],
          ["Saved artifacts", "models/*.pkl"],
        ],
      },
      {
        id: 4,
        title: "Synthetic Dataset",
        file: "data/processed/*.csv",
        heading: "4. 1,000 Generated Rows per Model",
        description:
          "Sampled 1,000 synthetic rows from both CTGAN and TVAE (approx. 3.2x the training set size) to test aggressive data augmentation.",
        meta: [
          ["CTGAN output", "1,000 rows x 11"],
          ["TVAE output", "1,000 rows x 11"],
          ["Augmentation ratio", "3.2:1 (syn:real)"],
          ["Exact copies", "0 for both models"],
        ],
      },
      {
        id: 5,
        title: "ML Classifiers",
        file: "05_train_models.py",
        heading: "5. 4-Class Severity Classification",
        description:
          "Compared RandomForest, XGBoost, and MLP across all 5 setups on the 67 untouched real test samples. Random guessing on 4 balanced classes is 0.25.",
        meta: [
          ["Models", "RF, XGBoost, MLP"],
          ["Best overall", "Real+TVAE (RF 0.4994)"],
          ["Test set", "67 untouched real"],
          ["Random baseline", "0.2500"],
        ],
      },
      {
        id: 6,
        title: "Quality & Privacy",
        file: "04_eval_quality.py",
        heading: "6. Statistical Fidelity & Memorization",
        description:
          "TVAE achieved higher fidelity (0.8253 SDV quality, 0.9565 correlation similarity) on small data, while CTGAN stayed farther from real rows (0.9702 min NN distance).",
        meta: [
          ["Fidelity winner", "TVAE (0.8253 SDV)"],
          ["Privacy winner", "CTGAN (0.9702 NN)"],
          ["JS Divergence", "0.0320 vs 0.0905"],
          ["Exact duplicates", "0 for both models"],
        ],
      },
    ],
    quality: [
      {
        Generator: "CTGAN",
        SDV_Quality: 0.723,
        Mean_KS: 0.2606,
        Mean_JS: 0.0905,
        Corr_Sim: 0.8641,
        Exact_Duplicates: 0,
        Min_NN_Dist: 0.9702,
        Mean_NN_Dist: 2.7752,
      },
      {
        Generator: "TVAE",
        SDV_Quality: 0.8253,
        Mean_KS: 0.202,
        Mean_JS: 0.032,
        Corr_Sim: 0.9565,
        Exact_Duplicates: 0,
        Min_NN_Dist: 0.3483,
        Mean_NN_Dist: 1.5815,
      },
    ],
    models: [
      { Setup: "Real only", Train_Rows: 309, Model: "RandomForest", Accuracy: 0.4328, Macro_Precision: 0.4433, Macro_Recall: 0.439, Macro_F1: 0.429, ROC_AUC: 0.7035 },
      { Setup: "Real only", Train_Rows: 309, Model: "XGBoost", Accuracy: 0.4776, Macro_Precision: 0.4708, Macro_Recall: 0.4803, Macro_F1: 0.4739, ROC_AUC: 0.6932 },
      { Setup: "Real only", Train_Rows: 309, Model: "MLP", Accuracy: 0.4179, Macro_Precision: 0.4438, Macro_Recall: 0.4231, Macro_F1: 0.4292, ROC_AUC: 0.6603 },
      { Setup: "Real + CTGAN", Train_Rows: 1309, Model: "RandomForest", Accuracy: 0.403, Macro_Precision: 0.4144, Macro_Recall: 0.4035, Macro_F1: 0.4063, ROC_AUC: 0.6779 },
      { Setup: "Real + CTGAN", Train_Rows: 1309, Model: "XGBoost", Accuracy: 0.403, Macro_Precision: 0.3895, Macro_Recall: 0.4066, Macro_F1: 0.3904, ROC_AUC: 0.6638 },
      { Setup: "Real + CTGAN", Train_Rows: 1309, Model: "MLP", Accuracy: 0.3731, Macro_Precision: 0.3937, Macro_Recall: 0.3777, Macro_F1: 0.3787, ROC_AUC: 0.605 },
      { Setup: "Real + TVAE", Train_Rows: 1309, Model: "RandomForest", Accuracy: 0.5224, Macro_Precision: 0.5111, Macro_Recall: 0.5252, Macro_F1: 0.4994, ROC_AUC: 0.7022 },
      { Setup: "Real + TVAE", Train_Rows: 1309, Model: "XGBoost", Accuracy: 0.4627, Macro_Precision: 0.4458, Macro_Recall: 0.4697, Macro_F1: 0.4515, ROC_AUC: 0.6764 },
      { Setup: "Real + TVAE", Train_Rows: 1309, Model: "MLP", Accuracy: 0.4776, Macro_Precision: 0.4687, Macro_Recall: 0.4783, Macro_F1: 0.4667, ROC_AUC: 0.6801 },
      { Setup: "CTGAN only (TSTR)", Train_Rows: 1000, Model: "RandomForest", Accuracy: 0.3582, Macro_Precision: 0.369, Macro_Recall: 0.3529, Macro_F1: 0.3584, ROC_AUC: 0.6209 },
      { Setup: "CTGAN only (TSTR)", Train_Rows: 1000, Model: "XGBoost", Accuracy: 0.4478, Macro_Precision: 0.4605, Macro_Recall: 0.4534, Macro_F1: 0.4494, ROC_AUC: 0.65 },
      { Setup: "CTGAN only (TSTR)", Train_Rows: 1000, Model: "MLP", Accuracy: 0.2388, Macro_Precision: 0.2456, Macro_Recall: 0.2441, Macro_F1: 0.2421, ROC_AUC: 0.5273 },
      { Setup: "TVAE only (TSTR)", Train_Rows: 1000, Model: "RandomForest", Accuracy: 0.4179, Macro_Precision: 0.3898, Macro_Recall: 0.4214, Macro_F1: 0.3849, ROC_AUC: 0.6404 },
      { Setup: "TVAE only (TSTR)", Train_Rows: 1000, Model: "XGBoost", Accuracy: 0.403, Macro_Precision: 0.3701, Macro_Recall: 0.4055, Macro_F1: 0.3621, ROC_AUC: 0.6161 },
      { Setup: "TVAE only (TSTR)", Train_Rows: 1000, Model: "MLP", Accuracy: 0.3731, Macro_Precision: 0.328, Macro_Recall: 0.3793, Macro_F1: 0.3243, ROC_AUC: 0.6128 },
    ],
    insight:
      "<strong>Key finding:</strong> On just 309 real training rows, <strong>Real + TVAE</strong> boosted RandomForest Macro F1 from <strong>0.4290 to 0.4994</strong> (+0.0704) and MLP from <strong>0.4292 to 0.4667</strong> (+0.0375). Because only 67 test rows were used, scaling up to BODMAS dramatically sharpened statistical reliability.",
  },
};

const MODEL_COLORS = {
  RandomForest: "#0f766e",
  XGBoost: "#1d4ed8",
  MLP: "#64748b",
};

const METRIC_LABELS = {
  Macro_F1: "Macro F1-Score",
  Accuracy: "Accuracy",
  ROC_AUC: "ROC-AUC",
  Macro_Precision: "Macro Precision",
  Macro_Recall: "Macro Recall",
};

// Mutable state
const state = {
  datasetKey: "bodmas",
  activeStep: 1,
  metric: "Macro_F1",
  modelFilter: "ALL",
  sortCol: "Macro_F1",
  sortDir: "desc",
  customModels: null,
  customQuality: null,
  customName: null,
};

function currentDataset() {
  const base = DEFAULT_DATA[state.datasetKey];
  return {
    ...base,
    models: state.customModels || base.models,
    quality: state.customQuality || base.quality,
    name: state.customName || base.name,
  };
}

function fmt(n, digits = 4) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  return Number(n).toFixed(digits);
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// ============================================================
// Render KPI Strip & Hero Metadata
// ============================================================

function renderHeroAndKPIs() {
  const ds = currentDataset();
  document.getElementById("hero-subtitle").innerHTML = ds.subtitle;
  document.getElementById("dataset-meta-chip").innerHTML = `
    <span>Split:</span>
    <strong class="mono">${escapeHtml(ds.splitLabel)}</strong>
    <span>·</span>
    <strong class="mono">${escapeHtml(ds.featuresLabel)}</strong>
  `;

  const bestRow = [...ds.models].sort((a, b) => b.Macro_F1 - a.Macro_F1)[0];
  const bestAucRow = [...ds.models].sort((a, b) => (b.ROC_AUC || 0) - (a.ROC_AUC || 0))[0];
  const tstrRows = ds.models.filter((r) => r.Setup.toLowerCase().includes("tstr"));
  const bestTstr = [...tstrRows].sort((a, b) => b.Macro_F1 - a.Macro_F1)[0];
  const ctganQ = ds.quality.find((q) => q.Generator === "CTGAN");
  const tvaeQ = ds.quality.find((q) => q.Generator === "TVAE");
  const totalDups = ds.quality.reduce((acc, q) => acc + (Number(q.Exact_Duplicates) || 0), 0);

  const kpis = [
    {
      label: "Best Macro F1",
      value: bestRow ? fmt(bestRow.Macro_F1, 4) : "—",
      sub: bestRow ? `${bestRow.Model} · ${bestRow.Setup}` : "",
      cls: "",
    },
    {
      label: "Best ROC-AUC",
      value: bestAucRow ? fmt(bestAucRow.ROC_AUC, 4) : "—",
      sub: bestAucRow ? `${bestAucRow.Model} · ${bestAucRow.Setup}` : "",
      cls: "text-tvae",
    },
    {
      label: "Best TSTR Macro F1",
      value: bestTstr ? fmt(bestTstr.Macro_F1, 4) : "—",
      sub: bestTstr ? `${bestTstr.Setup.replace(" (TSTR)", "")} · ${bestTstr.Model}` : "",
      cls: "text-ctgan",
    },
    {
      label: "Exact Duplicates",
      value: String(totalDups),
      sub:
        ctganQ && tvaeQ
          ? `NN dist: CTGAN ${fmt(ctganQ.Min_NN_Dist, 2)} vs TVAE ${fmt(tvaeQ.Min_NN_Dist, 2)}`
          : "No memorization detected",
      cls: totalDups === 0 ? "text-tvae" : "text-amber",
    },
  ];

  document.getElementById("kpi-strip").innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-item">
        <div class="kpi-label">${escapeHtml(k.label)}</div>
        <div class="kpi-value ${k.cls}">${escapeHtml(k.value)}</div>
        <div class="kpi-sub">${escapeHtml(k.sub)}</div>
      </div>`
    )
    .join("");
}

// ============================================================
// Render Interactive 6-Step Pipeline
// ============================================================

function renderPipeline() {
  const ds = currentDataset();
  const track = document.getElementById("pipeline-track");
  track.innerHTML = ds.pipeline
    .map(
      (s) => `
      <button
        type="button"
        role="tab"
        aria-selected="${s.id === state.activeStep}"
        class="step-btn ${s.id === state.activeStep ? "active" : ""}"
        data-step="${s.id}"
      >
        <span class="step-num">STEP 0${s.id}</span>
        <span class="step-title">${escapeHtml(s.title)}</span>
        <span class="step-file">${escapeHtml(s.file)}</span>
      </button>`
    )
    .join("");

  track.querySelectorAll(".step-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeStep = Number(btn.dataset.step);
      renderPipeline();
    });
  });

  const step = ds.pipeline.find((s) => s.id === state.activeStep) || ds.pipeline[0];
  document.getElementById("step-detail").innerHTML = `
    <div>
      <h3>${escapeHtml(step.heading)}</h3>
      <p>${escapeHtml(step.description)}</p>
      <span class="code-chip">${escapeHtml(step.file)}</span>
    </div>
    <div class="step-kv">
      ${step.meta
        .map(
          ([k, v]) => `
          <div class="kv-row">
            <span class="kv-key">${escapeHtml(k)}</span>
            <span class="kv-val">${escapeHtml(v)}</span>
          </div>`
        )
        .join("")}
    </div>
  `;
}

// ============================================================
// Tooltip Helpers
// ============================================================

const tooltipEl = document.getElementById("tooltip");

function showTooltip(e, html) {
  tooltipEl.innerHTML = html;
  tooltipEl.style.left = `${e.clientX}px`;
  tooltipEl.style.top = `${e.clientY}px`;
  tooltipEl.classList.add("visible");
}

function hideTooltip() {
  tooltipEl.classList.remove("visible");
}

// ============================================================
// Render Classifier Grouped Bar Chart (Pure SVG)
// ============================================================

function renderClassifierChart() {
  const ds = currentDataset();
  const metric = state.metric;
  const setups = [...new Set(ds.models.map((r) => r.Setup))];
  const models =
    state.modelFilter === "ALL"
      ? [...new Set(ds.models.map((r) => r.Model))]
      : [state.modelFilter];

  const W = 880;
  const H = 356;
  const pad = { top: 34, right: 24, bottom: 56, left: 52 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const groupW = plotW / Math.max(setups.length, 1);
  const innerPad = Math.min(28, groupW * 0.18);
  const availW = groupW - innerPad * 2;
  const barGap = models.length > 1 ? 7 : 0;
  const barW = Math.min(48, (availW - barGap * (models.length - 1)) / models.length);
  const totalGroupBarsW = barW * models.length + barGap * (models.length - 1);

  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(
    METRIC_LABELS[metric] || metric
  )} comparison bar chart">`;

  // Horizontal grid lines + Y labels
  ticks.forEach((t) => {
    const y = pad.top + plotH * (1 - t);
    svg += `
      <line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}"
        stroke="${t === 0 ? "#9ca3af" : "#e5e7eb"}" stroke-width="1" ${
      t === 0 ? "" : 'stroke-dasharray="3 3"'
    } />
      <text x="${pad.left - 10}" y="${y + 4}" text-anchor="end"
        font-family="JetBrains Mono, monospace" font-size="11" fill="#6b7280">${t.toFixed(1)}</text>
    `;
  });

  // Grouped bars
  setups.forEach((setup, si) => {
    const gx = pad.left + si * groupW + (groupW - totalGroupBarsW) / 2;

    models.forEach((model, mi) => {
      const row = ds.models.find((r) => r.Setup === setup && r.Model === model);
      if (!row) return;
      const val = Number(row[metric]);
      const safeVal = Number.isFinite(val) ? Math.max(0, Math.min(1, val)) : 0;
      const bh = safeVal * plotH;
      const x = gx + mi * (barW + barGap);
      const y = pad.top + plotH - bh;
      const color = MODEL_COLORS[model] || "#334155";

      svg += `
        <g class="chart-bar-group" style="cursor:pointer"
          data-setup="${escapeHtml(setup)}"
          data-model="${escapeHtml(model)}"
          data-rows="${row.Train_Rows}"
          data-f1="${fmt(row.Macro_F1)}"
          data-acc="${fmt(row.Accuracy)}"
          data-auc="${fmt(row.ROC_AUC)}"
          data-prec="${fmt(row.Macro_Precision)}"
          data-rec="${fmt(row.Macro_Recall)}">
          <rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="4" fill="${color}" />
          ${
            models.length === 1 || barW >= 28
              ? `<text x="${x + barW / 2}" y="${y - 7}"
                  text-anchor="middle" font-family="JetBrains Mono, monospace"
                  font-size="10.5" font-weight="600" fill="#374151">${safeVal.toFixed(2)}</text>`
              : ""
          }
        </g>
      `;
    });

    // X label
    const cx = pad.left + si * groupW + groupW / 2;
    svg += `
      <text x="${cx}" y="${H - 22}" text-anchor="middle"
        font-family="Plus Jakarta Sans, sans-serif" font-size="12" font-weight="600" fill="#374151">
        ${escapeHtml(setup)}
      </text>
    `;
  });

  svg += `</svg>`;
  const container = document.getElementById("classifier-chart");
  container.innerHTML = svg;

  // Bind hover tooltips
  container.querySelectorAll(".chart-bar-group").forEach((g) => {
    const rect = g.querySelector("rect");
    g.addEventListener("mouseenter", (e) => {
      rect.setAttribute("opacity", "0.84");
      showTooltip(
        e,
        `<strong>${escapeHtml(g.dataset.setup)}</strong><br/>` +
          `${escapeHtml(g.dataset.model)} (n=${Number(g.dataset.rows).toLocaleString()})<br/>` +
          `<span class="mono">F1 ${g.dataset.f1} · Acc ${g.dataset.acc}</span><br/>` +
          `<span class="mono">AUC ${g.dataset.auc} · P ${g.dataset.prec} · R ${g.dataset.rec}</span>`
      );
    });
    g.addEventListener("mousemove", (e) => {
      tooltipEl.style.left = `${e.clientX}px`;
      tooltipEl.style.top = `${e.clientY}px`;
    });
    g.addEventListener("mouseleave", () => {
      rect.setAttribute("opacity", "1");
      hideTooltip();
    });
  });

  document.getElementById("classifier-insight").innerHTML = ds.insight;
}

// ============================================================
// Render Quality Comparison Bars & Fidelity vs Privacy Scatter
// ============================================================

function renderQualitySection() {
  const ds = currentDataset();
  const ctgan = ds.quality.find((q) => q.Generator === "CTGAN");
  const tvae = ds.quality.find((q) => q.Generator === "TVAE");
  if (!ctgan || !tvae) return;

  const specs = [
    {
      label: "SDV Quality Score (SDMetrics)",
      dir: "higher = better",
      c: ctgan.SDV_Quality,
      t: tvae.SDV_Quality,
      max: 1.0,
    },
    {
      label: "Correlation Similarity",
      dir: "higher = better",
      c: ctgan.Corr_Sim,
      t: tvae.Corr_Sim,
      max: 1.0,
    },
    {
      label: "Mean KS Statistic",
      dir: "lower = closer match",
      c: ctgan.Mean_KS,
      t: tvae.Mean_KS,
      max: Math.max(ctgan.Mean_KS, tvae.Mean_KS, 0.35) * 1.15,
    },
    {
      label: "Mean JS Divergence",
      dir: "lower = closer match",
      c: ctgan.Mean_JS,
      t: tvae.Mean_JS,
      max: Math.max(ctgan.Mean_JS, tvae.Mean_JS, 0.05) * 1.2,
    },
    {
      label: "Min Nearest-Neighbor Distance",
      dir: "higher = more private / novel",
      c: ctgan.Min_NN_Dist,
      t: tvae.Min_NN_Dist,
      max: Math.max(ctgan.Min_NN_Dist, tvae.Min_NN_Dist, 1.0) * 1.15,
    },
  ];

  document.getElementById("quality-bars").innerHTML = specs
    .map((m) => {
      const cw = Math.max(3, Math.min(100, (m.c / m.max) * 100));
      const tw = Math.max(3, Math.min(100, (m.t / m.max) * 100));
      return `
        <div class="metric-row">
          <div class="metric-row-head">
            <span class="metric-name">${escapeHtml(m.label)}</span>
            <span class="metric-dir">${escapeHtml(m.dir)}</span>
          </div>
          <div class="dual-bar">
            <div class="bar-line">
              <span class="bar-tag ctgan">CTGAN</span>
              <div class="bar-track"><div class="bar-fill ctgan" style="width:${cw.toFixed(1)}%"></div></div>
              <span class="bar-num">${fmt(m.c, 4)}</span>
            </div>
            <div class="bar-line">
              <span class="bar-tag tvae">TVAE</span>
              <div class="bar-track"><div class="bar-fill tvae" style="width:${tw.toFixed(1)}%"></div></div>
              <span class="bar-num">${fmt(m.t, 4)}</span>
            </div>
          </div>
        </div>
      `;
    })
    .join("");

  // Fidelity (SDV Quality) vs Privacy (Min NN Dist) scatter comparing BOTH runs
  const W = 440;
  const H = 265;
  const pad = { top: 20, right: 24, bottom: 44, left: 52 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const xMin = 0.65;
  const xMax = 0.90;
  const yMin = 0;
  const yMax = 1.15;

  const sx = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;
  const sy = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="min-width:0" role="img" aria-label="Fidelity vs Privacy scatter plot">`;

  // Shaded ideal quadrant label
  svg += `
    <rect x="${sx(0.775)}" y="${pad.top}" width="${W - pad.right - sx(0.775)}" height="${sy(0.55) - pad.top}"
      fill="#f0fdfa" opacity="0.65" />
    <text x="${W - pad.right - 8}" y="${pad.top + 14}" text-anchor="end"
      font-size="10" font-weight="600" fill="#0f766e">High fidelity + high distance</text>
  `;

  // Grid & axes
  [0.65, 0.70, 0.75, 0.80, 0.85, 0.90].forEach((xt) => {
    const x = sx(xt);
    svg += `
      <line x1="${x}" y1="${pad.top}" x2="${x}" y2="${H - pad.bottom}" stroke="#e5e7eb" stroke-dasharray="3 3" />
      <text x="${x}" y="${H - pad.bottom + 16}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" fill="#6b7280">${xt.toFixed(2)}</text>
    `;
  });
  [0.0, 0.25, 0.5, 0.75, 1.0].forEach((yt) => {
    const y = sy(yt);
    svg += `
      <line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="${yt === 0 ? "#9ca3af" : "#e5e7eb"}" ${yt === 0 ? "" : 'stroke-dasharray="3 3"'} />
      <text x="${pad.left - 8}" y="${y + 3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" fill="#6b7280">${yt.toFixed(2)}</text>
    `;
  });

  // Reference ghost points for the other dataset so user can compare evolution
  const otherKey = state.datasetKey === "bodmas" ? "demo" : "bodmas";
  const otherLabel = otherKey === "bodmas" ? "BODMAS" : "Demo";
  const curLabel = state.datasetKey === "bodmas" ? "BODMAS" : "Demo";

  const drawPoint = (q, label, isCurrent) => {
    const cx = sx(Math.max(xMin, Math.min(xMax, q.SDV_Quality)));
    const cy = sy(Math.max(yMin, Math.min(yMax, q.Min_NN_Dist)));
    const color = q.Generator === "CTGAN" ? "#1d4ed8" : "#0f766e";
    const r = isCurrent ? 9 : 6;
    let labelY = cy - 13;
    if (q.Generator === "CTGAN") {
      labelY = label === "Demo" ? cy - 13 : cy + 21;
    } else {
      labelY = label === "Demo" ? cy - 13 : cy + 21;
    }
    return `
      <g class="scatter-pt" style="cursor:pointer"
        data-title="${escapeHtml(q.Generator)} (${escapeHtml(label)})"
        data-info="SDV ${fmt(q.SDV_Quality)} · Min NN ${fmt(q.Min_NN_Dist)} · Mean NN ${fmt(q.Mean_NN_Dist)} · Dups ${q.Exact_Duplicates}">
        <circle cx="${cx}" cy="${cy}" r="${r}" fill="${isCurrent ? color : "#fff"}"
          stroke="${color}" stroke-width="${isCurrent ? 2 : 1.75}" opacity="${isCurrent ? 1 : 0.65}" />
        <text x="${cx}" y="${labelY}" text-anchor="middle"
          font-family="Plus Jakarta Sans, sans-serif" font-size="${isCurrent ? 11 : 10}"
          font-weight="${isCurrent ? 700 : 500}" fill="${isCurrent ? color : "#6b7280"}">
          ${escapeHtml(q.Generator)} (${escapeHtml(label)})
        </text>
      </g>
    `;
  };

  if (!state.customQuality) {
    DEFAULT_DATA[otherKey].quality.forEach((q) => {
      svg += drawPoint(q, otherLabel, false);
    });
  }
  ds.quality.forEach((q) => {
    svg += drawPoint(q, curLabel, true);
  });

  // Axis titles
  svg += `
    <text x="${pad.left + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#374151">
      SDV Quality Score (Fidelity ->)
    </text>
    <text x="15" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#374151"
      transform="rotate(-90 15 ${pad.top + plotH / 2})">
      Min NN Dist (Privacy ->)
    </text>
  `;
  svg += `</svg>`;

  const scatterWrap = document.getElementById("tradeoff-scatter");
  scatterWrap.innerHTML = svg;
  scatterWrap.querySelectorAll(".scatter-pt").forEach((pt) => {
    pt.addEventListener("mouseenter", (e) => {
      showTooltip(e, `<strong>${escapeHtml(pt.dataset.title)}</strong><br/><span class="mono">${escapeHtml(pt.dataset.info)}</span>`);
    });
    pt.addEventListener("mousemove", (e) => {
      tooltipEl.style.left = `${e.clientX}px`;
      tooltipEl.style.top = `${e.clientY}px`;
    });
    pt.addEventListener("mouseleave", hideTooltip);
  });

  const ratio = tvae.Min_NN_Dist > 0 ? (ctgan.Min_NN_Dist / tvae.Min_NN_Dist).toFixed(1) : "—";
  document.getElementById("scatter-caption").innerHTML =
    `Hollow markers show the comparison run for reference. On <strong>${escapeHtml(curLabel)}</strong>, ` +
    `<strong>TVAE</strong> leads fidelity (${fmt(tvae.SDV_Quality)} vs ${fmt(ctgan.SDV_Quality)}), while ` +
    `<strong>CTGAN</strong> sits <strong>${ratio}x farther</strong> from real training rows (${fmt(ctgan.Min_NN_Dist)} vs ${fmt(tvae.Min_NN_Dist)}).`;
}

// ============================================================
// Render Sortable Results Table
// ============================================================

function setupDotClass(setup) {
  const s = setup.toLowerCase();
  if (s.includes("ctgan")) return "ctgan";
  if (s.includes("tvae")) return "tvae";
  return "real";
}

function renderTable() {
  const ds = currentDataset();
  const rows = [...ds.models];
  const col = state.sortCol;
  const dir = state.sortDir === "asc" ? 1 : -1;

  rows.sort((a, b) => {
    const va = a[col];
    const vb = b[col];
    if (typeof va === "number" && typeof vb === "number") return (va - vb) * dir;
    return String(va).localeCompare(String(vb)) * dir;
  });

  const numCols = ["Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "ROC_AUC"];
  const maxByCol = {};
  numCols.forEach((c) => {
    maxByCol[c] = Math.max(...rows.map((r) => Number(r[c]) || -1));
  });

  document.getElementById("results-tbody").innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td>
          <span class="setup-label">
            <span class="dot ${setupDotClass(r.Setup)}"></span>
            ${escapeHtml(r.Setup)}
          </span>
        </td>
        <td class="num">${Number(r.Train_Rows).toLocaleString()}</td>
        <td>${escapeHtml(r.Model)}</td>
        ${numCols
          .map((c) => {
            const val = Number(r[c]);
            const isBest = Number.isFinite(val) && Math.abs(val - maxByCol[c]) < 1e-6;
            return `<td class="num ${isBest ? "best-val" : ""}">${fmt(val)}</td>`;
          })
          .join("")}
      </tr>`
    )
    .join("");

  document.getElementById("table-count").textContent =
    `Showing ${rows.length} experimental runs · ${ds.name}`;

  document.querySelectorAll("#results-table th").forEach((th) => {
    const base = th.textContent.replace(/[ ▲▼]+$/, "");
    th.textContent = th.dataset.col === col ? `${base} ${dir === 1 ? "▲" : "▼"}` : base;
  });
}

// ============================================================
// Lightweight CSV Parser & Local File Loader
// ============================================================

function parseCSV(text) {
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map((h) => h.trim());
  return lines.slice(1).map((line) => {
    const vals = line.split(",").map((v) => v.trim());
    const obj = {};
    headers.forEach((h, i) => {
      const raw = vals[i] ?? "";
      const num = Number(raw);
      obj[h] = raw !== "" && !Number.isNaN(num) ? num : raw;
    });
    return obj;
  });
}

function handleModelCsv(file) {
  const reader = new FileReader();
  reader.onload = () => {
    const parsed = parseCSV(String(reader.result));
    const valid = parsed.filter((r) => r.Setup && r.Model && r.Macro_F1 !== undefined);
    if (!valid.length) {
      showStatus("Could not parse model_comparison.csv — expected Setup, Model, Macro_F1 columns.", true);
      return;
    }
    state.customModels = valid;
    state.customName = `Custom CSV (${file.name})`;
    showStatus(`Loaded ${valid.length} rows from ${file.name}.`);
    renderAll();
  };
  reader.readAsText(file);
}

function handleQualityCsv(file) {
  const reader = new FileReader();
  reader.onload = () => {
    const parsed = parseCSV(String(reader.result));
    if (!parsed.length) {
      showStatus("Could not parse quality_summary.csv.", true);
      return;
    }
    const mapped = parsed.map((r) => ({
      Generator: r.Generator,
      SDV_Quality: Number(r["SDV_Quality_Score (up)"] ?? r.SDV_Quality ?? 0),
      Mean_KS: Number(r["Mean_KS_Stat (down)"] ?? r.Mean_KS ?? 0),
      Mean_JS: Number(r["Mean_JS_Divergence (down)"] ?? r.Mean_JS ?? 0),
      Corr_Sim: Number(r["Correlation_Similarity (up)"] ?? r.Corr_Sim ?? 0),
      Exact_Duplicates: Number(r["Exact_Duplicates (down)"] ?? r.Exact_Duplicates ?? 0),
      Min_NN_Dist: Number(r["Min_NN_Dist (up)"] ?? r.Min_NN_Dist ?? 0),
      Mean_NN_Dist: Number(r.Mean_NN_Dist ?? 0),
    }));
    state.customQuality = mapped;
    showStatus(`Loaded quality metrics from ${file.name}.`);
    renderAll();
  };
  reader.readAsText(file);
}

function showStatus(msg, isErr = false) {
  const el = document.getElementById("upload-status");
  el.textContent = msg;
  el.style.color = isErr ? "#b91c1c" : "var(--tvae)";
  el.classList.remove("hidden");
}

// ============================================================
// Export & Viva Summary Actions
// ============================================================

function downloadCurrentCsv() {
  const ds = currentDataset();
  const cols = ["Setup", "Train_Rows", "Model", "Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "ROC_AUC"];
  const csv = [
    cols.join(","),
    ...ds.models.map((r) => cols.map((c) => r[c] ?? "").join(",")),
  ].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `synthmal_${state.datasetKey}_results.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

function copyVivaSummary() {
  const ds = currentDataset();
  const best = [...ds.models].sort((a, b) => b.Macro_F1 - a.Macro_F1)[0];
  const ctgan = ds.quality.find((q) => q.Generator === "CTGAN");
  const tvae = ds.quality.find((q) => q.Generator === "TVAE");
  const bestTstr = [...ds.models.filter((r) => r.Setup.includes("TSTR"))].sort((a, b) => b.Macro_F1 - a.Macro_F1)[0];
  const text =
    `SynthMal Summary (${ds.name})\n` +
    `- Best Macro F1: ${fmt(best.Macro_F1)} (${best.Model}, ${best.Setup})\n` +
    `- Best TSTR Macro F1: ${fmt(bestTstr.Macro_F1)} (${bestTstr.Setup}, ${bestTstr.Model})\n` +
    `- SDV Quality: TVAE ${fmt(tvae.SDV_Quality)} vs CTGAN ${fmt(ctgan.SDV_Quality)}\n` +
    `- Min NN Distance (Privacy): CTGAN ${fmt(ctgan.Min_NN_Dist)} vs TVAE ${fmt(tvae.Min_NN_Dist)}\n` +
    `- Exact Duplicates: CTGAN ${ctgan.Exact_Duplicates}, TVAE ${tvae.Exact_Duplicates}`;

  navigator.clipboard?.writeText(text).then(() => {
    const btn = document.getElementById("btn-copy-summary");
    const prev = btn.textContent;
    btn.textContent = "Copied!";
    setTimeout(() => (btn.textContent = prev), 1400);
  });
}

// ============================================================
// Render All & Wire Event Listeners
// ============================================================

function renderAll() {
  renderHeroAndKPIs();
  renderPipeline();
  renderClassifierChart();
  renderQualitySection();
  renderTable();
}

document.querySelectorAll("[data-dataset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.datasetKey = btn.dataset.dataset;
    state.customModels = null;
    state.customQuality = null;
    state.customName = null;
    document.querySelectorAll("[data-dataset]").forEach((b) => b.classList.toggle("active", b === btn));
    document.getElementById("upload-status").classList.add("hidden");
    renderAll();
  });
});

document.querySelectorAll("#metric-selector .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.metric = btn.dataset.metric;
    document.querySelectorAll("#metric-selector .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    renderClassifierChart();
  });
});

document.querySelectorAll("#model-filter .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.modelFilter = btn.dataset.model;
    document.querySelectorAll("#model-filter .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    renderClassifierChart();
  });
});

document.querySelectorAll("#results-table th").forEach((th) => {
  th.addEventListener("click", () => {
    const col = th.dataset.col;
    if (state.sortCol === col) {
      state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
    } else {
      state.sortCol = col;
      state.sortDir = col === "Setup" || col === "Model" ? "asc" : "desc";
    }
    renderTable();
  });
});

document.getElementById("btn-toggle-upload").addEventListener("click", () => {
  document.getElementById("upload-panel").classList.toggle("hidden");
});

document.getElementById("btn-reset-data").addEventListener("click", () => {
  state.customModels = null;
  state.customQuality = null;
  state.customName = null;
  document.getElementById("file-model-csv").value = "";
  document.getElementById("file-quality-csv").value = "";
  document.getElementById("upload-status").classList.add("hidden");
  renderAll();
});

document.getElementById("file-model-csv").addEventListener("change", (e) => {
  if (e.target.files?.[0]) handleModelCsv(e.target.files[0]);
});
document.getElementById("file-quality-csv").addEventListener("change", (e) => {
  if (e.target.files?.[0]) handleQualityCsv(e.target.files[0]);
});

document.getElementById("btn-export-csv").addEventListener("click", downloadCurrentCsv);
document.getElementById("btn-copy-summary").addEventListener("click", copyVivaSummary);
document.getElementById("btn-print").addEventListener("click", () => window.print());

renderAll();
