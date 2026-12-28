import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Saves plots cleanly without blocking the terminal
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from scipy.spatial.distance import jensenshannon
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sdv.metadata import Metadata
from sdv.evaluation import evaluate_quality

print("=" * 55)
print("STAGE 4: SYNTHETIC DATA QUALITY EVALUATION")
print("=" * 55)

os.makedirs("outputs", exist_ok=True)

TABLE_NAME = "malware"

# 1. Load real training data, synthetic datasets, and metadata
real_df = pd.read_csv("data/processed/train_real.csv")
TARGET_COL = "label" if "label" in real_df.columns else "severity"
real_df[TARGET_COL] = real_df[TARGET_COL].astype(str)

ctgan_df = pd.read_csv("data/processed/synthetic_ctgan.csv")
ctgan_df[TARGET_COL] = ctgan_df[TARGET_COL].astype(str)

tvae_df = pd.read_csv("data/processed/synthetic_tvae.csv")
tvae_df[TARGET_COL] = tvae_df[TARGET_COL].astype(str)

metadata = Metadata.load_from_json("models/metadata.json")
num_cols = [c for c in real_df.columns if c != TARGET_COL]

print(f"\n1. Real train shape: {real_df.shape} (target='{TARGET_COL}')")
print(f"   CTGAN shape:      {ctgan_df.shape}")
print(f"   TVAE shape:       {tvae_df.shape}")


def evaluate_generator(name: str, syn_df: pd.DataFrame) -> dict:
    # A. SDMetrics / SDV overall quality score (0 to 1, higher is better)
    report = evaluate_quality(
        real_data={TABLE_NAME: real_df},
        synthetic_data={TABLE_NAME: syn_df},
        metadata=metadata,
        verbose=False,
    )
    sdv_score = float(report.get_score())

    # B. KS Test (lower statistic = closer distribution)
    ks_stats = [float(ks_2samp(real_df[c], syn_df[c]).statistic) for c in num_cols]
    mean_ks = float(np.mean(ks_stats))

    # C. Jensen-Shannon Divergence (0 to 1, lower = closer distribution)
    #    scipy's jensenshannon() returns sqrt(divergence), so we square it.
    js_divs = []
    for c in num_cols:
        lo = float(min(real_df[c].min(), syn_df[c].min()))
        hi = float(max(real_df[c].max(), syn_df[c].max()))
        if hi <= lo:
            js_divs.append(0.0)
            continue
        bins = np.linspace(lo, hi, 21)
        p, _ = np.histogram(real_df[c], bins=bins)
        q, _ = np.histogram(syn_df[c], bins=bins)
        p = (p + 1e-12) / (p.sum() + 1e-12 * len(p))
        q = (q + 1e-12) / (q.sum() + 1e-12 * len(q))
        js_divs.append(float(jensenshannon(p, q) ** 2))
    mean_jsd = float(np.mean(js_divs))

    # D. Correlation similarity (closer to 1 = better preserved relationships)
    corr_real = real_df[num_cols].corr().fillna(0).values
    corr_syn = syn_df[num_cols].corr().fillna(0).values
    corr_mae = float(np.abs(corr_real - corr_syn).mean())
    corr_sim = 1.0 - corr_mae / 2.0

    # E. Duplicate & memorization / privacy check
    real_rows = set(map(tuple, real_df[num_cols].round(6).values))
    syn_rows = list(map(tuple, syn_df[num_cols].round(6).values))
    exact_dups = sum(r in real_rows for r in syn_rows)

    scaler = StandardScaler()
    Xr = scaler.fit_transform(real_df[num_cols])
    Xs = scaler.transform(syn_df[num_cols])
    nn = NearestNeighbors(n_neighbors=1).fit(Xr)
    dists, _ = nn.kneighbors(Xs)

    return {
        "Generator": name,
        "SDV_Quality_Score (up)": round(sdv_score, 4),
        "Mean_KS_Stat (down)": round(mean_ks, 4),
        "Mean_JS_Divergence (down)": round(mean_jsd, 4),
        "Correlation_Similarity (up)": round(corr_sim, 4),
        "Exact_Duplicates (down)": int(exact_dups),
        "Min_NN_Dist (up)": round(float(dists.min()), 4),
        "Mean_NN_Dist": round(float(dists.mean()), 4),
    }


# 2. Evaluate both generators
results = [
    evaluate_generator("CTGAN", ctgan_df),
    evaluate_generator("TVAE", tvae_df),
]
summary_df = pd.DataFrame(results)

print("\n2. Synthetic Data Quality Comparison:")
print(summary_df.to_string(index=False))

summary_df.to_csv("outputs/quality_summary.csv", index=False)
print("\n3. Saved table: outputs/quality_summary.csv")

# 3. Plot feature distributions (first 6 numeric features)
plot_cols = num_cols[:6]
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, col in zip(axes.flat, plot_cols):
    ax.hist(real_df[col], bins=20, density=True, alpha=0.5, label="Real Train")
    ax.hist(ctgan_df[col], bins=20, density=True, alpha=0.5, label="CTGAN")
    ax.hist(tvae_df[col], bins=20, density=True, alpha=0.4, label="TVAE")
    ax.set_title(col)
    ax.legend(fontsize=8)
fig.suptitle("Real vs Synthetic Feature Distributions", fontsize=13)
fig.tight_layout()
fig.savefig("outputs/feature_distributions.png", dpi=150)
plt.close(fig)

# 4. Plot correlation heatmaps (cap at first 20 features for readability)
hm_cols = num_cols[:20]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
im = None
for ax, (title, frame) in zip(
    axes,
    [("Real Train", real_df), ("CTGAN", ctgan_df), ("TVAE", tvae_df)],
):
    im = ax.imshow(frame[hm_cols].corr().fillna(0), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_title(title)
    ax.set_xticks(range(len(hm_cols)))
    ax.set_yticks(range(len(hm_cols)))
    ax.set_xticklabels(hm_cols, rotation=90, fontsize=6)
    ax.set_yticklabels(hm_cols, fontsize=6)
if im is not None:
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
fig.suptitle(f"Feature Correlation Matrices (First {len(hm_cols)} Features)", fontsize=13)
fig.tight_layout()
fig.savefig("outputs/correlation_heatmaps.png", dpi=150)
plt.close(fig)

print("4. Saved plots:")
print("   - outputs/feature_distributions.png")
print("   - outputs/correlation_heatmaps.png")
print("\nSTAGE 4 COMPLETED!")
print("Next: python src/05_train_models.py")
