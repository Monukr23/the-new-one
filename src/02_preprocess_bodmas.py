import gc
import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

print("=" * 55)
print("STAGE 2 (BODMAS): SAMPLE 2,500 ROWS, SPLIT & SELECT")
print("=" * 55)

# =========================================================
# CONFIGURATION — adjust here as needed
# =========================================================
NPZ_PATH = "data/raw/bodmas.npz"
META_PATH = "data/raw/bodmas_metadata.csv"
SEVERITY_MAP_PATH = "data/raw/severity_mapping.csv"

# Choose target task:
#   "binary"   -> 0=Benign, 1=Malware (ground-truth BODMAS labels, recommended first)
#   "family"   -> Top-N malware families (ground-truth BODMAS labels)
#   "severity" -> 0=Low..3=Critical using YOUR documented SEVERITY_MAP_PATH
TASK = "binary"
TOP_N_FAMILIES = 5          # Used only when TASK == "family"

# Split strategy on the 2,500-row sample:
#   "stratified" -> random stratified 70/15/15 split
#   "temporal"   -> chronological 70/15/15 split (studies concept drift)
SPLIT_MODE = "stratified"

# Sample size & split ratios (70% train / 15% val / 15% test)
TOTAL_SAMPLES = 2500        # Exactly 2,500 rows taken from BODMAS -> 1,750 / 375 / 375
TOP_K_FEATURES = 30         # Select top 30 of 2,381 features (train split only!)
RANDOM_STATE = 42
# =========================================================

os.makedirs("data/processed", exist_ok=True)

if not (os.path.exists(NPZ_PATH) and os.path.exists(META_PATH)):
    print("ERROR: Place bodmas.npz and bodmas_metadata.csv in data/raw/ first.")
    sys.exit(1)

# 1. Load BODMAS labels & metadata first (keep RAM usage low)
print(f"\n1. Loading BODMAS metadata (TASK='{TASK}', SPLIT_MODE='{SPLIT_MODE}')...")
data = np.load(NPZ_PATH)
y_all = data["y"].astype(np.int64)
meta = pd.read_csv(META_PATH)

if len(meta) != len(y_all):
    raise ValueError(f"Row mismatch between metadata ({len(meta)}) and labels ({len(y_all)}).")

family_col = next((c for c in ("family", "malware_family", "Family") if c in meta.columns), None)

# 2. Filter candidate row indices & build labels based on TASK
label_mapping = {}

if TASK == "binary":
    keep_idx = np.where(np.isin(y_all, [0, 1]))[0]
    y_cand = y_all[keep_idx]
    label_mapping = {"0": "Benign", "1": "Malware"}

elif TASK == "family":
    if family_col is None:
        raise ValueError(f"Could not find family column in {META_PATH}. Columns: {list(meta.columns)}")
    fam_series = meta[family_col].fillna("").astype(str).str.strip()
    mal_mask = (y_all == 1) & (fam_series != "")
    top_families = fam_series[mal_mask].value_counts().head(TOP_N_FAMILIES).index.tolist()
    keep_idx = np.where(mal_mask & fam_series.isin(top_families))[0]
    fam_to_id = {name: idx for idx, name in enumerate(top_families)}
    y_cand = fam_series.iloc[keep_idx].map(fam_to_id).astype(np.int64).to_numpy()
    label_mapping = {str(idx): name for name, idx in fam_to_id.items()}

elif TASK == "severity":
    if family_col is None:
        raise ValueError(f"Could not find family column in {META_PATH}.")
    if not os.path.exists(SEVERITY_MAP_PATH):
        print(f"\nERROR: TASK='severity' requires a documented mapping file: {SEVERITY_MAP_PATH}")
        print("Create a CSV with columns: family,severity,justification")
        print("where severity is 0 (Low), 1 (Medium), 2 (High), or 3 (Critical).")
        print("BODMAS does not include native severity labels, so do not assign them randomly.")
        sys.exit(1)
    sev_map_df = pd.read_csv(SEVERITY_MAP_PATH)
    required_cols = {"family", "severity"}
    if not required_cols.issubset(set(sev_map_df.columns)):
        raise ValueError(f"{SEVERITY_MAP_PATH} must contain columns: {sorted(required_cols)}")
    fam_to_sev = dict(zip(sev_map_df["family"].astype(str).str.strip(), sev_map_df["severity"].astype(int)))
    fam_series = meta[family_col].fillna("").astype(str).str.strip()
    keep_idx = np.where((y_all == 1) & fam_series.isin(fam_to_sev.keys()))[0]
    y_cand = fam_series.iloc[keep_idx].map(fam_to_sev).astype(np.int64).to_numpy()
    label_mapping = {"0": "Low", "1": "Medium", "2": "High", "3": "Critical"}

else:
    raise ValueError(f"Unknown TASK='{TASK}'. Choose 'binary', 'family', or 'severity'.")

print(f"   Eligible rows in BODMAS: {len(keep_idx):,} | classes={label_mapping}")

# 3. Sample ONLY TOTAL_SAMPLES (2,500) rows FIRST (preserving class balance)
if len(keep_idx) > TOTAL_SAMPLES:
    sample_pos, _ = train_test_split(
        np.arange(len(keep_idx)),
        train_size=TOTAL_SAMPLES,
        stratify=y_cand,
        random_state=RANDOM_STATE,
    )
    if SPLIT_MODE == "temporal":
        sample_pos = np.sort(sample_pos)  # Keep chronological order
    selected_idx = keep_idx[sample_pos]
    y_sub = y_cand[sample_pos]
else:
    selected_idx = keep_idx
    y_sub = y_cand

# Load feature vectors ONLY for the 2,500 selected rows, then free full archive
X_sub = data["X"][selected_idx].astype(np.float32)
del data
gc.collect()

print(f"2. Sampled dataset: X={X_sub.shape}, y={y_sub.shape}")
unique_vals, counts = np.unique(y_sub, return_counts=True)
print("   Sample class counts:", {int(u): int(c) for u, c in zip(unique_vals, counts)})

# 4. Replace Inf with NaN (imputed using TRAIN medians only after splitting)
X_sub[~np.isfinite(X_sub)] = np.nan

# 5. Split the 2,500 rows into 70% Train / 15% Val / 15% Test
pos = np.arange(len(y_sub))
if SPLIT_MODE == "temporal":
    n = len(pos)
    n_train = int(round(n * 0.70))
    n_val = int(round(n * 0.15))
    train_pos = pos[:n_train]
    val_pos = pos[n_train : n_train + n_val]
    test_pos = pos[n_train + n_val :]
else:
    train_pos, temp_pos = train_test_split(
        pos,
        test_size=0.30,
        stratify=y_sub,
        random_state=RANDOM_STATE,
    )
    val_pos, test_pos = train_test_split(
        temp_pos,
        test_size=0.50,
        stratify=y_sub[temp_pos],
        random_state=RANDOM_STATE,
    )

X_train, y_train = X_sub[train_pos], y_sub[train_pos]
X_val, y_val = X_sub[val_pos], y_sub[val_pos]
X_test, y_test = X_sub[test_pos], y_sub[test_pos]

print("\n3. Split sizes (70% / 15% / 15% of the 2,500-row sample):")
print(f"   Train: {X_train.shape}")
print(f"   Val:   {X_val.shape}")
print(f"   Test:  {X_test.shape}")

# 6. Impute missing values using TRAIN medians only
if np.isnan(X_train).any() or np.isnan(X_val).any() or np.isnan(X_test).any():
    col_medians = np.nanmedian(X_train, axis=0)
    col_medians = np.where(np.isnan(col_medians), 0.0, col_medians)
    for arr in (X_train, X_val, X_test):
        nan_rows, nan_cols = np.where(np.isnan(arr))
        if len(nan_rows) > 0:
            arr[nan_rows, nan_cols] = col_medians[nan_cols]
    print("4. Imputed NaN/Inf values using train-split medians.")
else:
    print("4. No NaN/Inf values found.")

# 7. Drop constant (zero-variance) columns using TRAIN split only
variances = np.var(X_train, axis=0)
non_const_idx = np.where(variances > 1e-12)[0]
print(f"5. Non-constant features kept (from {X_train.shape[1]}): {len(non_const_idx)}")

X_train_nc = X_train[:, non_const_idx]
X_val_nc = X_val[:, non_const_idx]
X_test_nc = X_test[:, non_const_idx]

# 8. Select TOP_K_FEATURES using RandomForest importance on TRAIN split only
k = min(TOP_K_FEATURES, X_train_nc.shape[1])
print(f"6. Selecting top {k} features via RandomForest importance (train only)...")
selector_rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=16,
    n_jobs=-1,
    random_state=RANDOM_STATE,
)
selector_rf.fit(X_train_nc, y_train)
top_local = np.argsort(selector_rf.feature_importances_)[::-1][:k]
selected_orig_idx = non_const_idx[top_local]
col_names = [f"f{int(i)}" for i in selected_orig_idx]


def build_df(X_mat: np.ndarray, y_vec: np.ndarray) -> pd.DataFrame:
    out = pd.DataFrame(X_mat[:, top_local], columns=col_names)
    out["label"] = y_vec.astype(int)
    return out


train_df = build_df(X_train_nc, y_train)
val_df = build_df(X_val_nc, y_val)
test_df = build_df(X_test_nc, y_test)

# 9. Save processed splits & metadata
train_df.to_csv("data/processed/train_real.csv", index=False)
val_df.to_csv("data/processed/val_real.csv", index=False)
test_df.to_csv("data/processed/test_real.csv", index=False)

meta_info = {
    "dataset": "BODMAS",
    "task": TASK,
    "split_mode": SPLIT_MODE,
    "total_samples": int(len(y_sub)),
    "target_col": "label",
    "label_mapping": label_mapping,
    "selected_feature_indices": [int(i) for i in selected_orig_idx],
    "selected_feature_names": col_names,
    "train_rows": int(len(train_df)),
    "val_rows": int(len(val_df)),
    "test_rows": int(len(test_df)),
}
with open("data/processed/dataset_info.json", "w", encoding="utf-8") as f:
    json.dump(meta_info, f, indent=2)

print("\n7. Saved files to data/processed/:")
print(f"   - train_real.csv    {train_df.shape} | counts={train_df['label'].value_counts().sort_index().to_dict()}")
print(f"   - val_real.csv      {val_df.shape} | counts={val_df['label'].value_counts().sort_index().to_dict()}")
print(f"   - test_real.csv     {test_df.shape} | counts={test_df['label'].value_counts().sort_index().to_dict()}")
print("   - dataset_info.json")
print("\nSTAGE 2 (BODMAS) COMPLETED!")
print("Next: python src/03_train_ctgan.py")
