import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

print("=" * 55)
print("STAGE 2 (BODMAS): PREPROCESS, SELECT FEATURES & SPLIT")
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

# Split strategy:
#   "stratified" -> random stratified 70/15/15 split
#   "temporal"   -> chronological 70/15/15 split (studies concept drift)
SPLIT_MODE = "stratified"

# 2,500 total real samples (70% train / 15% val / 15% test)
TOP_K_FEATURES = 30         # Select top 30 of 2,381 features (train split only!)
MAX_TRAIN_ROWS = 1750       # 70% training rows (fed to CTGAN/TVAE & classifiers)
MAX_VAL_ROWS = 375          # 15% validation rows
MAX_TEST_ROWS = 375         # 15% untouched test rows
RANDOM_STATE = 42
# =========================================================

os.makedirs("data/processed", exist_ok=True)

if not (os.path.exists(NPZ_PATH) and os.path.exists(META_PATH)):
    print("ERROR: Place bodmas.npz and bodmas_metadata.csv in data/raw/ first.")
    sys.exit(1)

# 1. Load BODMAS feature vectors & metadata (aligned row-by-row)
print(f"\n1. Loading BODMAS (TASK='{TASK}', SPLIT_MODE='{SPLIT_MODE}')...")
data = np.load(NPZ_PATH)
X = data["X"].astype(np.float32)
y_bin = data["y"].astype(np.int64)
meta = pd.read_csv(META_PATH)

if len(meta) != len(y_bin):
    raise ValueError(f"Row mismatch between metadata ({len(meta)}) and labels ({len(y_bin)}).")

# Detect family column name
family_col = next((c for c in ("family", "malware_family", "Family") if c in meta.columns), None)

# 2. Construct labels + filter rows based on chosen TASK
label_mapping = {}

if TASK == "binary":
    keep_mask = np.isin(y_bin, [0, 1])
    X = X[keep_mask]
    y = y_bin[keep_mask]
    meta = meta.loc[keep_mask].reset_index(drop=True)
    label_mapping = {"0": "Benign", "1": "Malware"}

elif TASK == "family":
    if family_col is None:
        raise ValueError(f"Could not find family column in {META_PATH}. Columns: {list(meta.columns)}")
    fam_series = meta[family_col].fillna("").astype(str).str.strip()
    mal_mask = (y_bin == 1) & (fam_series != "")
    top_families = fam_series[mal_mask].value_counts().head(TOP_N_FAMILIES).index.tolist()
    keep_mask = mal_mask & fam_series.isin(top_families)
    X = X[keep_mask]
    kept_fam = fam_series[keep_mask].reset_index(drop=True)
    fam_to_id = {name: idx for idx, name in enumerate(top_families)}
    y = kept_fam.map(fam_to_id).astype(np.int64).to_numpy()
    meta = meta.loc[keep_mask].reset_index(drop=True)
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
    keep_mask = (y_bin == 1) & fam_series.isin(fam_to_sev.keys())
    X = X[keep_mask]
    y = fam_series[keep_mask].map(fam_to_sev).astype(np.int64).to_numpy()
    meta = meta.loc[keep_mask].reset_index(drop=True)
    label_mapping = {"0": "Low", "1": "Medium", "2": "High", "3": "Critical"}

else:
    raise ValueError(f"Unknown TASK='{TASK}'. Choose 'binary', 'family', or 'severity'.")

print(f"   Filtered dataset: X={X.shape}, classes={label_mapping}")

# 3. Clean Inf values before splitting (replace with NaN; impute using TRAIN medians only)
X[~np.isfinite(X)] = np.nan

# 4. Split indices FIRST (strictly before feature selection, imputation, or CTGAN!)
indices = np.arange(len(y))
if SPLIT_MODE == "temporal":
    # Official BODMAS is sorted ascending by timestamp; assert/use order directly
    n = len(indices)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]
else:
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=y[temp_idx],
        random_state=RANDOM_STATE,
    )


def cap_stratified(idx_arr: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    if max_rows is None or len(idx_arr) <= max_rows:
        return idx_arr
    kept, _ = train_test_split(
        idx_arr,
        train_size=max_rows,
        stratify=y[idx_arr],
        random_state=seed,
    )
    return kept


train_idx = cap_stratified(train_idx, MAX_TRAIN_ROWS, RANDOM_STATE)
val_idx = cap_stratified(val_idx, MAX_VAL_ROWS, RANDOM_STATE + 1)
test_idx = cap_stratified(test_idx, MAX_TEST_ROWS, RANDOM_STATE + 2)

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]

print(f"\n2. Split sizes (before feature selection, zero leakage):")
print(f"   Train: {X_train.shape}")
print(f"   Val:   {X_val.shape}")
print(f"   Test:  {X_test.shape}")

# 5. Impute missing values using TRAIN medians only
if np.isnan(X_train).any() or np.isnan(X_val).any() or np.isnan(X_test).any():
    col_medians = np.nanmedian(X_train, axis=0)
    col_medians = np.where(np.isnan(col_medians), 0.0, col_medians)
    for arr in (X_train, X_val, X_test):
        nan_rows, nan_cols = np.where(np.isnan(arr))
        if len(nan_rows) > 0:
            arr[nan_rows, nan_cols] = col_medians[nan_cols]
    print("3. Imputed NaN/Inf values using train-split medians.")
else:
    print("3. No NaN/Inf values found.")

# 6. Drop constant (zero-variance) columns using TRAIN split only
variances = np.var(X_train, axis=0)
non_const_idx = np.where(variances > 1e-12)[0]
print(f"4. Non-constant features kept (from {X_train.shape[1]}): {len(non_const_idx)}")

X_train_nc = X_train[:, non_const_idx]
X_val_nc = X_val[:, non_const_idx]
X_test_nc = X_test[:, non_const_idx]

# 7. Select TOP_K_FEATURES using RandomForest importance on TRAIN split only
k = min(TOP_K_FEATURES, X_train_nc.shape[1])
print(f"5. Selecting top {k} features via RandomForest importance (train only)...")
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

# 8. Save processed splits & metadata
train_df.to_csv("data/processed/train_real.csv", index=False)
val_df.to_csv("data/processed/val_real.csv", index=False)
test_df.to_csv("data/processed/test_real.csv", index=False)

meta_info = {
    "dataset": "BODMAS",
    "task": TASK,
    "split_mode": SPLIT_MODE,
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

print("\n6. Saved files to data/processed/:")
print(f"   - train_real.csv    {train_df.shape} | counts={train_df['label'].value_counts().sort_index().to_dict()}")
print(f"   - val_real.csv      {val_df.shape} | counts={val_df['label'].value_counts().sort_index().to_dict()}")
print(f"   - test_real.csv     {test_df.shape} | counts={test_df['label'].value_counts().sort_index().to_dict()}")
print("   - dataset_info.json")
print("\nSTAGE 2 (BODMAS) COMPLETED!")
print("Next: python src/03_train_ctgan.py")
