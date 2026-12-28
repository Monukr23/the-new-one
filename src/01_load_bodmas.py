import os
import sys
import numpy as np
import pandas as pd

print("=" * 55)
print("STAGE 1 (BODMAS): LOAD & INSPECT REAL MALWARE DATASET")
print("=" * 55)

NPZ_PATH = "data/raw/bodmas.npz"
META_PATH = "data/raw/bodmas_metadata.csv"

# 1. Verify downloaded files exist
missing = [p for p in (NPZ_PATH, META_PATH) if not os.path.exists(p)]
if missing:
    print("\nMissing required BODMAS files:")
    for p in missing:
        print(f"  - {p}")
    print("\nDownload instructions:")
    print("  1. Go to https://whyisyoung.github.io/BODMAS/")
    print("  2. Download 'bodmas.npz' (~250 MB) and 'bodmas_metadata.csv' (~12 MB)")
    print("  3. Place both files inside: data/raw/")
    print("  4. Re-run: python src/01_load_bodmas.py")
    sys.exit(1)

# 2. Load feature vectors (X) and labels (y: 0=benign, 1=malware)
print(f"\n1. Loading {NPZ_PATH}...")
data = np.load(NPZ_PATH)
print("   Archive keys:", list(data.keys()))

X = data["X"]
y = data["y"]

print(f"   Feature matrix X: {X.shape}, dtype={X.dtype}")
print(f"   Label vector   y: {y.shape}, dtype={y.dtype}")
print(f"   Benign  (y == 0): {int(np.sum(y == 0)):,}")
print(f"   Malware (y == 1): {int(np.sum(y == 1)):,}")

# 3. Check data quality (NaN / Inf)
nan_count = int(np.isnan(X).sum())
inf_count = int(np.isinf(X).sum())
print(f"\n2. Feature integrity check:")
print(f"   NaN values: {nan_count:,}")
print(f"   Inf values: {inf_count:,}")

# 4. Load metadata (SHA-256, timestamp, malware family)
print(f"\n3. Loading {META_PATH}...")
meta = pd.read_csv(META_PATH)
print(f"   Metadata shape:   {meta.shape}")
print(f"   Metadata columns: {list(meta.columns)}")

if len(meta) != len(y):
    print(f"   WARNING: Row count mismatch! meta={len(meta)} vs y={len(y)}")
else:
    print("   Row alignment check PASSED (meta matches X and y).")

# Detect the family column safely (official BODMAS uses 'family')
family_col = None
for candidate in ("family", "malware_family", "Family"):
    if candidate in meta.columns:
        family_col = candidate
        break

print("\n4. First 5 metadata rows:")
print(meta.head().to_string(index=False))

if family_col:
    non_empty = meta[family_col].dropna().astype(str).str.strip()
    non_empty = non_empty[non_empty != ""]
    print(f"\n5. Unique malware families: {non_empty.nunique():,}")
    print("   Top 15 malware families:")
    print(non_empty.value_counts().head(15).to_string())

print("\n6. Timestamp info:")
for candidate in ("timestamp", "first_seen", "date"):
    if candidate in meta.columns:
        print(f"   Column '{candidate}': {meta[candidate].iloc[0]}  ->  {meta[candidate].iloc[-1]}")
        break

print("\nSTAGE 1 (BODMAS) COMPLETED!")
print("Next: python src/02_preprocess_bodmas.py")
