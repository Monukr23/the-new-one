import os
import pandas as pd
from sklearn.model_selection import train_test_split

print("=" * 50)
print("STAGE 2: PREPROCESSING & DATA SPLITTING")
print("=" * 50)

# Ensure output folder exists
os.makedirs("data/processed", exist_ok=True)

# 1. Load raw dataset
df = pd.read_csv("data/raw/diabetes_dataset.csv")
print("\n1. Raw dataset loaded:", df.shape)

# 2. Basic cleaning
before_rows = len(df)
df = df.drop_duplicates()
print(f"2. Duplicates removed: {before_rows - len(df)}")

# Drop identifier columns if present (important for real malware datasets)
df = df.drop(columns=["file_name", "file_path", "sha256"], errors="ignore")

# Handle missing values (if any)
missing_count = int(df.isnull().sum().sum())
if missing_count > 0:
    df = df.fillna(df.median(numeric_only=True))
print(f"3. Missing values handled: {missing_count}")

# 3. Split FIRST (70% train / 15% val / 15% test) BEFORE CTGAN or binning
train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42)

# 4. Create 4 discrete severity labels (0=Low, 1=Medium, 2=High, 3=Critical)
#    DEMO ONLY: quantile bins learned ONLY from train_df (no data leakage).
#    For BODMAS, replace this with your documented severity annotation scheme.
q1, q2, q3 = train_df["target"].quantile([0.25, 0.50, 0.75])
edges = [-float("inf"), q1, q2, q3, float("inf")]


def add_severity_label(part_df: pd.DataFrame) -> pd.DataFrame:
    out = part_df.copy()
    out["severity"] = pd.cut(
        out["target"],
        bins=edges,
        labels=[0, 1, 2, 3],
        include_lowest=True,
    ).astype(int)
    # Remove original continuous target so the classifier cannot cheat
    return out.drop(columns=["target"])


train_df = add_severity_label(train_df)
val_df = add_severity_label(val_df)
test_df = add_severity_label(test_df)

print("\n4. Split sizes (no leakage):")
print("   Train (used for CTGAN & ML):", train_df.shape)
print("   Val   (for tuning):         ", val_df.shape)
print("   Test  (locked for eval):    ", test_df.shape)

print("\n5. Severity class counts (0=Low, 1=Medium, 2=High, 3=Critical):")
print("   Train:\n", train_df["severity"].value_counts().sort_index().to_dict())
print("   Val:  \n", val_df["severity"].value_counts().sort_index().to_dict())
print("   Test: \n", test_df["severity"].value_counts().sort_index().to_dict())

# 5. Save processed splits
train_df.to_csv("data/processed/train_real.csv", index=False)
val_df.to_csv("data/processed/val_real.csv", index=False)
test_df.to_csv("data/processed/test_real.csv", index=False)

print("\n6. Saved files to data/processed/:")
print("   - train_real.csv")
print("   - val_real.csv")
print("   - test_real.csv")

print("\nSTAGE 2 COMPLETED!")
