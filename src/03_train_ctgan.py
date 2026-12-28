import os
import pandas as pd
import sdv
from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer

print("=" * 55)
print("STAGE 3: TRAIN CTGAN & TVAE GENERATORS")
print("=" * 55)
print(f"SDV version: {sdv.__version__}")

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

TABLE_NAME = "malware"
EPOCHS = 300

# 1. Load ONLY the training split (never val or test!)
train_df = pd.read_csv("data/processed/train_real.csv")

# Auto-detect target column: 'label' (BODMAS) or 'severity' (demo prototype)
TARGET_COL = "label" if "label" in train_df.columns else "severity"
train_df[TARGET_COL] = train_df[TARGET_COL].astype(str)

# Scale batch_size & synthetic row count cleanly to training set size
BATCH_SIZE = 500 if len(train_df) >= 1000 else 100
NUM_SYNTHETIC_ROWS = len(train_df) if len(train_df) >= 1000 else 1000

print(f"\n1. Loaded train_real.csv: {train_df.shape} (target='{TARGET_COL}')")
print(f"   Config: EPOCHS={EPOCHS}, BATCH_SIZE={BATCH_SIZE}, NUM_SYNTHETIC_ROWS={NUM_SYNTHETIC_ROWS}")

# 2. Detect and save metadata (SDV 2.x)
meta_path = "models/metadata.json"
metadata = Metadata.detect_from_dataframes(data={TABLE_NAME: train_df})
metadata.update_column(
    table_name=TABLE_NAME,
    column_name=TARGET_COL,
    sdtype="categorical",
)
if os.path.exists(meta_path):
    os.remove(meta_path)
metadata.save_to_json(filepath=meta_path)
print(f"2. Metadata saved to {meta_path}")

# 3. Train CTGAN
print(f"\n3. Training CTGAN ({EPOCHS} epochs)...")
ctgan = CTGANSynthesizer(
    metadata,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=True,
)
ctgan.fit({TABLE_NAME: train_df})
ctgan.save(filepath="models/ctgan_model.pkl")

synthetic_ctgan = ctgan.sample(num_rows=NUM_SYNTHETIC_ROWS)[TABLE_NAME]
synthetic_ctgan.to_csv("data/processed/synthetic_ctgan.csv", index=False)
print(f"   Saved synthetic_ctgan.csv: {synthetic_ctgan.shape}")
print("   Class distribution:", synthetic_ctgan[TARGET_COL].value_counts().sort_index().to_dict())

# 4. Train TVAE (for PDF comparison: Real vs Real+CTGAN vs Real+TVAE)
print(f"\n4. Training TVAE ({EPOCHS} epochs)...")
tvae = TVAESynthesizer(
    metadata,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
)
tvae.fit({TABLE_NAME: train_df})
tvae.save(filepath="models/tvae_model.pkl")

synthetic_tvae = tvae.sample(num_rows=NUM_SYNTHETIC_ROWS)[TABLE_NAME]
synthetic_tvae.to_csv("data/processed/synthetic_tvae.csv", index=False)
print(f"   Saved synthetic_tvae.csv: {synthetic_tvae.shape}")
print("   Class distribution:", synthetic_tvae[TARGET_COL].value_counts().sort_index().to_dict())

print("\nSTAGE 3 COMPLETED!")
print("Next: python src/04_eval_quality.py")
