import os
import pandas as pd
import sdv
from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer

print("=" * 50)
print("STAGE 3: TRAIN CTGAN & TVAE GENERATORS")
print("=" * 50)
print(f"SDV version: {sdv.__version__}")

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# Settings (increase NUM_SYNTHETIC_ROWS to 10000 for full experiments / BODMAS)
TABLE_NAME = "malware"
EPOCHS = 300
BATCH_SIZE = 100           # Must be divisible by pac=10; good size for ~309 demo rows
NUM_SYNTHETIC_ROWS = 1000  # Fast demo size (change to 10000 later)

# 1. Load ONLY the training split (never val or test!)
train_df = pd.read_csv("data/processed/train_real.csv")
train_df["severity"] = train_df["severity"].astype(str)
print(f"\n1. Loaded train_real.csv: {train_df.shape}")

# 2. Detect and save metadata (SDV 2.x)
meta_path = "models/metadata.json"
metadata = Metadata.detect_from_dataframes(data={TABLE_NAME: train_df})
metadata.update_column(
    table_name=TABLE_NAME,
    column_name="severity",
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
print("   Severity distribution:", synthetic_ctgan["severity"].value_counts().sort_index().to_dict())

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
print("   Severity distribution:", synthetic_tvae["severity"].value_counts().sort_index().to_dict())

print("\nSTAGE 3 COMPLETED!")
