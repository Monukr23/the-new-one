import os
import pandas as pd
from sklearn.datasets import load_diabetes

print("=" * 50)
print("STAGE 1: REAL DATASET LOADING")
print("=" * 50)

# Create the data folder
os.makedirs("data/raw", exist_ok=True)

# Load a sample dataset for testing our CTGAN pipeline
dataset = load_diabetes(as_frame=True)

X = dataset.data
y = dataset.target

# Combine features and target
df = X.copy()
df["target"] = y

print("\n1. Dataset loaded successfully!")
print("Dataset: Diabetes Dataset")

print("\n2. Dataset dimensions:")
print("Total records:", df.shape[0])
print("Total columns:", df.shape[1])

print("\n3. Feature names:")
print(list(X.columns))

print("\n4. First five records:")
print(df.head())

print("\n5. Missing values:")
print(df.isnull().sum())

print("\n6. Statistical summary:")
print(df.describe())

# Save dataset
df.to_csv("data/raw/diabetes_dataset.csv", index=False)

print("\n7. Dataset saved successfully!")
print("Location: data/raw/diabetes_dataset.csv")

print("\nSTAGE 1 COMPLETED!")
