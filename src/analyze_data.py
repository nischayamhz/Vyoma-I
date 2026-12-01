
import pandas as pd
from pathlib import Path

# Locate project directory
project_dir = Path(__file__).resolve().parent.parent

# Load dataset
file_path = project_dir / "data" / "NACA0009_clean.csv"
df = pd.read_csv(file_path)

# 1. Dataset dimensions
print("\n--- DATASET INFORMATION ---")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# 2. Column information
print("\n--- COLUMN INFORMATION ---")
print(df.info())

# 3. Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 4. Duplicate rows
print("\n--- DUPLICATE ROWS ---")
print("Duplicates:", df.duplicated().sum())

# 5. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# 6. Reynolds number groups
print("\n--- DATA BY REYNOLDS NUMBER ---")
print(df.groupby("Re").agg(
    measurements=("CL", "count"),
    min_alpha=("Alpha", "min"),
    max_alpha=("Alpha", "max"),
    min_CL=("CL", "min"),
    max_CL=("CL", "max")
))

print("\nEDA completed!")
