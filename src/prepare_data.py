
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Locate project folder
project_dir = Path(__file__).resolve().parent.parent

# Load dataset
file_path = project_dir / "data" / "NACA0009_clean.csv"
df = pd.read_csv(file_path)

# Select input features
X = df[["Alpha", "Re"]]

# Select target variable
y = df["CL"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Display dataset sizes
print("Total observations:", len(df))
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

print("\nInput features:")
print(X.head())

print("\nTarget values:")
print(y.head())

print("\nData preparation completed!")
