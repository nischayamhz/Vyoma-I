
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Locate project folder
project_dir = Path(__file__).resolve().parent.parent

# Load experimental data
data_path = project_dir / "data" / "NACA0009_clean.csv"
df = pd.read_csv(data_path)

# Define inputs and target
X = df[["Alpha", "Re"]]
y = df["CL"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save trained model
model_path = project_dir / "results" / "linear_regression_model.pkl"
joblib.dump(model, model_path)

print("Model saved successfully!")
print("Saved location:", model_path)
