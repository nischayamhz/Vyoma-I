
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load data
project_dir = Path(__file__).resolve().parent.parent
file_path = project_dir / "data" / "NACA0009_clean.csv"
df = pd.read_csv(file_path)

# Define inputs and target
X = df[["Alpha", "Re"]]
y = df["CL"]

# Use the same split as the training script
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Plot actual vs predicted values
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.7, label="Test predictions")

# Ideal prediction line
lower = min(y_test.min(), y_pred.min())
upper = max(y_test.max(), y_pred.max())
plt.plot([lower, upper], [lower, upper], "r--", label="Ideal prediction")

plt.xlabel("Actual Lift Coefficient (CL)")
plt.ylabel("Predicted Lift Coefficient (CL)")
plt.title("Actual vs Predicted Lift Coefficient")
plt.legend()
plt.grid(True)

# Save plot
output_path = project_dir / "results" / "actual_vs_predicted.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

print("Plot saved to:", output_path)
