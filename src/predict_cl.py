
import joblib
import pandas as pd

from pathlib import Path

# Locate project folder
project_dir = Path(__file__).resolve().parent.parent

# Load saved model
model_path = project_dir / "results" / "linear_regression_model.pkl"
model = joblib.load(model_path)

print("====================================")
print(" NACA 0009 LIFT COEFFICIENT PREDICTOR")
print("====================================")

# User inputs
alpha = float(input("Enter angle of attack (degrees): "))
reynolds = float(input("Enter Reynolds number: "))

# Prepare input data
input_data = pd.DataFrame({
    "Alpha": [alpha],
    "Re": [reynolds]
})

# Predict lift coefficient
predicted_cl = model.predict(input_data)[0]

print("\n====================================")
print("Predicted Lift Coefficient (CL):", round(predicted_cl, 4))
print("====================================")
