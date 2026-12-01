
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Locate project folder
project_dir = Path(__file__).resolve().parent.parent
file_path = project_dir / "data" / "NACA0009_clean.csv"

# Load dataset
df = pd.read_csv(file_path)

# Define inputs and target
X = df[["Alpha", "Re"]]
y = df["CL"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

# Display results
print("LINEAR REGRESSION RESULTS")
print("-------------------------")
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

print("\nModel training completed!")
