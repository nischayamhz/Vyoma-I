
import pandas as pd
from pathlib import Path

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load data
project_dir = Path(__file__).resolve().parent.parent
data_path = project_dir / "data" / "NACA0009_clean.csv"
df = pd.read_csv(data_path)

# Features, target, and groups
X = df[["Alpha", "Re"]]
y = df["CL"]
groups = df["Re"]

# Leave one Reynolds-number group out
logo = LeaveOneGroupOut()

results = []

for train_idx, test_idx in logo.split(X, y, groups):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    results.append({
        "Test_Re": X_test["Re"].iloc[0],
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": mean_squared_error(y_test, y_pred) ** 0.5,
        "R2": r2_score(y_test, y_pred)
    })

# Display results
results_df = pd.DataFrame(results)

print("\nLEAVE-ONE-REYNOLDS-GROUP-OUT RESULTS")
print("-----------------------------------")
print(results_df.to_string(index=False))

print("\nAverage performance:")
print(results_df[["MAE", "RMSE", "R2"]].mean())
# Save fold results
output_path = project_dir / "results" / "cross_validation_results.csv"
results_df.to_csv(output_path, index=False)

print("\nCross-validation results saved to:")
print(output_path)