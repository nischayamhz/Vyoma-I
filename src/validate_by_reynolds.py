
import pandas as pd
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
project_dir = Path(__file__).resolve().parent.parent
data_path = project_dir / "data" / "NACA0009_clean.csv"
df = pd.read_csv(data_path)

# Inputs, target, and groups
X = df[["Alpha", "Re"]]
y = df["CL"]
groups = df["Re"]

# Keep one Reynolds-number group out of training
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups=groups))

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("REYNOLDS-NUMBER-BASED VALIDATION")
print("--------------------------------")
print("Training Reynolds numbers:", sorted(X_train["Re"].unique()))
print("Testing Reynolds numbers:", sorted(X_test["Re"].unique()))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)
print("\nTesting Reynolds number:")
print(X_test["Re"].unique())
