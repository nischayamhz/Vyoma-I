
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Locate project folders
project_dir = Path(__file__).resolve().parent.parent

# Load experimental data
data_file = project_dir / "data" / "NACA0009_clean.csv"
df = pd.read_csv(data_file)

# Display basic information
print("Dataset shape:", df.shape)
print("\nFirst five rows:")
print(df.head())

# Plot lift coefficient against angle of attack
plt.figure(figsize=(10, 6))

for reynolds, group in df.groupby("Re"):
    group = group.sort_values("Alpha")

    plt.plot(
        group["Alpha"],
        group["CL"],
        marker="o",
        markersize=3,
        label=f"Re = {reynolds:,.0f}"
    )

plt.xlabel("Angle of Attack (degrees)")
plt.ylabel("Lift Coefficient (CL)")
plt.title("NACA 0009 Experimental Lift Curves")

plt.grid(True)
plt.legend()
plt.tight_layout()

# Save graph
output_file = project_dir / "results" / "NACA0009_lift_curve.png"
plt.savefig(output_file, dpi=300)

plt.show()

print("\nGraph saved to:", output_file)
