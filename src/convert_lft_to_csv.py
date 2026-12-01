
import csv
import re
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent

input_file = project_dir / "data" / "N0009.LFT"
output_file = project_dir / "data" / "NACA0009_clean.csv"

lines = input_file.read_text().splitlines()

rows = []
current_re = None
reading_data = False
expect_re = False

for line in lines:
    s = line.strip()

    if "Average Reynolds #" in line:
        expect_re = True
        reading_data = False
        continue

    if expect_re:
        current_re = float(s)
        expect_re = False
        continue

    if "alpha /" in s.lower():
        reading_data = True
        continue

    if s.startswith("Tabulated"):
        reading_data = False
        continue

    if reading_data:
        values = re.findall(
            r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?",
            s
        )

        if len(values) == 3:
            alpha, cl, cm = map(float, values)

            rows.append({
                "Airfoil": "NACA 0009",
                "Re": current_re,
                "Alpha": alpha,
                "CL": cl,
                "Cm": cm
            })

if len(rows) != 388:
    raise ValueError(f"Expected 388 rows, got {len(rows)}")

with output_file.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["Airfoil", "Re", "Alpha", "CL", "Cm"]
    )
    writer.writeheader()
    writer.writerows(rows)

print("Total measurements:", len(rows))
print("CSV saved:", output_file)
