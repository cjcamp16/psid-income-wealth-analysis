import pandas as pd
import os
import json

# LOAD DATA + VARIABLE MAP

raw_path = os.path.join("data_raw", "J359602.csv")
map_path = os.path.join("data_clean", "variable_map.json")

print("Loading raw dataset...")
df = pd.read_csv(raw_path)

print("Loading variable map...")
with open(map_path, "r") as f:
    variable_map = json.load(f)

print("Data and variable map loaded successfully.")

# BUILD LONG PANEL

long_rows = []

for year, mapping in variable_map.items():
    print(f"Processing wave {year}...")

    # Check that all variables exist
    missing = [v for v in mapping.values() if v not in df.columns]
    if missing:
        print(f"WARNING: Missing variables for {year}: {missing}")

    # Extract columns safely
    temp = df[[mapping[k] for k in mapping if mapping[k] in df.columns]].copy()

    # Rename columns to standard names
    rename_dict = {mapping[k]: k for k in mapping if mapping[k] in df.columns}
    temp.rename(columns=rename_dict, inplace=True)
    temp = temp.loc[:, ~temp.columns.duplicated()]


    # Add year column
    temp["year"] = year

    # Compute wealth if possible
    if "house_value" in temp.columns and "debts" in temp.columns:
        temp["wealth"] = temp["house_value"] - temp["debts"]
    else:
        temp["wealth"] = None

    # Append to list
    long_rows.append(temp)

# Combine all waves
panel = pd.concat(long_rows, ignore_index=True)

print("Panel dataset created.")
print("Shape:", panel.shape)
print("Columns:", panel.columns.tolist())

# SAVE CLEAN PANEL

output_path = os.path.join("data_clean", "psid_panel_long.csv")
panel.to_csv(output_path, index=False)

print(f"Long-format panel saved to {output_path}")
