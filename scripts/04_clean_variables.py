import pandas as pd
import os
import numpy as np

# LOAD LONG PANEL

panel_path = os.path.join("data_clean", "psid_panel_long.csv")
df = pd.read_csv(panel_path)

print("Loaded long panel. Shape:", df.shape)

# CLEANING FUNCTIONS

# 1. Clean race (PSID uses many codes; we simplify)
def clean_race(x):
    if x in [1]:  # White
        return "White"
    if x in [2]:  # Black
        return "Black"
    if x in [3, 4, 5, 6, 7]:  # Native American, Asian, Pacific Islander, Other
        return "Other"
    return np.nan

# 2. Clean marital status
def clean_marital(x):
    if x == 1:
        return "Married"
    if x in [2, 3, 4, 5]:
        return "Not married"
    return np.nan

# 3. Clean employment
def clean_employment(x):
    if x == 1:
        return "Employed"
    if x == 0:
        return "Not employed"
    return np.nan

# APPLY CLEANING

print("Cleaning race...")
df["race_clean"] = df["race"].apply(clean_race)

print("Cleaning marital status...")
df["marital_clean"] = df["marital"].apply(clean_marital)

print("Cleaning employment...")
df["employment_clean"] = df["employment"].apply(clean_employment)

# CLEAN INCOME & WEALTH

print("Cleaning income and wealth...")

# Replace negative income with NaN (PSID uses negative for losses)
df.loc[df["income"] < 0, "income"] = np.nan

# Replace negative wealth with NaN
df.loc[df["wealth"] < 0, "wealth"] = np.nan

# Log transforms
df["log_income"] = np.log(df["income"] + 1)
df["log_wealth"] = np.log(df["wealth"] + 1)

# DROP ROWS WITH NO KEY VARIABLES

df_clean = df.dropna(subset=["income", "wealth", "age", "education", "race_clean"])

print("After dropping missing key variables:", df_clean.shape)

# SAVE CLEAN DATASET

output_path = os.path.join("data_clean", "psid_panel_clean.csv")
df_clean.to_csv(output_path, index=False)

print(f"Cleaned dataset saved to {output_path}")