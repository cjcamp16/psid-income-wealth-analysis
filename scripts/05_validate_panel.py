import pandas as pd
import os

# LOAD CLEAN PANEL

panel_path = os.path.join("data_clean", "psid_panel_long.csv")
df = pd.read_csv(panel_path)

print("Loaded panel. Shape:", df.shape)

# 1. Check row counts per wave

print("\n=== Row counts per year ===")
print(df.groupby("year").size())

# 2. Check variable availability per wave

print("\n=== Non-missing counts per variable per year ===")
print(df.groupby("year").agg({
    "income": "count",
    "wealth": "count",
    "age": "count",
    "education": "count",
    "race": "count",
    "marital": "count",
    "employment": "count"
}))

# 3. Check for impossible values

print("\n=== Negative income values ===")
print(df[df["income"] < 0])

print("\n=== Negative wealth values ===")
print(df[df["wealth"] < 0])

print("\n=== Age outside 18–120 ===")
print(df[(df["age"] < 18) | (df["age"] > 120)])

print("\n=== Education outside 0–17 ===")
print(df[(df["education"] < 0) | (df["education"] > 17)])