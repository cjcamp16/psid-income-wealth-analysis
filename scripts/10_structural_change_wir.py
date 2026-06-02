import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid")

DATA_PATH = os.path.join("data_clean", "psid_panel_clean.csv")
df = pd.read_csv(DATA_PATH)

# Clean
df = df.dropna(subset=[
    "income", "wealth", "log_income", "log_wealth",
    "race_clean", "education", "marital_clean", "year"
])

df["year"] = df["year"].astype(int)
df["education"] = pd.to_numeric(df["education"], errors="coerce")
df = df.dropna(subset=["education"])

os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)

# Q1 — Wealth-to-Income Ratio (WIR) over time

wir = (
    df.groupby("year")
      .agg(
          median_income=("income", "median"),
          median_wealth=("wealth", "median"),
          n=("income", "size")
      )
      .reset_index()
)

wir["WIR"] = wir["median_wealth"] / wir["median_income"]
wir.to_csv("tables/q1_wir_over_time.csv", index=False)

plt.figure(figsize=(8, 5))
plt.plot(wir["year"], wir["WIR"], marker="o")
plt.title("Wealth-to-Income Ratio (WIR) over time")
plt.xlabel("Year")
plt.ylabel("WIR = median wealth / median income")
plt.tight_layout()
plt.savefig("figures/q1_wir_over_time.png")
plt.close()

print("Q1: WIR tables and plots saved.")

# Q2 — WIR by race, education, marital status

# Race
wir_race = (
    df.groupby(["year", "race_clean"])
      .agg(
          med_inc=("income", "median"),
          med_wth=("wealth", "median")
      )
      .reset_index()
)
wir_race["WIR"] = wir_race["med_wth"] / wir_race["med_inc"]
wir_race.to_csv("tables/q2_wir_by_race.csv", index=False)

plt.figure(figsize=(8, 5))
sns.lineplot(data=wir_race, x="year", y="WIR", hue="race_clean", marker="o")
plt.title("WIR by race over time")
plt.xlabel("Year")
plt.ylabel("WIR")
plt.tight_layout()
plt.savefig("figures/q2_wir_by_race.png")
plt.close()

# Education groups
bins = [-1, 11, 13, 16, 25]
labels = ["<=HS", "Some college", "BA", "Postgrad"]
df["edu_group"] = pd.cut(df["education"], bins=bins, labels=labels)

wir_edu = (
    df.groupby(["year", "edu_group"])
      .agg(
          med_inc=("income", "median"),
          med_wth=("wealth", "median")
      )
      .reset_index()
)
wir_edu["WIR"] = wir_edu["med_wth"] / wir_edu["med_inc"]
wir_edu.to_csv("tables/q2_wir_by_education.csv", index=False)

plt.figure(figsize=(8, 5))
sns.lineplot(data=wir_edu, x="year", y="WIR", hue="edu_group", marker="o")
plt.title("WIR by education group over time")
plt.xlabel("Year")
plt.ylabel("WIR")
plt.tight_layout()
plt.savefig("figures/q2_wir_by_education.png")
plt.close()

# Marital status
wir_marital = (
    df.groupby(["year", "marital_clean"])
      .agg(
          med_inc=("income", "median"),
          med_wth=("wealth", "median")
      )
      .reset_index()
)
wir_marital["WIR"] = wir_marital["med_wth"] / wir_marital["med_inc"]
wir_marital.to_csv("tables/q2_wir_by_marital.csv", index=False)

plt.figure(figsize=(8, 5))
sns.lineplot(data=wir_marital, x="year", y="WIR", hue="marital_clean", marker="o")
plt.title("WIR by marital status over time")
plt.xlabel("Year")
plt.ylabel("WIR")
plt.tight_layout()
plt.savefig("figures/q2_wir_by_marital.png")
plt.close()

print("Q2: Group-specific WIR tables and plots saved.")

# Q3 — Structural break around 2008

wir["post_2008"] = (wir["year"] >= 2008).astype(int)

# Simple difference in means
pre = wir[wir["post_2008"] == 0]["WIR"].mean()
post = wir[wir["post_2008"] == 1]["WIR"].mean()

struct_break = pd.DataFrame({
    "period": ["pre_2008", "post_2008"],
    "mean_WIR": [pre, post]
})
struct_break.to_csv("tables/q3_structural_break_wir.csv", index=False)

plt.figure(figsize=(6, 5))
sns.barplot(data=struct_break, x="period", y="mean_WIR")
plt.title("Structural break in WIR: pre vs post 2008")
plt.xlabel("Period")
plt.ylabel("Mean WIR")
plt.tight_layout()
plt.savefig("figures/q3_structural_break_wir.png")
plt.close()

print("Q3: Structural break analysis saved.")
print("\nDone with Group 3C (Structural change & WIR).")