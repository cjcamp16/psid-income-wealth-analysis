import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid")

DATA_PATH = os.path.join("data_clean", "psid_panel_clean.csv")
df = pd.read_csv(DATA_PATH)

# Keep only rows with clean key variables
df = df.dropna(subset=[
    "log_income", "log_wealth", "age", "education",
    "race_clean", "marital_clean", "employment_clean", "year"
])

# Ensure types
df["year"] = df["year"].astype(int)
df["education"] = pd.to_numeric(df["education"], errors="coerce")
df = df.dropna(subset=["education"])

os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)

# Q1 — Racial gaps in income vs wealth over time

race_summary = (
    df.groupby(["year", "race_clean"])
      .agg(
          mean_log_income=("log_income", "mean"),
          mean_log_wealth=("log_wealth", "mean"),
          n=("log_income", "size")
      )
      .reset_index()
)

race_summary.to_csv("tables/q1_race_income_wealth_over_time.csv", index=False)

# Plot: racial mean log income over time
plt.figure(figsize=(8, 5))
sns.lineplot(
    data=race_summary,
    x="year", y="mean_log_income", hue="race_clean", marker="o"
)
plt.title("Mean log income by race over time")
plt.xlabel("Year")
plt.ylabel("Mean log income")
plt.tight_layout()
plt.savefig("figures/q1_mean_log_income_by_race_over_time.png")
plt.close()

# Plot: racial mean log wealth over time
plt.figure(figsize=(8, 5))
sns.lineplot(
    data=race_summary,
    x="year", y="mean_log_wealth", hue="race_clean", marker="o"
)
plt.title("Mean log wealth by race over time")
plt.xlabel("Year")
plt.ylabel("Mean log wealth")
plt.tight_layout()
plt.savefig("figures/q1_mean_log_wealth_by_race_over_time.png")
plt.close()

# Compute racial gaps (White - Black, White - Other)
race_pivot_inc = race_summary.pivot(index="year", columns="race_clean", values="mean_log_income")
race_pivot_wth = race_summary.pivot(index="year", columns="race_clean", values="mean_log_wealth")

gap_records = []
for year in sorted(df["year"].unique()):
    row_inc = race_pivot_inc.loc[year]
    row_wth = race_pivot_wth.loc[year]
    if "White" in row_inc.index and "Black" in row_inc.index:
        gap_records.append({
            "year": year,
            "gap_type": "White - Black",
            "income_gap": row_inc["White"] - row_inc["Black"],
            "wealth_gap": row_wth["White"] - row_wth["Black"]
        })
    if "White" in row_inc.index and "Other" in row_inc.index:
        gap_records.append({
            "year": year,
            "gap_type": "White - Other",
            "income_gap": row_inc["White"] - row_inc["Other"],
            "wealth_gap": row_wth["White"] - row_wth["Other"]
        })

gap_df = pd.DataFrame(gap_records)
gap_df.to_csv("tables/q1_racial_gaps_income_wealth.csv", index=False)

plt.figure(figsize=(8, 5))
sns.lineplot(
    data=gap_df,
    x="year", y="income_gap", hue="gap_type", marker="o"
)
plt.title("Racial income gaps over time (log income)")
plt.xlabel("Year")
plt.ylabel("White minus group log income")
plt.tight_layout()
plt.savefig("figures/q1_racial_income_gaps_over_time.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.lineplot(
    data=gap_df,
    x="year", y="wealth_gap", hue="gap_type", marker="o"
)
plt.title("Racial wealth gaps over time (log wealth)")
plt.xlabel("Year")
plt.ylabel("White minus group log wealth")
plt.tight_layout()
plt.savefig("figures/q1_racial_wealth_gaps_over_time.png")
plt.close()

print("Q1: Racial inequality tables and plots saved.")

# Q2 — Education gradients in income vs wealth over time

# Bin education into categories for clearer plots
bins = [-1, 11, 13, 16, 25]
labels = ["<=HS", "Some college", "BA", "Postgrad"]
df["edu_group"] = pd.cut(df["education"], bins=bins, labels=labels)

edu_summary = (
    df.groupby(["year", "edu_group"])
      .agg(
          mean_log_income=("log_income", "mean"),
          mean_log_wealth=("log_wealth", "mean"),
          n=("log_income", "size")
      )
      .reset_index()
)

edu_summary.to_csv("tables/q2_education_income_wealth_over_time.csv", index=False)

plt.figure(figsize=(8, 5))
sns.lineplot(
    data=edu_summary,
    x="year", y="mean_log_income", hue="edu_group", marker="o"
)
plt.title("Mean log income by education group over time")
plt.xlabel("Year")
plt.ylabel("Mean log income")
plt.tight_layout()
plt.savefig("figures/q2_mean_log_income_by_education_over_time.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.lineplot(
    data=edu_summary,
    x="year", y="mean_log_wealth", hue="edu_group", marker="o"
)
plt.title("Mean log wealth by education group over time")
plt.xlabel("Year")
plt.ylabel("Mean log wealth")
plt.tight_layout()
plt.savefig("figures/q2_mean_log_wealth_by_education_over_time.png")
plt.close()

print("Q2: Education inequality tables and plots saved.")

# Q3 — Marital & employment status gaps

status_summary = (
    df.groupby(["year", "marital_clean", "employment_clean"])
      .agg(
          mean_log_income=("log_income", "mean"),
          mean_log_wealth=("log_wealth", "mean"),
          n=("log_income", "size")
      )
      .reset_index()
)

status_summary.to_csv("tables/q3_status_income_wealth_over_time.csv", index=False)

# Plot: marital status gaps (income)
plt.figure(figsize=(8, 5))
sns.lineplot(
    data=status_summary.groupby(["year", "marital_clean"])
                       .mean(numeric_only=True)
                       .reset_index(),
    x="year", y="mean_log_income", hue="marital_clean", marker="o"
)
plt.title("Mean log income by marital status over time")
plt.xlabel("Year")
plt.ylabel("Mean log income")
plt.tight_layout()
plt.savefig("figures/q3_mean_log_income_by_marital_over_time.png")
plt.close()

# Plot: marital status gaps (wealth)
plt.figure(figsize=(8, 5))
sns.lineplot(
    data=status_summary.groupby(["year", "marital_clean"])
                       .mean(numeric_only=True)
                       .reset_index(),
    x="year", y="mean_log_wealth", hue="marital_clean", marker="o"
)
plt.title("Mean log wealth by marital status over time")
plt.xlabel("Year")
plt.ylabel("Mean log wealth")
plt.tight_layout()
plt.savefig("figures/q3_mean_log_wealth_by_marital_over_time.png")
plt.close()

# Plot: employment status gaps (income)
plt.figure(figsize=(8, 5))
sns.lineplot(
    data=status_summary.groupby(["year", "employment_clean"])
                       .mean(numeric_only=True)
                       .reset_index(),
    x="year", y="mean_log_income", hue="employment_clean", marker="o"
)
plt.title("Mean log income by employment status over time")
plt.xlabel("Year")
plt.ylabel("Mean log income")
plt.tight_layout()
plt.savefig("figures/q3_mean_log_income_by_employment_over_time.png")
plt.close()

# Plot: employment status gaps (wealth)
plt.figure(figsize=(8, 5))
sns.lineplot(
    data=status_summary.groupby(["year", "employment_clean"])
                       .mean(numeric_only=True)
                       .reset_index(),
    x="year", y="mean_log_wealth", hue="employment_clean", marker="o"
)
plt.title("Mean log wealth by employment status over time")
plt.xlabel("Year")
plt.ylabel("Mean log wealth")
plt.tight_layout()
plt.savefig("figures/q3_mean_log_wealth_by_employment_over_time.png")
plt.close()

print("Q3: Marital and employment inequality tables and plots saved.")
print("\nDone with Group 3A (Demographic inequality).")