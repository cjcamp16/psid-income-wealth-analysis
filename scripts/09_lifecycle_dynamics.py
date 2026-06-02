import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid")

DATA_PATH = os.path.join("data_clean", "psid_panel_clean.csv")
df = pd.read_csv(DATA_PATH)

# Basic cleaning
df = df.dropna(subset=[
    "log_income", "log_wealth", "age", "education",
    "race_clean", "marital_clean", "employment_clean", "year"
])

df["year"] = df["year"].astype(int)
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["age2"] = df["age"] ** 2
df = df.dropna(subset=["age"])

os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)

# Helper: regression with age, age^2, year interactions

def run_age_year_model(yvar):
    X = df[["age", "age2", "year"]].copy()
    X["age_year"] = df["age"] * df["year"]
    X["age2_year"] = df["age2"] * df["year"]
    X = sm.add_constant(X)
    y = df[yvar]
    model = sm.OLS(y, X).fit()
    return model

# Q1 — Age × year interaction models

model_inc = run_age_year_model("log_income")
model_wth = run_age_year_model("log_wealth")

with open("tables/q1_age_year_model_income.txt", "w") as f:
    f.write(model_inc.summary().as_text())

with open("tables/q1_age_year_model_wealth.txt", "w") as f:
    f.write(model_wth.summary().as_text())

print("Q1: Age × year interaction models saved.")

# Q2 — Peak age for income vs wealth by year

peak_records = []

for year, g in df.groupby("year"):
    if len(g) < 50:
        continue

    X = g[["age", "age2"]].copy()
    X = sm.add_constant(X)

    inc_fit = sm.OLS(g["log_income"], X).fit()
    wth_fit = sm.OLS(g["log_wealth"], X).fit()

    b0_i, b1_i, b2_i = inc_fit.params["const"], inc_fit.params["age"], inc_fit.params["age2"]
    b0_w, b1_w, b2_w = wth_fit.params["const"], wth_fit.params["age"], wth_fit.params["age2"]

    peak_age_inc = -b1_i / (2 * b2_i) if b2_i != 0 else np.nan
    peak_age_wth = -b1_w / (2 * b2_w) if b2_w != 0 else np.nan

    peak_records.append({
        "year": year,
        "peak_age_income": peak_age_inc,
        "peak_age_wealth": peak_age_wth
    })

peak_df = pd.DataFrame(peak_records).sort_values("year")
peak_df.to_csv("tables/q2_peak_age_income_wealth_by_year.csv", index=False)

plt.figure(figsize=(8, 5))
plt.plot(peak_df["year"], peak_df["peak_age_income"], marker="o", label="Peak age income")
plt.plot(peak_df["year"], peak_df["peak_age_wealth"], marker="o", label="Peak age wealth")
plt.title("Peak age for income vs wealth over time")
plt.xlabel("Year")
plt.ylabel("Peak age")
plt.legend()
plt.tight_layout()
plt.savefig("figures/q2_peak_age_income_wealth_over_time.png")
plt.close()

print("Q2: Peak age tables and plots saved.")

# Q3 — Age profiles by year (nonparametric)

age_bins = np.arange(20, 81, 5)
df["age_bin"] = pd.cut(df["age"], bins=age_bins, right=False)

age_profile = (
    df.groupby(["year", "age_bin"])
      .agg(
          mean_log_income=("log_income", "mean"),
          mean_log_wealth=("log_wealth", "mean"),
          n=("log_income", "size")
      )
      .reset_index()
)

age_profile.to_csv("tables/q3_age_profiles_income_wealth.csv", index=False)

# Plot: age profiles for selected years
years_to_plot = sorted(df["year"].unique())
if len(years_to_plot) > 6:
    years_to_plot = [years_to_plot[0], years_to_plot[1], years_to_plot[2],
                     years_to_plot[-3], years_to_plot[-2], years_to_plot[-1]]

for y in years_to_plot:
    sub = age_profile[age_profile["year"] == y].copy()
    if sub.empty:
        continue
    sub["age_mid"] = sub["age_bin"].apply(lambda x: x.left + 2.5)

    plt.figure(figsize=(8, 5))
    plt.plot(sub["age_mid"], sub["mean_log_income"], marker="o", label="log income")
    plt.plot(sub["age_mid"], sub["mean_log_wealth"], marker="o", label="log wealth")
    plt.title(f"Age profiles of income and wealth — {y}")
    plt.xlabel("Age")
    plt.ylabel("Mean log value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"figures/q3_age_profiles_{y}.png")
    plt.close()

print("Q3: Age profile tables and plots saved.")
print("\nDone with Group 3B (Life-cycle dynamics).")