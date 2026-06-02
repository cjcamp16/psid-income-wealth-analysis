import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid")

# 1. LOAD CLEAN DATA

DATA_PATH = os.path.join("data_clean", "psid_panel_clean.csv")
df = pd.read_csv(DATA_PATH)

# Keep only needed variables
df = df.dropna(subset=[
    "log_income", "log_wealth", "age", "education",
    "race_clean", "marital_clean", "employment_clean"
])

# Create age^2 for nonlinear models
df["age2"] = df["age"] ** 2

# Helper: build design matrix
# Build global dummy template (full set of columns)

# Build dummies on full dataset
full_X = pd.get_dummies(
    df[["age", "age2", "education", "race_clean", "marital_clean", "employment_clean"]],
    drop_first=True
)
full_X = sm.add_constant(full_X)
full_columns = full_X.columns.tolist()

def build_X(data):
    # Step 1: create dummies
    X = pd.get_dummies(
        data[["age", "age2", "education", "race_clean", "marital_clean", "employment_clean"]],
        drop_first=True
    )

    # Step 2: add missing columns BEFORE adding constant
    for col in full_columns:
        if col != "const" and col not in X.columns:
            X[col] = 0

    # Step 3: ensure correct order (excluding constant for now)
    ordered_cols = [c for c in full_columns if c != "const"]
    X = X[ordered_cols]

    # Step 4: add constant LAST
    X = sm.add_constant(X, has_constant="add")

    # Step 5: force numeric dtype
    X = X.apply(pd.to_numeric, errors="coerce")

    # Step 6: convert boolean columns to float
    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(float)

    return X

# Q1 — Pooled regressions

X = build_X(df)

y_inc = df["log_income"]
y_wth = df["log_wealth"]

model_inc = sm.OLS(y_inc, X).fit()
model_wth = sm.OLS(y_wth, X).fit()

print("\n=== Q1: Pooled regression — log income ===")
print(model_inc.summary())

print("\n=== Q1: Pooled regression — log wealth ===")
print(model_wth.summary())

# Save coefficient tables
os.makedirs("tables", exist_ok=True)
model_inc.params.to_csv("tables/q1_pooled_income_coeffs.csv")
model_wth.params.to_csv("tables/q1_pooled_wealth_coeffs.csv")

# Q2 — Year-by-year regressions

coef_records = []

for year, group in df.groupby("year"):
    Xy = build_X(group)
    if len(group) < 50:
        continue

    inc_fit = sm.OLS(group["log_income"], Xy).fit()
    wth_fit = sm.OLS(group["log_wealth"], Xy).fit()

    for var in Xy.columns:
        coef_records.append({
            "year": year,
            "variable": var,
            "income_coef": inc_fit.params.get(var, np.nan),
            "wealth_coef": wth_fit.params.get(var, np.nan)
        })

coef_df = pd.DataFrame(coef_records)
coef_df.to_csv("tables/q2_coefficients_over_time.csv", index=False)

# Plot coefficient trends for key variables
key_vars = ["education", "age", "age2", "race_clean_Black", "marital_clean_Not married", "employment_clean_Not employed"]

os.makedirs("figures", exist_ok=True)

for var in key_vars:
    sub = coef_df[coef_df["variable"].str.contains(var)]
    if sub.empty:
        continue

    plt.figure(figsize=(8, 5))
    plt.plot(sub["year"], sub["income_coef"], marker="o", label="Income")
    plt.plot(sub["year"], sub["wealth_coef"], marker="o", label="Wealth")
    plt.title(f"Coefficient over time: {var}")
    plt.xlabel("Year")
    plt.ylabel("Coefficient")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"figures/q2_coef_trend_{var}.png")
    plt.close()

print("\nQ2: Coefficient trend plots saved.")

# Q3 — Nonlinear age profiles

# Predict over age range
age_grid = np.linspace(df["age"].min(), df["age"].max(), 200)
age_df = pd.DataFrame({
    "age": age_grid,
    "age2": age_grid**2,
    "education": df["education"].median(),
    "race_clean": "White",
    "marital_clean": "Married",
    "employment_clean": "Employed"
})

X_pred = build_X(age_df)

pred_inc = model_inc.predict(X_pred)
pred_wth = model_wth.predict(X_pred)

plt.figure(figsize=(8, 5))
plt.plot(age_grid, pred_inc, label="Predicted log income")
plt.plot(age_grid, pred_wth, label="Predicted log wealth")
plt.title("Q3: Nonlinear age profiles — income vs wealth")
plt.xlabel("Age")
plt.ylabel("Predicted log value")
plt.legend()
plt.tight_layout()
plt.savefig("figures/q3_age_profiles.png")
plt.close()

print("\nQ3: Age profile plot saved.")
print("\nDone with Group 2 (Determinants via Regression).")