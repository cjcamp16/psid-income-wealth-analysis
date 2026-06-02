import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid")

# 1. LOAD CLEAN PANEL

DATA_PATH = os.path.join("data_clean", "psid_panel_clean.csv")

print("Loading cleaned PSID panel...")
df = pd.read_csv(DATA_PATH)
print("Data loaded. Shape:", df.shape)
print("Columns:", df.columns.tolist())

# Sanity check:
for col in ["income", "wealth", "log_income", "log_wealth", "year"]:
    if col not in df.columns:
        raise ValueError(f"Missing expected column: {col}")

# Keep only rows with valid income & wealth
df = df.dropna(subset=["income", "wealth", "log_income", "log_wealth", "year"])
print("After dropping missing income/wealth:", df.shape)
# Ensure output directories exist
os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)

# 2. HELPER FUNCTIONS: GINI, TOP SHARE

def gini(x: np.ndarray) -> float:
    """
    Compute Gini coefficient for a 1D array of non-negative values.
    """
    x = np.asarray(x, dtype=float)
    x = x[x >= 0]  # ensure non-negative
    if x.size == 0:
        return np.nan
    x_sorted = np.sort(x)
    n = x_sorted.size
    cumx = np.cumsum(x_sorted)
    # Relative mean difference formula
    g = (2.0 * np.sum((np.arange(1, n + 1) * x_sorted))) / (n * np.sum(x_sorted)) - (n + 1) / n
    return g

def top_share(x: np.ndarray, q: float = 0.9) -> float:
    """
    Compute share of total held by top (1-q) fraction, e.g. q=0.9 -> top 10%.
    """
    x = np.asarray(x, dtype=float)
    x = x[x >= 0]
    if x.size == 0:
        return np.nan
    cutoff = np.quantile(x, q)
    top = x[x >= cutoff]
    return top.sum() / x.sum()

# 3. QUESTION 1: DISTRIBUTION SHAPES (POOLED + BY YEAR)

# Pooled distributions
plt.figure(figsize=(10, 5))
sns.kdeplot(df["log_income"], label="log income", fill=True, alpha=0.4)
sns.kdeplot(df["log_wealth"], label="log wealth", fill=True, alpha=0.4)
plt.title("Pooled distributions: log income vs log wealth")
plt.xlabel("Log value")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join("figures", "q1_pooled_kde_log_income_wealth.png"))
plt.close()

# By year: facet KDEs
g = sns.FacetGrid(df, col="year", col_wrap=4, height=2.5, sharex=False, sharey=False)
g.map(sns.kdeplot, "log_income", fill=True, alpha=0.5)
g.fig.suptitle("Distribution of log income by year", y=1.02)
plt.tight_layout()
g.savefig(os.path.join("figures", "q1_kde_log_income_by_year.png"))
plt.close()

g = sns.FacetGrid(df, col="year", col_wrap=4, height=2.5, sharex=False, sharey=False)
g.map(sns.kdeplot, "log_wealth", fill=True, alpha=0.5, color="darkgreen")
g.fig.suptitle("Distribution of log wealth by year", y=1.02)
plt.tight_layout()
g.savefig(os.path.join("figures", "q1_kde_log_wealth_by_year.png"))
plt.close()

print("Q1: Distribution plots saved in figures/")

# 4. QUESTION 2: INEQUALITY MEASURES OVER TIME

summary_inequality = []

for year, group in df.groupby("year"):
    inc = group["income"].values
    wth = group["wealth"].values

    gini_inc = gini(inc)
    gini_wth = gini(wth)
    top10_inc = top_share(inc, q=0.9)
    top10_wth = top_share(wth, q=0.9)

    summary_inequality.append({
        "year": year,
        "gini_income": gini_inc,
        "gini_wealth": gini_wth,
        "top10_share_income": top10_inc,
        "top10_share_wealth": top10_wth
    })

ineq_df = pd.DataFrame(summary_inequality).sort_values("year")
print("\nInequality summary by year:")
print(ineq_df)

# Save table
os.makedirs("tables", exist_ok=True)
ineq_df.to_csv(os.path.join("tables", "q2_inequality_income_wealth_by_year.csv"), index=False)

# Plot Gini over time
plt.figure(figsize=(8, 5))
plt.plot(ineq_df["year"], ineq_df["gini_income"], marker="o", label="Gini income")
plt.plot(ineq_df["year"], ineq_df["gini_wealth"], marker="o", label="Gini wealth")
plt.title("Gini coefficients over time: income vs wealth")
plt.xlabel("Year")
plt.ylabel("Gini")
plt.legend()
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig(os.path.join("figures", "q2_gini_over_time.png"))
plt.close()

# Plot top 10% share over time
plt.figure(figsize=(8, 5))
plt.plot(ineq_df["year"], ineq_df["top10_share_income"], marker="o", label="Top 10% share income")
plt.plot(ineq_df["year"], ineq_df["top10_share_wealth"], marker="o", label="Top 10% share wealth")
plt.title("Top 10% share over time: income vs wealth")
plt.xlabel("Year")
plt.ylabel("Share of total")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join("figures", "q2_top10_share_over_time.png"))
plt.close()

print("Q2: Inequality tables and plots saved in tables/ and figures/")

# 5. QUESTION 3: JOINT DISTRIBUTION & CORRELATION

# Overall correlation
corr_pearson = df[["log_income", "log_wealth"]].corr(method="pearson").iloc[0, 1]
corr_spearman = df[["log_income", "log_wealth"]].corr(method="spearman").iloc[0, 1]

print("\nQ3: Overall correlations between log income and log wealth:")
print(f"Pearson:  {corr_pearson:.3f}")
print(f"Spearman: {corr_spearman:.3f}")

# Correlation by year
corr_by_year = []
for year, group in df.groupby("year"):
    pear = group[["log_income", "log_wealth"]].corr(method="pearson").iloc[0, 1]
    spear = group[["log_income", "log_wealth"]].corr(method="spearman").iloc[0, 1]
    corr_by_year.append({
        "year": year,
        "pearson": pear,
        "spearman": spear
    })

corr_df = pd.DataFrame(corr_by_year).sort_values("year")
print("\nCorrelations by year:")
print(corr_df)

corr_df.to_csv(os.path.join("tables", "q3_corr_income_wealth_by_year.csv"), index=False)

# 2D density (joint distribution) pooled
plt.figure(figsize=(7, 6))
sns.kdeplot(
    data=df,
    x="log_income",
    y="log_wealth",
    fill=True,
    thresh=0.05,
    levels=50,
    cmap="mako"
)
plt.title("Joint density: log income vs log wealth (pooled)")
plt.tight_layout()
plt.savefig(os.path.join("figures", "q3_joint_kde_log_income_wealth_pooled.png"))
plt.close()

# Optional: joint plot for a specific year (e.g., 1999 and 2021)
for yr in [1999, 2021]:
    sub = df[df["year"] == yr]
    if sub.empty:
        continue
    plt.figure(figsize=(7, 6))
    sns.kdeplot(
        data=sub,
        x="log_income",
        y="log_wealth",
        fill=True,
        thresh=0.05,
        levels=50,
        cmap="viridis"
    )
    plt.title(f"Joint density: log income vs log wealth ({yr})")
    plt.tight_layout()
    plt.savefig(os.path.join("figures", f"q3_joint_kde_log_income_wealth_{yr}.png"))
    plt.close()

print("Q3: Joint distribution plots and correlation tables saved.")
print("\nDone with Group 1 (Distributions & Inequality).")