# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

"""
============================================================
  SkillCraft Technology - Task 01
  House Price Prediction using Linear Regression
  Dataset: House Prices - Advanced Regression Techniques
============================================================

Features used:
  - GrLivArea   : Above grade (ground) living area square feet
  - TotalBsmtSF : Total square feet of basement area
  - 1stFlrSF    : First Floor square feet
  - BedroomAbvGr: Bedrooms above grade
  - FullBath    : Full bathrooms above grade
  - HalfBath    : Half baths above grade
  - BsmtFullBath: Basement full bathrooms
  - TotRmsAbvGrd: Total rooms above grade
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend – saves PNGs
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, mean_absolute_percentage_error)
from sklearn.pipeline import Pipeline
from scipy import stats

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 0.  PATHS
# ─────────────────────────────────────────────────────────────
BASE_DIR    = r"c:\Users\sbhar\OneDrive\Documents\internship_tasks11"
DATA_DIR    = os.path.join(BASE_DIR, "house-prices-advanced-regression-techniques")
TRAIN_CSV   = os.path.join(DATA_DIR, "train.csv")
TEST_CSV    = os.path.join(DATA_DIR, "test.csv")
OUTPUT_DIR  = os.path.join(BASE_DIR, "ml_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# 1.  COLOUR PALETTE  (professional dark theme)
# ─────────────────────────────────────────────────────────────
PALETTE = {
    "bg":        "#0f1117",
    "surface":   "#1a1d2e",
    "card":      "#242840",
    "accent1":   "#7c6af7",
    "accent2":   "#f97a6e",
    "accent3":   "#4ecdc4",
    "accent4":   "#ffd166",
    "text":      "#e2e8f0",
    "subtext":   "#94a3b8",
    "grid":      "#2d3148",
}

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["surface"],
    "axes.edgecolor":    PALETTE["grid"],
    "axes.labelcolor":   PALETTE["text"],
    "xtick.color":       PALETTE["subtext"],
    "ytick.color":       PALETTE["subtext"],
    "text.color":        PALETTE["text"],
    "grid.color":        PALETTE["grid"],
    "grid.linewidth":    0.6,
    "font.family":       "DejaVu Sans",
    "axes.titlesize":    13,
    "axes.labelsize":    11,
})

def save_fig(name: str):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["bg"], edgecolor="none")
    plt.close("all")
    print(f"  [OK]  Saved -> {path}")

# -------------------------------------------------------------
# 2.  LOAD & INSPECT
# -------------------------------------------------------------
print("\n" + "="*60)
print("  STEP 1 -- Loading Data")
print("="*60)

train_df = pd.read_csv(TRAIN_CSV)
test_df  = pd.read_csv(TEST_CSV)

print(f"  Training rows  : {train_df.shape[0]:,}  |  cols: {train_df.shape[1]}")
print(f"  Test rows      : {test_df.shape[0]:,}  |  cols: {test_df.shape[1]}")

# -------------------------------------------------------------
# 3.  FEATURE SELECTION
# -------------------------------------------------------------
# Primary task features (sq-footage + bedrooms + bathrooms)
SQFT_FEATURES = ["GrLivArea", "TotalBsmtSF", "1stFlrSF"]
ROOM_FEATURES = ["BedroomAbvGr", "FullBath", "HalfBath",
                  "BsmtFullBath", "TotRmsAbvGrd"]
ALL_FEATURES  = SQFT_FEATURES + ROOM_FEATURES
TARGET        = "SalePrice"

print("\n  Features used:")
for f in ALL_FEATURES:
    print(f"    • {f}")

# -------------------------------------------------------------
# 4.  CLEANING / MISSING VALUE HANDLING
# -------------------------------------------------------------
print("\n" + "="*60)
print("  STEP 2 -- Data Cleaning")
print("="*60)

working = train_df[ALL_FEATURES + [TARGET]].copy()

missing_before = working.isnull().sum()
print("\n  Missing values before cleaning:")
print(missing_before[missing_before > 0].to_string() if missing_before.sum() > 0
      else "  None found [OK]")

# Impute numeric with median
for col in ALL_FEATURES:
    med = working[col].median()
    nans = working[col].isna().sum()
    if nans > 0:
        working[col].fillna(med, inplace=True)
        print(f"    Imputed {nans} NaN in '{col}' with median={med:.1f}")

# Drop rows where target is missing
working.dropna(subset=[TARGET], inplace=True)

print(f"\n  Clean dataset shape: {working.shape}")

# -------------------------------------------------------------
# 5.  OUTLIER REMOVAL  (IQR-based on target)
# -------------------------------------------------------------
Q1, Q3 = working[TARGET].quantile(0.01), working[TARGET].quantile(0.99)
iqr     = Q3 - Q1
lower, upper = Q1 - 1.5*iqr, Q3 + 1.5*iqr
before_len   = len(working)
working = working[(working[TARGET] >= lower) & (working[TARGET] <= upper)]
print(f"\n  Outlier removal: {before_len - len(working)} rows removed  "
      f"| {len(working)} remaining")

# Also cap extreme GrLivArea values
gla_99 = working["GrLivArea"].quantile(0.99)
working = working[working["GrLivArea"] <= gla_99]

# -------------------------------------------------------------
# 6.  EXPLORATORY DATA ANALYSIS
# -------------------------------------------------------------
print("\n" + "="*60)
print("  STEP 3 -- Exploratory Data Analysis")
print("="*60)

# ── 6a. Target distribution ─────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("House Sale Price Distribution", fontsize=16,
             color=PALETTE["text"], fontweight="bold", y=1.02)

axes[0].hist(working[TARGET], bins=50, color=PALETTE["accent1"],
             alpha=0.85, edgecolor=PALETTE["bg"], linewidth=0.5)
axes[0].set_title("Raw Sale Price")
axes[0].set_xlabel("Sale Price ($)")
axes[0].set_ylabel("Frequency")
axes[0].grid(axis="y", alpha=0.4)
mu, sd = working[TARGET].mean(), working[TARGET].std()
axes[0].axvline(mu, color=PALETTE["accent4"], linewidth=2,
                linestyle="--", label=f"Mean: ${mu:,.0f}")
axes[0].legend(labelcolor=PALETTE["text"])

log_price = np.log1p(working[TARGET])
axes[1].hist(log_price, bins=50, color=PALETTE["accent3"],
             alpha=0.85, edgecolor=PALETTE["bg"], linewidth=0.5)
axes[1].set_title("Log-Transformed Sale Price")
axes[1].set_xlabel("log(Sale Price + 1)")
axes[1].set_ylabel("Frequency")
axes[1].grid(axis="y", alpha=0.4)

for ax in axes:
    ax.set_facecolor(PALETTE["surface"])
fig.tight_layout()
save_fig("01_target_distribution.png")

# ── 6b. Correlation heatmap ──────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
corr = working[ALL_FEATURES + [TARGET]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(250, 10, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, annot=True, fmt=".2f",
            linewidths=0.5, linecolor=PALETTE["bg"],
            ax=ax, cbar_kws={"shrink": 0.8},
            annot_kws={"size": 9})
ax.set_title("Feature Correlation Matrix", fontsize=15,
             fontweight="bold", pad=15, color=PALETTE["text"])
ax.tick_params(axis="x", rotation=40, labelsize=9)
ax.tick_params(axis="y", rotation=0,  labelsize=9)
fig.tight_layout()
save_fig("02_correlation_heatmap.png")

# ── 6c. Feature vs SalePrice scatter grid ───────────────────
fig = plt.figure(figsize=(16, 12))
fig.patch.set_facecolor(PALETTE["bg"])
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

colors = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"],
          PALETTE["accent4"], "#e879f9", "#34d399", "#f59e0b",
          "#60a5fa", "#f87171"]

for idx, feat in enumerate(ALL_FEATURES):
    ax = fig.add_subplot(gs[idx // 3, idx % 3])
    ax.set_facecolor(PALETTE["surface"])
    ax.scatter(working[feat], working[TARGET],
               alpha=0.35, s=12, color=colors[idx], edgecolors="none")
    # regression line
    m, b, r, p, _ = stats.linregress(working[feat], working[TARGET])
    x_range = np.linspace(working[feat].min(), working[feat].max(), 200)
    ax.plot(x_range, m*x_range + b, color="white", linewidth=1.5,
            linestyle="--", alpha=0.8)
    ax.set_xlabel(feat, fontsize=9)
    ax.set_ylabel("SalePrice", fontsize=9)
    ax.set_title(f"{feat}  (r={r:.2f})", fontsize=10, color=colors[idx])
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=8)

fig.suptitle("Feature vs Sale Price — Scatter Plots with Regression Lines",
             fontsize=14, fontweight="bold", color=PALETTE["text"], y=1.01)
save_fig("03_scatter_features.png")

# ── 6d. Bedroom / bathroom box plots ────────────────────────
cat_feats = ["BedroomAbvGr", "FullBath", "HalfBath", "BsmtFullBath"]
fig, axes = plt.subplots(1, 4, figsize=(18, 6))
fig.patch.set_facecolor(PALETTE["bg"])
fig.suptitle("Sale Price by Room Count", fontsize=15,
             fontweight="bold", color=PALETTE["text"])

for i, feat in enumerate(cat_feats):
    ax = axes[i]
    ax.set_facecolor(PALETTE["surface"])
    groups   = [grp[TARGET].values for _, grp in working.groupby(feat)]
    labels   = sorted(working[feat].unique())
    bp = ax.boxplot(groups, patch_artist=True, notch=False,
                    tick_labels=labels, showfliers=False,
                    medianprops=dict(color=PALETTE["accent4"], linewidth=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for whisker in bp["whiskers"]:
        whisker.set_color(PALETTE["subtext"])
    for cap in bp["caps"]:
        cap.set_color(PALETTE["subtext"])
    ax.set_title(feat, fontsize=11, color=PALETTE["accent3"])
    ax.set_xlabel("Count", fontsize=9)
    ax.set_ylabel("Sale Price ($)", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(labelsize=9)

fig.tight_layout()
save_fig("04_boxplots_rooms.png")

# -------------------------------------------------------------
# 7.  TRAIN / TEST SPLIT
# -------------------------------------------------------------
print("\n" + "="*60)
print("  STEP 4 -- Train / Test Split  (80 / 20)")
print("="*60)

X = working[ALL_FEATURES]
y = working[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42)

print(f"  Training samples : {X_train.shape[0]:,}")
print(f"  Test samples     : {X_test.shape[0]:,}")

# -------------------------------------------------------------
# 8.  BUILD & TRAIN MODELS
# -------------------------------------------------------------
print("\n" + "="*60)
print("  STEP 5 -- Model Training")
print("="*60)

models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LinearRegression())
    ]),
    "Ridge Regression (α=10)": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  Ridge(alpha=10))
    ]),
    "Lasso Regression (α=100)": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  Lasso(alpha=100, max_iter=10000))
    ]),
}

results = {}
kf      = KFold(n_splits=5, shuffle=True, random_state=42)

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    y_pred_tr = pipe.predict(X_train)
    y_pred_te = pipe.predict(X_test)

    cv_scores = cross_val_score(pipe, X_train, y_train,
                                cv=kf, scoring="r2")

    results[name] = {
        "pipe":         pipe,
        "y_pred_train": y_pred_tr,
        "y_pred_test":  y_pred_te,
        "train_r2":     r2_score(y_train, y_pred_tr),
        "test_r2":      r2_score(y_test,  y_pred_te),
        "mae":          mean_absolute_error(y_test, y_pred_te),
        "rmse":         np.sqrt(mean_squared_error(y_test, y_pred_te)),
        "mape":         mean_absolute_percentage_error(y_test, y_pred_te)*100,
        "cv_mean":      cv_scores.mean(),
        "cv_std":       cv_scores.std(),
    }

    print(f"\n  --- {name} ---")
    print(f"    Train R2   : {results[name]['train_r2']:.4f}")
    print(f"    Test  R2   : {results[name]['test_r2']:.4f}")
    print(f"    Test  MAE  : ${results[name]['mae']:,.0f}")
    print(f"    Test  RMSE : ${results[name]['rmse']:,.0f}")
    print(f"    Test  MAPE : {results[name]['mape']:.2f}%")
    print(f"    CV R2 (5K) : {results[name]['cv_mean']:.4f} +/- {results[name]['cv_std']:.4f}")

# -------------------------------------------------------------
# 9.  DETAILED FOCUS — Linear Regression
# -------------------------------------------------------------
lr_result = results["Linear Regression"]
lr_pipe   = lr_result["pipe"]

# Coefficients
coefs    = lr_pipe.named_steps["model"].coef_
intercept = lr_pipe.named_steps["model"].intercept_
coef_df  = pd.DataFrame({
    "Feature":     ALL_FEATURES,
    "Coefficient": coefs
}).sort_values("Coefficient", ascending=False)

print("\n" + "="*60)
print("  STEP 6 -- Linear Regression Coefficients")
print("="*60)
print(f"\n  Intercept : ${intercept:,.2f}\n")
print(coef_df.to_string(index=False))

# -------------------------------------------------------------
# 10.  VISUALISATIONS — Model Results
# -------------------------------------------------------------

# ── 10a. Model comparison bar chart ─────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 6))
fig.patch.set_facecolor(PALETTE["bg"])
fig.suptitle("Model Performance Comparison", fontsize=15,
             fontweight="bold", color=PALETTE["text"])

model_names_short = ["Linear\nRegression", "Ridge\n(α=10)", "Lasso\n(α=100)"]
bar_metrics = {
    "Test R2"  : ("test_r2", PALETTE["accent1"]),
    "CV R2 (5-Fold)": ("cv_mean", PALETTE["accent3"]),
}
bar_metrics2 = {
    "MAE ($K)"  : ("mae", PALETTE["accent2"]),
    "RMSE ($K)" : ("rmse", PALETTE["accent4"]),
}

r2_vals  = [results[k]["test_r2"]  for k in results]
cv_vals  = [results[k]["cv_mean"]  for k in results]
mae_vals = [results[k]["mae"]/1000 for k in results]
rmse_vals= [results[k]["rmse"]/1000 for k in results]

x = np.arange(3)
w = 0.35

axes[0].set_facecolor(PALETTE["surface"])
axes[0].bar(x - w/2, r2_vals,  w, label="Test R2",  color=PALETTE["accent1"], alpha=0.85)
axes[0].bar(x + w/2, cv_vals,  w, label="CV R2 (5K)",color=PALETTE["accent3"], alpha=0.85)
axes[0].set_xticks(x); axes[0].set_xticklabels(model_names_short, fontsize=9)
axes[0].set_ylabel("R2 Score"); axes[0].set_title("R2 Scores")
axes[0].legend(labelcolor=PALETTE["text"], fontsize=9)
axes[0].set_ylim(0, 1); axes[0].grid(axis="y", alpha=0.4)
for i, v in enumerate(r2_vals):
    axes[0].text(i-w/2, v+0.01, f"{v:.3f}", ha="center", fontsize=8, color=PALETTE["text"])
for i, v in enumerate(cv_vals):
    axes[0].text(i+w/2, v+0.01, f"{v:.3f}", ha="center", fontsize=8, color=PALETTE["text"])

axes[1].set_facecolor(PALETTE["surface"])
axes[1].bar(x - w/2, mae_vals,  w, label="MAE ($K)",  color=PALETTE["accent2"], alpha=0.85)
axes[1].bar(x + w/2, rmse_vals, w, label="RMSE ($K)", color=PALETTE["accent4"], alpha=0.85)
axes[1].set_xticks(x); axes[1].set_xticklabels(model_names_short, fontsize=9)
axes[1].set_ylabel("Error ($K)"); axes[1].set_title("Error Metrics ($K)")
axes[1].legend(labelcolor=PALETTE["text"], fontsize=9)
axes[1].grid(axis="y", alpha=0.4)
for i, v in enumerate(mae_vals):
    axes[1].text(i-w/2, v+0.3, f"{v:.1f}", ha="center", fontsize=8, color=PALETTE["text"])
for i, v in enumerate(rmse_vals):
    axes[1].text(i+w/2, v+0.3, f"{v:.1f}", ha="center", fontsize=8, color=PALETTE["text"])

mape_vals = [results[k]["mape"] for k in results]
axes[2].set_facecolor(PALETTE["surface"])
bars = axes[2].bar(model_names_short, mape_vals,
                   color=[PALETTE["accent1"], PALETTE["accent3"], PALETTE["accent2"]],
                   alpha=0.85)
axes[2].set_ylabel("MAPE (%)"); axes[2].set_title("MAPE (%)")
axes[2].grid(axis="y", alpha=0.4)
for bar, v in zip(bars, mape_vals):
    axes[2].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height()+0.2, f"{v:.2f}%",
                 ha="center", fontsize=9, color=PALETTE["text"])

fig.tight_layout()
save_fig("05_model_comparison.png")

# ── 10b. Actual vs Predicted ─────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor(PALETTE["bg"])
fig.suptitle("Actual vs Predicted Sale Price", fontsize=15,
             fontweight="bold", color=PALETTE["text"])

for i, (name, res) in enumerate(results.items()):
    ax = axes[i]
    ax.set_facecolor(PALETTE["surface"])
    ax.scatter(y_test, res["y_pred_test"],
               alpha=0.45, s=20, color=colors[i], edgecolors="none")
    mn = min(y_test.min(), res["y_pred_test"].min())
    mx = max(y_test.max(), res["y_pred_test"].max())
    ax.plot([mn, mx], [mn, mx], "--", color=PALETTE["accent4"],
            linewidth=1.5, label="Perfect Prediction")
    ax.set_xlabel("Actual Sale Price ($)")
    ax.set_ylabel("Predicted Sale Price ($)")
    ax.set_title(f"{name}\nR2 = {res['test_r2']:.4f}")
    ax.legend(fontsize=8, labelcolor=PALETTE["text"])
    ax.grid(alpha=0.3)

fig.tight_layout()
save_fig("06_actual_vs_predicted.png")

# ── 10c. Residual analysis ───────────────────────────────────
lr_resid = y_test.values - lr_result["y_pred_test"]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor(PALETTE["bg"])
fig.suptitle("Residual Analysis — Linear Regression", fontsize=15,
             fontweight="bold", color=PALETTE["text"])

# Residuals vs Predicted
axes[0].set_facecolor(PALETTE["surface"])
axes[0].scatter(lr_result["y_pred_test"], lr_resid,
                alpha=0.45, s=20, color=PALETTE["accent1"], edgecolors="none")
axes[0].axhline(0, color=PALETTE["accent4"], linewidth=1.5, linestyle="--")
axes[0].set_xlabel("Predicted Sale Price ($)")
axes[0].set_ylabel("Residuals ($)")
axes[0].set_title("Residuals vs Predicted")
axes[0].grid(alpha=0.3)

# Residual distribution
axes[1].set_facecolor(PALETTE["surface"])
axes[1].hist(lr_resid, bins=40, color=PALETTE["accent3"],
             alpha=0.8, edgecolor=PALETTE["bg"])
axes[1].set_xlabel("Residual ($)")
axes[1].set_ylabel("Frequency")
axes[1].set_title("Residual Distribution")
axes[1].axvline(0, color=PALETTE["accent4"], linewidth=1.5, linestyle="--")
axes[1].grid(axis="y", alpha=0.3)

# Q-Q Plot
axes[2].set_facecolor(PALETTE["surface"])
(osm, osr), (slope, intercept_qq, r_qq) = stats.probplot(lr_resid)
axes[2].scatter(osm, osr, alpha=0.5, s=18,
                color=PALETTE["accent2"], edgecolors="none")
axes[2].plot(osm, slope*np.array(osm) + intercept_qq,
             color=PALETTE["accent4"], linewidth=2, linestyle="--")
axes[2].set_xlabel("Theoretical Quantiles")
axes[2].set_ylabel("Sample Quantiles")
axes[2].set_title(f"Q-Q Plot  (R={r_qq:.3f})")
axes[2].grid(alpha=0.3)

fig.tight_layout()
save_fig("07_residual_analysis.png")

# ── 10d. Feature Importance (coefficients) ───────────────────
fig, ax = plt.subplots(figsize=(10, 6))
ax.set_facecolor(PALETTE["surface"])
fig.patch.set_facecolor(PALETTE["bg"])

sorted_coef = coef_df.sort_values("Coefficient")
bar_colors  = [PALETTE["accent2"] if v < 0 else PALETTE["accent1"]
               for v in sorted_coef["Coefficient"]]
bars = ax.barh(sorted_coef["Feature"], sorted_coef["Coefficient"],
               color=bar_colors, alpha=0.85, edgecolor=PALETTE["bg"])
ax.axvline(0, color=PALETTE["subtext"], linewidth=1, linestyle="--")
ax.set_xlabel("Coefficient Value (Standardized Features)")
ax.set_title("Linear Regression — Feature Coefficients\n"
             "(Magnitude = Impact on Price)", fontsize=13,
             fontweight="bold", color=PALETTE["text"])
ax.grid(axis="x", alpha=0.3)

for bar, (_, row) in zip(bars, sorted_coef.iterrows()):
    val = row["Coefficient"]
    ax.text(val + 500 if val >= 0 else val - 500,
            bar.get_y() + bar.get_height()/2,
            f"${val:,.0f}", va="center", fontsize=9,
            color=PALETTE["text"],
            ha="left" if val >= 0 else "right")

fig.tight_layout()
save_fig("08_feature_coefficients.png")

# ── 10e. Learning Curve ──────────────────────────────────────
from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    models["Linear Regression"], X, y,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5, scoring="r2", n_jobs=-1)

train_mean = train_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
val_mean   = val_scores.mean(axis=1)
val_std    = val_scores.std(axis=1)

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_facecolor(PALETTE["surface"])
fig.patch.set_facecolor(PALETTE["bg"])

ax.plot(train_sizes, train_mean, "o-",
        color=PALETTE["accent1"], linewidth=2, label="Training R2")
ax.fill_between(train_sizes,
                train_mean - train_std, train_mean + train_std,
                color=PALETTE["accent1"], alpha=0.2)
ax.plot(train_sizes, val_mean, "s-",
        color=PALETTE["accent3"], linewidth=2, label="Validation R2")
ax.fill_between(train_sizes,
                val_mean - val_std, val_mean + val_std,
                color=PALETTE["accent3"], alpha=0.2)

ax.set_xlabel("Training Set Size")
ax.set_ylabel("R2 Score")
ax.set_title("Learning Curve — Linear Regression", fontsize=13,
             fontweight="bold", color=PALETTE["text"])
ax.legend(labelcolor=PALETTE["text"])
ax.grid(alpha=0.3)
ax.set_ylim(0, 1)

fig.tight_layout()
save_fig("09_learning_curve.png")

# ── 10f. Prediction Error Distribution ──────────────────────
pct_errors = ((lr_result["y_pred_test"] - y_test.values)
              / y_test.values * 100)

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_facecolor(PALETTE["surface"])
fig.patch.set_facecolor(PALETTE["bg"])

ax.hist(pct_errors, bins=40, color=PALETTE["accent1"],
        alpha=0.8, edgecolor=PALETTE["bg"])
ax.axvline(0,  color=PALETTE["accent4"], linewidth=2,
           linestyle="--", label="Zero Error")
ax.axvline(pct_errors.mean(), color=PALETTE["accent2"],
           linewidth=2, linestyle="-",
           label=f"Mean Error: {pct_errors.mean():.1f}%")
ax.set_xlabel("Percentage Error (%)")
ax.set_ylabel("Frequency")
ax.set_title("Prediction Error Distribution (% Error)\nLinear Regression",
             fontsize=13, fontweight="bold", color=PALETTE["text"])
ax.legend(labelcolor=PALETTE["text"])
ax.grid(axis="y", alpha=0.3)

# Annotation boxes
within_10 = (np.abs(pct_errors) <= 10).mean() * 100
within_20 = (np.abs(pct_errors) <= 20).mean() * 100
ax.text(0.97, 0.95,
        f"Within ±10%: {within_10:.1f}%\nWithin ±20%: {within_20:.1f}%",
        transform=ax.transAxes, fontsize=10,
        va="top", ha="right", color=PALETTE["text"],
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor=PALETTE["card"], alpha=0.8))

fig.tight_layout()
save_fig("10_prediction_error_dist.png")

# -------------------------------------------------------------
# 11.  TEST SET PREDICTIONS  (Kaggle submission style)
# -------------------------------------------------------------
print("\n" + "="*60)
print("  STEP 7 -- Generating Test Set Predictions")
print("="*60)

test_working = test_df[ALL_FEATURES].copy()
for col in ALL_FEATURES:
    med = train_df[col].median()
    test_working[col] = test_working[col].fillna(med)   # Pandas 2.0+ fix

# Final safety: fill any remaining NaNs with column medians
test_working = test_working.fillna(test_working.median(numeric_only=True))

lr_predictions = lr_pipe.predict(test_working)
submission_df  = pd.DataFrame({
    "Id":        test_df["Id"],
    "SalePrice": np.maximum(lr_predictions, 0)  # no negative prices
})

sub_path = os.path.join(OUTPUT_DIR, "submission_linear_regression.csv")
submission_df.to_csv(sub_path, index=False)
print(f"  [OK]  Submission saved -> {sub_path}")
print(f"  Predicted price range: ${submission_df['SalePrice'].min():,.0f}"
      f" — ${submission_df['SalePrice'].max():,.0f}")
print(f"  Predicted price mean : ${submission_df['SalePrice'].mean():,.0f}")

# -------------------------------------------------------------
# 12.  FINAL SUMMARY DASHBOARD
# -------------------------------------------------------------
fig = plt.figure(figsize=(16, 10))
fig.patch.set_facecolor(PALETTE["bg"])

# Layout: 2 rows x 3 cols
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── Tile 1: Metrics summary table ───────────────────────────
ax_tbl = fig.add_subplot(gs[0, 0])
ax_tbl.set_facecolor(PALETTE["card"])
ax_tbl.axis("off")

lr_r = results["Linear Regression"]
summary_data = [
    ["Metric", "Value"],
    ["Algorithm",     "Linear Regression"],
    ["Features",      str(len(ALL_FEATURES))],
    ["Train samples", f"{len(X_train):,}"],
    ["Test samples",  f"{len(X_test):,}"],
    ["Train R2",      f"{lr_r['train_r2']:.4f}"],
    ["Test R2",       f"{lr_r['test_r2']:.4f}"],
    ["CV R2 (5-fold)",f"{lr_r['cv_mean']:.4f} +/- {lr_r['cv_std']:.4f}"],
    ["MAE",           f"${lr_r['mae']:,.0f}"],
    ["RMSE",          f"${lr_r['rmse']:,.0f}"],
    ["MAPE",          f"{lr_r['mape']:.2f}%"],
]
tbl = ax_tbl.table(cellText=summary_data[1:], colLabels=summary_data[0],
                   loc="center", cellLoc="left")
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.5)
for (r, c), cell in tbl.get_celld().items():
    cell.set_facecolor(PALETTE["card"] if r % 2 == 0 else PALETTE["surface"])
    cell.set_edgecolor(PALETTE["grid"])
    cell.set_text_props(color=PALETTE["text"])
    if r == 0:
        cell.set_facecolor(PALETTE["accent1"])
        cell.set_text_props(color="white", fontweight="bold")
ax_tbl.set_title("Summary — Linear Regression", fontsize=10,
                 fontweight="bold", color=PALETTE["text"], pad=10)

# ── Tile 2: Actual vs Predicted ──────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor(PALETTE["surface"])
ax2.scatter(y_test, lr_r["y_pred_test"],
            alpha=0.45, s=15, color=PALETTE["accent1"], edgecolors="none")
mn, mx = y_test.min(), y_test.max()
ax2.plot([mn, mx], [mn, mx], "--", color=PALETTE["accent4"], linewidth=1.5)
ax2.set_xlabel("Actual Price ($)"); ax2.set_ylabel("Predicted Price ($)")
ax2.set_title("Actual vs Predicted", fontsize=10, color=PALETTE["text"])
ax2.grid(alpha=0.3)

# ── Tile 3: Residuals ────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_facecolor(PALETTE["surface"])
ax3.hist(lr_resid, bins=35, color=PALETTE["accent3"],
         alpha=0.8, edgecolor=PALETTE["bg"])
ax3.axvline(0, color=PALETTE["accent4"], linewidth=1.5, linestyle="--")
ax3.set_xlabel("Residuals ($)"); ax3.set_ylabel("Count")
ax3.set_title("Residual Distribution", fontsize=10, color=PALETTE["text"])
ax3.grid(axis="y", alpha=0.3)

# ── Tile 4: Feature Coefficients ────────────────────────────
ax4 = fig.add_subplot(gs[1, 0:2])
ax4.set_facecolor(PALETTE["surface"])
sorted2 = coef_df.sort_values("Coefficient")
bar_c   = [PALETTE["accent2"] if v < 0 else PALETTE["accent1"]
           for v in sorted2["Coefficient"]]
ax4.barh(sorted2["Feature"], sorted2["Coefficient"],
         color=bar_c, alpha=0.85, edgecolor=PALETTE["bg"])
ax4.axvline(0, color=PALETTE["subtext"], linewidth=1, linestyle="--")
ax4.set_xlabel("Coefficient Value")
ax4.set_title("Feature Coefficients", fontsize=10, color=PALETTE["text"])
ax4.grid(axis="x", alpha=0.3)
ax4.tick_params(labelsize=8)

# ── Tile 5: Model R2 Comparison ──────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
ax5.set_facecolor(PALETTE["surface"])
names_short = ["Linear\nReg.", "Ridge\n(α=10)", "Lasso\n(α=100)"]
r2_list     = [results[k]["test_r2"] for k in results]
bar_colors_r= [PALETTE["accent1"], PALETTE["accent3"], PALETTE["accent2"]]
bars5 = ax5.bar(names_short, r2_list, color=bar_colors_r, alpha=0.85)
ax5.set_ylim(0, 1); ax5.set_ylabel("Test R2")
ax5.set_title("Model Test R2 Comparison", fontsize=10, color=PALETTE["text"])
ax5.grid(axis="y", alpha=0.3)
for b, v in zip(bars5, r2_list):
    ax5.text(b.get_x() + b.get_width()/2, v + 0.01,
             f"{v:.3f}", ha="center", fontsize=9, color=PALETTE["text"])

fig.suptitle("House Price Prediction — Linear Regression Dashboard",
             fontsize=16, fontweight="bold", color=PALETTE["text"], y=1.01)
save_fig("00_dashboard.png")

# -------------------------------------------------------------
# 13.  FINAL PRINT SUMMARY
# -------------------------------------------------------------
print("\n" + "="*60)
print("  FINAL SUMMARY")
print("="*60)
print(f"""
  Algorithm      : Linear Regression  (+ Ridge & Lasso compared)
  Features       : {len(ALL_FEATURES)} features
                   Square Footage: {', '.join(SQFT_FEATURES)}
                   Rooms/Baths   : {', '.join(ROOM_FEATURES)}

  ┌─────────────────────────────────────────┐
  │  Train R²   : {lr_r['train_r2']:.4f}                          │
  │  Test  R²   : {lr_r['test_r2']:.4f}                          │
  │  CV R² (5K) : {lr_r['cv_mean']:.4f} ± {lr_r['cv_std']:.4f}              │
  │  MAE        : ${lr_r['mae']:>10,.0f}                     │
  │  RMSE       : ${lr_r['rmse']:>10,.0f}                     │
  │  MAPE       : {lr_r['mape']:>9.2f}%                     │
  └─────────────────────────────────────────┘

  Output files saved to:
    {OUTPUT_DIR}

  Plots generated:
    00_dashboard.png
    01_target_distribution.png
    02_correlation_heatmap.png
    03_scatter_features.png
    04_boxplots_rooms.png
    05_model_comparison.png
    06_actual_vs_predicted.png
    07_residual_analysis.png
    08_feature_coefficients.png
    09_learning_curve.png
    10_prediction_error_dist.png
    submission_linear_regression.csv
""")
print("  ✅  All done!")
