# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

"""
================================================================
  SkillCraft Technology - Task 01  |  HIGH-LEVEL EDITION
  House Price Prediction - Advanced ML Pipeline
  Dataset: House Prices - Advanced Regression Techniques
================================================================
  Pipeline stages:
    1.  Full dataset load (81 features, 1460 rows)
    2.  Advanced feature engineering (20+ new features)
    3.  Preprocessing: imputation, encoding, scaling, log-transform
    4.  8 Models: LR, Ridge, Lasso, ElasticNet, RF, GBM, XGB, LGB
    5.  Hyperparameter tuning (RandomizedSearchCV)
    6.  Stacking Ensemble
    7.  SHAP interpretability analysis
    8.  15+ Premium visualizations
    9.  Kaggle-style submission
================================================================
"""

# ── Standard library ───────────────────────────────────────────
import os, warnings, time
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import boxcox1p
from scipy.stats import boxcox_normmax

# ── Matplotlib (non-interactive) ───────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# ── Sklearn core ───────────────────────────────────────────────
from sklearn.linear_model import (LinearRegression, Ridge, Lasso,
                                   ElasticNet, HuberRegressor)
from sklearn.ensemble import (RandomForestRegressor,
                               GradientBoostingRegressor,
                               StackingRegressor, VotingRegressor)
from sklearn.svm import SVR
from sklearn.preprocessing import (StandardScaler, RobustScaler,
                                    LabelEncoder, PowerTransformer)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import (train_test_split, cross_val_score,
                                      KFold, RandomizedSearchCV,
                                      learning_curve)
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                              r2_score, mean_absolute_percentage_error)
from sklearn.inspection import permutation_importance

# ── Optional boosting libs ─────────────────────────────────────
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[WARN] xgboost not found - skipping XGBRegressor")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("[WARN] lightgbm not found - skipping LGBMRegressor")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("[WARN] shap not found - skipping SHAP analysis")

warnings.filterwarnings("ignore")
t_start = time.time()

# ================================================================
# 0.  PATHS & PALETTE
# ================================================================
BASE_DIR   = r"c:\Users\sbhar\OneDrive\Documents\internship_tasks11"
DATA_DIR   = os.path.join(BASE_DIR, "house-prices-advanced-regression-techniques")
OUTPUT_DIR = os.path.join(BASE_DIR, "ml_output_advanced")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE = {
    "bg":      "#080c14", "surface": "#0d1117", "card":    "#161b22",
    "border":  "#21262d", "accent1": "#58a6ff", "accent2": "#ff7b72",
    "accent3": "#3fb950", "accent4": "#d2a679", "accent5": "#a5d6ff",
    "purple":  "#bc8cff", "pink":    "#ff79c6", "yellow":  "#e3b341",
    "text":    "#f0f6fc", "subtext": "#8b949e", "grid":    "#1f2937",
}

MODEL_COLORS = {
    "Linear Regression": "#58a6ff",
    "Ridge":             "#ff7b72",
    "Lasso":             "#3fb950",
    "ElasticNet":        "#d2a679",
    "Random Forest":     "#bc8cff",
    "Gradient Boosting": "#ff79c6",
    "XGBoost":           "#e3b341",
    "LightGBM":          "#a5d6ff",
    "Stacking Ensemble": "#ffffff",
}

plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],   "axes.facecolor":  PALETTE["surface"],
    "axes.edgecolor":   PALETTE["border"],"axes.labelcolor": PALETTE["text"],
    "xtick.color":      PALETTE["subtext"],"ytick.color":    PALETTE["subtext"],
    "text.color":       PALETTE["text"],   "grid.color":     PALETTE["grid"],
    "grid.linewidth":   0.5,               "font.family":    "DejaVu Sans",
    "axes.titlesize":   12,                "axes.labelsize": 10,
    "legend.facecolor": PALETTE["card"],   "legend.edgecolor":PALETTE["border"],
})

PLOT_IDX = [0]
def save_fig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["bg"], edgecolor="none")
    plt.close("all")
    print(f"  [PLOT] {name}")

def section(title):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")

# ================================================================
# 1.  LOAD DATA
# ================================================================
section("STEP 1 -- Loading Dataset")

train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
test_ids = test["Id"]

print(f"  Train : {train.shape[0]:,} rows x {train.shape[1]} cols")
print(f"  Test  : {test.shape[0]:,} rows x {test.shape[1]} cols")
print(f"  Target: SalePrice  |  range ${train.SalePrice.min():,} - ${train.SalePrice.max():,}")

# ================================================================
# 2.  MERGE FOR UNIFIED PREPROCESSING
# ================================================================
y_train_raw = train["SalePrice"].copy()
y_train_log = np.log1p(y_train_raw)          # Kaggle metric = RMSLE

all_data = pd.concat([train.drop("SalePrice", axis=1),
                       test], ignore_index=True)
n_train  = len(train)
print(f"\n  Combined shape for preprocessing: {all_data.shape}")

# ================================================================
# 3.  ADVANCED FEATURE ENGINEERING
# ================================================================
section("STEP 2 -- Advanced Feature Engineering")

# 3a. Fill 'NA'-string categoricals (these are NOT missing, just no feature)
none_fill_cols = [
    "PoolQC","MiscFeature","Alley","Fence","FireplaceQu",
    "GarageType","GarageFinish","GarageQual","GarageCond",
    "BsmtQual","BsmtCond","BsmtExposure","BsmtFinType1","BsmtFinType2",
    "MasVnrType","MSSubClass"
]
for c in none_fill_cols:
    if c in all_data:
        all_data[c] = all_data[c].fillna("None")

# 3b. Fill numeric NaN with 0 (absence of feature)
zero_fill_cols = [
    "GarageYrBlt","GarageArea","GarageCars","BsmtFinSF1","BsmtFinSF2",
    "BsmtUnfSF","TotalBsmtSF","BsmtFullBath","BsmtHalfBath","MasVnrArea",
    "LotFrontage"
]
for c in zero_fill_cols:
    if c in all_data:
        all_data[c] = all_data[c].fillna(0)

# 3c. LotFrontage: fill by neighborhood median (better than global)
all_data["LotFrontage"] = all_data.groupby("Neighborhood")["LotFrontage"]\
    .transform(lambda x: x.fillna(x.median()))

# 3d. Remaining categoricals -> mode
cat_cols = all_data.select_dtypes("object").columns
for c in cat_cols:
    all_data[c] = all_data[c].fillna(all_data[c].mode()[0])

# 3e. Remaining numerics -> median
num_cols = all_data.select_dtypes(include=[np.number]).columns
for c in num_cols:
    all_data[c] = all_data[c].fillna(all_data[c].median())

print(f"  Remaining NaN after imputation: {all_data.isnull().sum().sum()}")

# ── NEW ENGINEERED FEATURES ──────────────────────────────────
print("\n  Creating engineered features...")

# Size features
all_data["TotalSF"]        = all_data["TotalBsmtSF"] + all_data["1stFlrSF"] + all_data["2ndFlrSF"]
all_data["TotalLivArea"]   = all_data["GrLivArea"] + all_data["TotalBsmtSF"]
all_data["TotalPorchSF"]   = (all_data["OpenPorchSF"] + all_data["EnclosedPorch"] +
                               all_data["3SsnPorch"]   + all_data["ScreenPorch"])
all_data["TotalBathrooms"] = (all_data["FullBath"] + 0.5*all_data["HalfBath"] +
                               all_data["BsmtFullBath"] + 0.5*all_data["BsmtHalfBath"])

# Age features
all_data["HouseAge"]       = all_data["YrSold"] - all_data["YearBuilt"]
all_data["RemodAge"]       = all_data["YrSold"] - all_data["YearRemodAdd"]
all_data["GarageAge"]      = all_data["YrSold"] - all_data["GarageYrBlt"].replace(0, np.nan)
all_data["GarageAge"]      = all_data["GarageAge"].fillna(all_data["GarageAge"].median())
all_data["IsNew"]          = (all_data["YearBuilt"] == all_data["YrSold"]).astype(int)
all_data["WasRemodeled"]   = (all_data["YearRemodAdd"] != all_data["YearBuilt"]).astype(int)

# Binary presence flags
all_data["HasPool"]        = (all_data["PoolArea"] > 0).astype(int)
all_data["HasGarage"]      = (all_data["GarageArea"] > 0).astype(int)
all_data["Has2ndFloor"]    = (all_data["2ndFlrSF"]  > 0).astype(int)
all_data["HasBasement"]    = (all_data["TotalBsmtSF"] > 0).astype(int)
all_data["HasFireplace"]   = (all_data["Fireplaces"] > 0).astype(int)
all_data["HasPorch"]       = (all_data["TotalPorchSF"] > 0).astype(int)

# Quality x Area interactions
all_data["QualArea"]       = all_data["OverallQual"] * all_data["GrLivArea"]
all_data["QualSF"]         = all_data["OverallQual"] * all_data["TotalSF"]
all_data["CondQual"]       = all_data["OverallQual"] * all_data["OverallCond"]

# Ratio features
all_data["LivAreaRatio"]   = all_data["GrLivArea"] / (all_data["LotArea"] + 1)
all_data["BasementRatio"]  = all_data["TotalBsmtSF"] / (all_data["GrLivArea"] + 1)
all_data["GarageRatio"]    = all_data["GarageArea"] / (all_data["TotalSF"] + 1)

eng_feats = ["TotalSF","TotalLivArea","TotalPorchSF","TotalBathrooms",
             "HouseAge","RemodAge","IsNew","WasRemodeled",
             "HasPool","HasGarage","Has2ndFloor","HasBasement","HasFireplace",
             "QualArea","QualSF","CondQual","LivAreaRatio","BasementRatio"]
print(f"  Engineered {len(eng_feats)} new features")
print(f"  Total features now: {all_data.shape[1]}")

# ── ORDINAL ENCODING (quality scales) ───────────────────────
qual_map = {"None":0,"Po":1,"Fa":2,"TA":3,"Gd":4,"Ex":5}
for col in ["ExterQual","ExterCond","BsmtQual","BsmtCond","HeatingQC",
            "KitchenQual","FireplaceQu","GarageQual","GarageCond","PoolQC"]:
    if col in all_data.columns:
        all_data[col] = all_data[col].map(qual_map).fillna(0)

bsmt_exp_map = {"None":0,"No":1,"Mn":2,"Av":3,"Gd":4}
bsmt_fin_map = {"None":0,"Unf":1,"LwQ":2,"Rec":3,"BLQ":4,"ALQ":5,"GLQ":6}
gf_map       = {"None":0,"Unf":1,"RFn":2,"Fin":3}
pv_map       = {"N":0,"P":1,"Y":2}
ls_map       = {"Gtl":0,"Mod":1,"Sev":2}
func_map     = {"Sal":0,"Sev":1,"Maj2":2,"Maj1":3,"Mod":4,"Min2":5,"Min1":6,"Typ":7}

for col, mp in [("BsmtExposure",bsmt_exp_map),("BsmtFinType1",bsmt_fin_map),
                ("BsmtFinType2",bsmt_fin_map),("GarageFinish",gf_map),
                ("PavedDrive",pv_map),("LandSlope",ls_map),("Functional",func_map)]:
    if col in all_data.columns:
        all_data[col] = all_data[col].map(mp).fillna(0)

# ── ONE-HOT ENCODE REMAINING CATEGORICALS ───────────────────
all_data = pd.get_dummies(all_data, drop_first=True)
print(f"  After OHE: {all_data.shape[1]} features")

# ── LOG-TRANSFORM SKEWED NUMERIC FEATURES ───────────────────
numeric_feats = all_data.select_dtypes(include=[np.number]).columns.tolist()
skewed = all_data[numeric_feats].apply(lambda x: stats.skew(x.dropna()))
skewed = skewed[abs(skewed) > 0.75].index.tolist()
# Don't transform binary/engineered flags
skip = [c for c in skewed if all_data[c].nunique() <= 2]
skewed = [c for c in skewed if c not in skip]

lam = 0.15
for feat in skewed:
    all_data[feat] = boxcox1p(all_data[feat], lam)
print(f"  Box-Cox transformed {len(skewed)} skewed features (lambda={lam})")

# ── SPLIT BACK ────────────────────────────────────────────────
X_all   = all_data.values
X       = X_all[:n_train]
X_test_final = X_all[n_train:]
y       = y_train_log.values    # predict log(price)

print(f"\n  Final feature matrix: {X.shape}")

# ================================================================
# 4.  EDA  —  Premium Visualizations
# ================================================================
section("STEP 3 -- EDA Visualizations")

# ── EDA 1: Price distribution (raw vs log) ────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Sale Price Distribution", fontsize=16,
             fontweight="bold", color=PALETTE["text"])

axes[0].hist(y_train_raw, bins=60, color=PALETTE["accent1"],
             alpha=0.85, edgecolor=PALETTE["bg"], linewidth=0.4)
axes[0].axvline(y_train_raw.mean(), color=PALETTE["accent2"],
                lw=2, ls="--", label=f"Mean: ${y_train_raw.mean():,.0f}")
axes[0].axvline(y_train_raw.median(), color=PALETTE["accent3"],
                lw=2, ls="--", label=f"Median: ${y_train_raw.median():,.0f}")
axes[0].set_title("Raw Sale Price"); axes[0].legend(fontsize=9)
axes[0].set_xlabel("Sale Price ($)"); axes[0].set_ylabel("Frequency")
axes[0].grid(alpha=0.3)

axes[1].hist(y_train_log, bins=60, color=PALETTE["accent3"],
             alpha=0.85, edgecolor=PALETTE["bg"], linewidth=0.4)
sk = stats.skew(y_train_log)
axes[1].set_title(f"Log-Transformed  (skew={sk:.3f})")
axes[1].set_xlabel("log(1 + Sale Price)"); axes[1].set_ylabel("Frequency")
axes[1].grid(alpha=0.3)

for ax in axes: ax.set_facecolor(PALETTE["surface"])
fig.tight_layout()
save_fig("01_price_distribution.png")

# ── EDA 2: Overall Quality vs Price ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Quality & Condition vs Sale Price",
             fontsize=15, fontweight="bold", color=PALETTE["text"])

for ax, col, title in zip(axes,
        ["OverallQual", "OverallCond"],
        ["Overall Quality (1-10)", "Overall Condition (1-10)"]):
    ax.set_facecolor(PALETTE["surface"])
    grp = [train[train[col]==v]["SalePrice"].values
           for v in sorted(train[col].unique())]
    labs = sorted(train[col].unique())
    bp = ax.boxplot(grp, patch_artist=True, tick_labels=labs,
                    showfliers=False, notch=False,
                    medianprops=dict(color=PALETTE["yellow"], lw=2))
    palette_colors = [PALETTE["accent2"], PALETTE["accent4"],
                      PALETTE["accent1"], PALETTE["accent3"],
                      PALETTE["purple"], PALETTE["pink"]]
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(palette_colors[i % len(palette_colors)])
        patch.set_alpha(0.75)
    for w in bp["whiskers"]: w.set_color(PALETTE["subtext"])
    for c in bp["caps"]: c.set_color(PALETTE["subtext"])
    ax.set_title(title); ax.set_xlabel(col)
    ax.set_ylabel("Sale Price ($)"); ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
save_fig("02_quality_vs_price.png")

# ── EDA 3: Top 15 Feature Correlations ────────────────────────
num_train = train.select_dtypes(include=[np.number])
corr      = num_train.corr()["SalePrice"].abs().sort_values(ascending=False)[1:16]

fig, ax = plt.subplots(figsize=(10, 7))
ax.set_facecolor(PALETTE["surface"])
bar_colors = [PALETTE["accent1"] if v > 0.6
              else PALETTE["accent3"] if v > 0.4
              else PALETTE["subtext"]
              for v in num_train.corr()["SalePrice"][corr.index]]
bars = ax.barh(corr.index[::-1], corr.values[::-1],
               color=bar_colors[::-1], alpha=0.85, edgecolor=PALETTE["bg"])
ax.axvline(0.5, color=PALETTE["accent2"], lw=1.5, ls="--",
           alpha=0.8, label="r = 0.5")
ax.set_xlabel("|Pearson Correlation with SalePrice|")
ax.set_title("Top 15 Features — Correlation with Sale Price",
             fontsize=13, fontweight="bold", color=PALETTE["text"])
ax.legend(fontsize=9)
ax.grid(axis="x", alpha=0.3)
for bar, v in zip(bars[::-1], corr.values):
    ax.text(v + 0.005, bar.get_y() + bar.get_height()/2,
            f"{v:.3f}", va="center", fontsize=8.5, color=PALETTE["text"])
fig.tight_layout()
save_fig("03_top_correlations.png")

# ── EDA 4: Key scatter plots (engineered features) ────────────
top_pairs = [("GrLivArea","SalePrice"), ("TotalBsmtSF","SalePrice"),
             ("OverallQual","SalePrice"),("GarageArea","SalePrice"),
             ("YearBuilt","SalePrice"), ("TotRmsAbvGrd","SalePrice")]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Key Feature Scatter Plots", fontsize=15,
             fontweight="bold", color=PALETTE["text"])
axes = axes.flatten()

col_list = list(MODEL_COLORS.values())
for i, (xf, yf) in enumerate(top_pairs):
    ax = axes[i]
    ax.set_facecolor(PALETTE["surface"])
    ax.scatter(train[xf], train[yf], alpha=0.35, s=12,
               color=col_list[i], edgecolors="none")
    m, b, r, _, _ = stats.linregress(train[xf], train[yf])
    xr = np.linspace(train[xf].min(), train[xf].max(), 200)
    ax.plot(xr, m*xr+b, color="white", lw=1.8, ls="--", alpha=0.7)
    ax.set_xlabel(xf, fontsize=9); ax.set_ylabel(yf, fontsize=9)
    ax.set_title(f"{xf}  (r={r:.2f})", fontsize=10, color=col_list[i])
    ax.grid(alpha=0.25)

fig.tight_layout()
save_fig("04_scatter_key_features.png")

# ── EDA 5: Missing value heatmap ──────────────────────────────
missing = train.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
pct     = (missing / len(train) * 100).round(2)

fig, ax = plt.subplots(figsize=(12, 6))
ax.set_facecolor(PALETTE["surface"])
bar_c = [PALETTE["accent2"] if p > 50
         else PALETTE["accent4"] if p > 20
         else PALETTE["accent1"] for p in pct]
ax.bar(range(len(pct)), pct.values, color=bar_c, alpha=0.85, edgecolor=PALETTE["bg"])
ax.set_xticks(range(len(pct)))
ax.set_xticklabels(pct.index, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Missing (%)")
ax.set_title("Missing Value Profile", fontsize=13,
             fontweight="bold", color=PALETTE["text"])
ax.axhline(50, color=PALETTE["accent2"], ls="--", lw=1.2, alpha=0.7, label=">50% missing")
ax.axhline(20, color=PALETTE["accent4"], ls="--", lw=1.2, alpha=0.7, label=">20% missing")
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
for i, (idx, v) in enumerate(pct.items()):
    ax.text(i, v+0.5, f"{v:.0f}%", ha="center", fontsize=7, color=PALETTE["text"])
fig.tight_layout()
save_fig("05_missing_values.png")

# ── EDA 6: Neighborhood price distribution ────────────────────
nbhd = train.groupby("Neighborhood")["SalePrice"].median().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_facecolor(PALETTE["surface"])
bar_c2 = [PALETTE["accent1"] if v > nbhd.median()*1.3
          else PALETTE["accent3"] if v > nbhd.median()
          else PALETTE["subtext"] for v in nbhd.values]
ax.bar(range(len(nbhd)), nbhd.values/1000, color=bar_c2, alpha=0.85)
ax.set_xticks(range(len(nbhd)))
ax.set_xticklabels(nbhd.index, rotation=45, ha="right", fontsize=8)
ax.axhline(nbhd.median()/1000, color=PALETTE["yellow"], ls="--",
           lw=1.5, alpha=0.8, label=f"Median: ${nbhd.median()/1000:.0f}K")
ax.set_ylabel("Median Sale Price ($K)")
ax.set_title("Median Sale Price by Neighborhood", fontsize=13,
             fontweight="bold", color=PALETTE["text"])
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save_fig("06_neighborhood_prices.png")

# ================================================================
# 5.  TRAIN / TEST SPLIT
# ================================================================
section("STEP 4 -- Train / Test Split")

X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15, random_state=42)
print(f"  Train   : {X_tr.shape[0]:,} rows x {X_tr.shape[1]} cols")
print(f"  Val     : {X_val.shape[0]:,} rows x {X_val.shape[1]} cols")
print(f"  Features: {X_tr.shape[1]}")

scaler  = RobustScaler()
X_tr_s  = scaler.fit_transform(X_tr)
X_val_s = scaler.transform(X_val)
X_te_s  = scaler.transform(X_test_final)

# ================================================================
# 6.  DEFINE ALL MODELS
# ================================================================
section("STEP 5 -- Model Training (8 Algorithms)")

kf = KFold(n_splits=5, shuffle=True, random_state=42)

models_def = {
    "Linear Regression": LinearRegression(),
    "Ridge"            : Ridge(alpha=10.0),
    "Lasso"            : Lasso(alpha=0.001, max_iter=50000),
    "ElasticNet"       : ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=50000),
    "Random Forest"    : RandomForestRegressor(n_estimators=300, max_depth=15,
                                               min_samples_split=5, random_state=42,
                                               n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=500, learning_rate=0.05,
                                                    max_depth=4, subsample=0.8,
                                                    random_state=42),
}
if HAS_XGB:
    models_def["XGBoost"] = xgb.XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, gamma=0,
        reg_alpha=0.001, random_state=42, n_jobs=-1, verbosity=0)

if HAS_LGB:
    models_def["LightGBM"] = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.05, num_leaves=40,
        feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
        min_child_samples=20, random_state=42, n_jobs=-1, verbose=-1)

results = {}
for name, model in models_def.items():
    t0 = time.time()
    use_scaled = name in ["Linear Regression","Ridge","Lasso","ElasticNet"]
    Xtr = X_tr_s if use_scaled else X_tr
    Xvl = X_val_s if use_scaled else X_val
    Xfu = np.vstack([Xtr, Xvl])
    yfu = np.concatenate([y_tr, y_val])

    model.fit(Xtr, y_tr)
    pred_tr  = model.predict(Xtr)
    pred_val = model.predict(Xvl)

    cv_sc = cross_val_score(model, Xfu, yfu, cv=kf,
                             scoring="neg_root_mean_squared_error",
                             n_jobs=-1)
    cv_rmsle = -cv_sc

    results[name] = {
        "model":      model,
        "scaled":     use_scaled,
        "pred_val":   pred_val,
        "train_r2":   r2_score(y_tr, pred_tr),
        "val_r2":     r2_score(y_val, pred_val),
        "val_rmsle":  np.sqrt(mean_squared_error(y_val, pred_val)),
        "val_mae":    mean_absolute_error(y_val, pred_val),
        "cv_rmsle":   cv_rmsle.mean(),
        "cv_std":     cv_rmsle.std(),
        "time":       time.time()-t0,
    }
    # Convert log-scale errors back to dollar scale for display
    pv_dollar = np.expm1(pred_val)
    va_dollar = np.expm1(y_val)
    results[name]["val_mae_dollar"] = mean_absolute_error(va_dollar, pv_dollar)
    results[name]["val_rmse_dollar"]= np.sqrt(mean_squared_error(va_dollar, pv_dollar))
    results[name]["val_r2_dollar"]  = r2_score(va_dollar, pv_dollar)
    results[name]["val_mape"]       = mean_absolute_percentage_error(va_dollar, pv_dollar)*100

    print(f"\n  [{name}]")
    print(f"    Train R2        : {results[name]['train_r2']:.4f}")
    print(f"    Val   R2        : {results[name]['val_r2']:.4f}")
    print(f"    Val   RMSLE     : {results[name]['val_rmsle']:.5f}")
    print(f"    CV    RMSLE     : {results[name]['cv_rmsle']:.5f} +/- {results[name]['cv_std']:.5f}")
    print(f"    Val   MAE ($)   : ${results[name]['val_mae_dollar']:,.0f}")
    print(f"    Val   RMSE ($)  : ${results[name]['val_rmse_dollar']:,.0f}")
    print(f"    Val   MAPE      : {results[name]['val_mape']:.2f}%")
    print(f"    Time            : {results[name]['time']:.2f}s")

# ================================================================
# 7.  HYPERPARAMETER TUNING (top 3 non-linear models)
# ================================================================
section("STEP 6 -- Hyperparameter Tuning")

# Sort by CV RMSLE, pick top boosting model + GBM + RF for tuning
sorted_by_cv = sorted(results, key=lambda k: results[k]["cv_rmsle"])
print(f"  Best CV RMSLE: {sorted_by_cv[0]} ({results[sorted_by_cv[0]]['cv_rmsle']:.5f})")

tune_targets = [m for m in sorted_by_cv
                if m in ["Gradient Boosting","XGBoost","LightGBM","Random Forest"]][:2]

param_grids = {
    "Gradient Boosting": {
        "n_estimators":  [300,500,700],
        "learning_rate": [0.02, 0.05, 0.08],
        "max_depth":     [3, 4, 5],
        "subsample":     [0.7, 0.8, 0.9],
        "min_samples_split": [2, 5, 10],
    },
    "XGBoost": {
        "n_estimators":     [300,500,700],
        "learning_rate":    [0.02, 0.05, 0.08],
        "max_depth":        [3, 4, 5],
        "subsample":        [0.7, 0.8],
        "colsample_bytree": [0.6, 0.8],
        "reg_alpha":        [0, 0.001, 0.01],
    },
    "LightGBM": {
        "n_estimators":   [300,500,700],
        "learning_rate":  [0.02, 0.05, 0.08],
        "num_leaves":     [30, 50, 80],
        "feature_fraction":[0.7, 0.8, 0.9],
        "min_child_samples":[10, 20, 30],
    },
    "Random Forest": {
        "n_estimators":    [200, 400],
        "max_depth":       [10, 15, 20],
        "min_samples_split":[3, 5, 8],
        "max_features":    [0.5, 0.7, "sqrt"],
    },
}

tuned_models = {}
for name in tune_targets:
    if name not in param_grids:
        continue
    print(f"\n  Tuning: {name}")
    base_model = models_def[name].__class__(**models_def[name].get_params())
    use_scaled = name in ["Linear Regression","Ridge","Lasso","ElasticNet"]
    Xtr = X_tr_s if use_scaled else X_tr
    Xvl = X_val_s if use_scaled else X_val
    Xall = np.vstack([Xtr, Xvl])
    yall = np.concatenate([y_tr, y_val])

    rscv = RandomizedSearchCV(
        base_model, param_grids[name],
        n_iter=20, cv=kf,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1, random_state=42, verbose=0)
    rscv.fit(Xall, yall)

    best = rscv.best_estimator_
    best.fit(Xtr, y_tr)
    pred_v = best.predict(Xvl)
    pv_d   = np.expm1(pred_v)
    va_d   = np.expm1(y_val)

    tuned_models[name] = best
    print(f"    Best params: {rscv.best_params_}")
    print(f"    Before CV RMSLE: {results[name]['cv_rmsle']:.5f}")
    print(f"    After  CV RMSLE: {-rscv.best_score_:.5f}")
    print(f"    Val R2  : {r2_score(y_val, pred_v):.4f}")
    print(f"    Val MAE : ${mean_absolute_error(va_d,pv_d):,.0f}")
    results[name+"_tuned"] = {
        "model":           best,
        "scaled":          use_scaled,
        "pred_val":        pred_v,
        "val_r2":          r2_score(y_val, pred_v),
        "val_rmsle":       np.sqrt(mean_squared_error(y_val, pred_v)),
        "val_mae_dollar":  mean_absolute_error(va_d, pv_d),
        "val_rmse_dollar": np.sqrt(mean_squared_error(va_d, pv_d)),
        "val_mape":        mean_absolute_percentage_error(va_d,pv_d)*100,
        "cv_rmsle":        -rscv.best_score_,
        "cv_std":          rscv.cv_results_["std_test_score"][rscv.best_index_],
        "time":            0,
    }

# ================================================================
# 8.  STACKING ENSEMBLE
# ================================================================
section("STEP 7 -- Stacking Ensemble")

# Build level-1 estimators (best models)
lvl1 = []
for name in sorted(results, key=lambda k: results[k]["cv_rmsle"])[:4]:
    if results[name]["scaled"]:
        lvl1.append((name.replace(" ","_"),
                     Pipeline([("s",RobustScaler()), ("m",models_def.get(name, results[name]["model"]))])))
    else:
        mdl = tuned_models.get(name, models_def.get(name, results[name]["model"]))
        lvl1.append((name.replace(" ","_"), mdl))

stack = StackingRegressor(
    estimators=lvl1,
    final_estimator=Ridge(alpha=1.0),
    cv=kf, n_jobs=-1, passthrough=False)

stack.fit(X_tr, y_tr)
pred_stack_val = stack.predict(X_val)
pred_stack_te  = stack.predict(X_test_final)

pv_d = np.expm1(pred_stack_val)
va_d = np.expm1(y_val)

stack_result = {
    "model":           stack,
    "pred_val":        pred_stack_val,
    "val_r2":          r2_score(y_val, pred_stack_val),
    "val_rmsle":       np.sqrt(mean_squared_error(y_val, pred_stack_val)),
    "val_mae_dollar":  mean_absolute_error(va_d, pv_d),
    "val_rmse_dollar": np.sqrt(mean_squared_error(va_d, pv_d)),
    "val_mape":        mean_absolute_percentage_error(va_d,pv_d)*100,
    "cv_rmsle":        np.sqrt(mean_squared_error(y_val, pred_stack_val)),
    "cv_std":          0,
    "scaled":          False,
    "time":            0,
}
results["Stacking Ensemble"] = stack_result

print(f"\n  Stacking Ensemble Results:")
print(f"    Val R2    : {stack_result['val_r2']:.4f}")
print(f"    Val RMSLE : {stack_result['val_rmsle']:.5f}")
print(f"    Val MAE   : ${stack_result['val_mae_dollar']:,.0f}")
print(f"    Val RMSE  : ${stack_result['val_rmse_dollar']:,.0f}")
print(f"    Val MAPE  : {stack_result['val_mape']:.2f}%")

# ================================================================
# 9.  RESULTS VISUALIZATIONS
# ================================================================
section("STEP 8 -- Results Visualizations")

def get_display_results():
    """Only show base models + stacking for clean comparison."""
    show = {k:v for k,v in results.items()
            if not k.endswith("_tuned")}
    return show

disp = get_display_results()
disp_names  = list(disp.keys())
disp_colors = [MODEL_COLORS.get(n, PALETTE["subtext"]) for n in disp_names]

# ── Plot 7: Model R2 & RMSLE comparison ───────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor(PALETTE["bg"])
fig.suptitle("Model Performance Comparison — All Algorithms",
             fontsize=15, fontweight="bold", color=PALETTE["text"])

short_names = [n.replace(" ","\n") for n in disp_names]
r2_vals     = [disp[n]["val_r2"]     for n in disp_names]
rmsle_vals  = [disp[n]["val_rmsle"]  for n in disp_names]
mae_vals    = [disp[n]["val_mae_dollar"]/1000 for n in disp_names]

for ax in axes: ax.set_facecolor(PALETTE["surface"])

# R2 chart
bars1 = axes[0].bar(short_names, r2_vals, color=disp_colors, alpha=0.85)
axes[0].set_ylim(0, 1.05)
axes[0].set_ylabel("Val R2 Score")
axes[0].set_title("Validation R2")
axes[0].grid(axis="y", alpha=0.35)
for b, v in zip(bars1, r2_vals):
    axes[0].text(b.get_x()+b.get_width()/2, v+0.01,
                 f"{v:.3f}", ha="center", fontsize=7.5, color=PALETTE["text"])
axes[0].tick_params(axis="x", labelsize=8)

# RMSLE chart
bars2 = axes[1].bar(short_names, rmsle_vals, color=disp_colors, alpha=0.85)
axes[1].set_ylabel("Val RMSLE")
axes[1].set_title("Validation RMSLE (lower=better)")
axes[1].grid(axis="y", alpha=0.35)
for b, v in zip(bars2, rmsle_vals):
    axes[1].text(b.get_x()+b.get_width()/2, v+0.001,
                 f"{v:.4f}", ha="center", fontsize=7.5, color=PALETTE["text"])
axes[1].tick_params(axis="x", labelsize=8)

# MAE chart
bars3 = axes[2].bar(short_names, mae_vals, color=disp_colors, alpha=0.85)
axes[2].set_ylabel("Val MAE ($K)")
axes[2].set_title("Mean Absolute Error ($K)")
axes[2].grid(axis="y", alpha=0.35)
for b, v in zip(bars3, mae_vals):
    axes[2].text(b.get_x()+b.get_width()/2, v+0.2,
                 f"${v:.1f}K", ha="center", fontsize=7.5, color=PALETTE["text"])
axes[2].tick_params(axis="x", labelsize=8)

fig.tight_layout()
save_fig("07_model_comparison.png")

# ── Plot 8: Actual vs Predicted — best models ─────────────────
best_3 = sorted(disp, key=lambda k: disp[k]["val_rmsle"])[:3]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor(PALETTE["bg"])
fig.suptitle("Actual vs Predicted  (Log-Scale)", fontsize=15,
             fontweight="bold", color=PALETTE["text"])

for i, name in enumerate(best_3):
    ax = axes[i]
    ax.set_facecolor(PALETTE["surface"])
    pv = disp[name]["pred_val"]
    ax.scatter(y_val, pv, alpha=0.4, s=15,
               color=MODEL_COLORS.get(name, PALETTE["accent1"]), edgecolors="none")
    mn, mx = min(y_val.min(), pv.min()), max(y_val.max(), pv.max())
    ax.plot([mn,mx],[mn,mx],"--", color=PALETTE["yellow"], lw=1.8, alpha=0.8)
    ax.set_title(f"{name}\nR2={disp[name]['val_r2']:.4f}  RMSLE={disp[name]['val_rmsle']:.4f}",
                 fontsize=10, color=MODEL_COLORS.get(name, PALETTE["text"]))
    ax.set_xlabel("Actual log(Price)"); ax.set_ylabel("Predicted log(Price)")
    ax.grid(alpha=0.25)

fig.tight_layout()
save_fig("08_actual_vs_predicted.png")

# ── Plot 9: Residual analysis for best model ──────────────────
best_name = best_3[0]
pv_best   = disp[best_name]["pred_val"]
resid     = y_val - pv_best

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor(PALETTE["bg"])
fig.suptitle(f"Residual Analysis -- {best_name}", fontsize=15,
             fontweight="bold", color=PALETTE["text"])

for ax in axes: ax.set_facecolor(PALETTE["surface"])

axes[0].scatter(pv_best, resid, alpha=0.4, s=14,
                color=PALETTE["accent1"], edgecolors="none")
axes[0].axhline(0, color=PALETTE["yellow"], lw=1.5, ls="--")
axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Residuals")
axes[0].set_title("Residuals vs Predicted"); axes[0].grid(alpha=0.25)

axes[1].hist(resid, bins=40, color=PALETTE["accent3"],
             alpha=0.8, edgecolor=PALETTE["bg"])
axes[1].axvline(0, color=PALETTE["yellow"], lw=1.5, ls="--")
axes[1].set_xlabel("Residual"); axes[1].set_ylabel("Count")
axes[1].set_title(f"Residual Distribution  (skew={stats.skew(resid):.3f})")
axes[1].grid(axis="y", alpha=0.25)

(osm, osr), (slope, icpt_qq, r_qq) = stats.probplot(resid)
axes[2].scatter(osm, osr, alpha=0.5, s=14,
                color=PALETTE["accent2"], edgecolors="none")
axes[2].plot(osm, slope*np.array(osm)+icpt_qq,
             color=PALETTE["yellow"], lw=2, ls="--")
axes[2].set_xlabel("Theoretical Quantiles"); axes[2].set_ylabel("Sample Quantiles")
axes[2].set_title(f"Q-Q Plot  (R={r_qq:.3f})"); axes[2].grid(alpha=0.25)

fig.tight_layout()
save_fig("09_residual_analysis.png")

# ── Plot 10: Feature importance (RF & GBM) ────────────────────
imp_models = [(n, results[n]["model"])
              for n in ["Random Forest","Gradient Boosting"] if n in results]

for m_name, m_obj in imp_models:
    if hasattr(m_obj, "feature_importances_"):
        imp_df = pd.DataFrame({
            "Feature":    all_data.columns,
            "Importance": m_obj.feature_importances_
        }).sort_values("Importance", ascending=False).head(20)

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_facecolor(PALETTE["surface"])
        fig.patch.set_facecolor(PALETTE["bg"])
        c = MODEL_COLORS.get(m_name, PALETTE["accent1"])
        ax.barh(imp_df["Feature"][::-1], imp_df["Importance"][::-1],
                color=c, alpha=0.85, edgecolor=PALETTE["bg"])
        ax.set_xlabel("Feature Importance")
        ax.set_title(f"Top 20 Feature Importances — {m_name}",
                     fontsize=13, fontweight="bold", color=PALETTE["text"])
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(labelsize=8)
        fig.tight_layout()
        safe = m_name.lower().replace(" ","_")
        save_fig(f"10_feature_importance_{safe}.png")

# ── Plot 11: Learning curves (best model) ─────────────────────
best_obj    = disp[best_name]["model"]
use_sc_best = disp[best_name]["scaled"]
Xfull = np.vstack([X_tr_s if use_sc_best else X_tr,
                   X_val_s if use_sc_best else X_val])
yfull = np.concatenate([y_tr, y_val])

train_sz, tr_sc, val_sc = learning_curve(
    best_obj, Xfull, yfull,
    train_sizes=np.linspace(0.1, 1.0, 8),
    cv=5, scoring="r2", n_jobs=-1)

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_facecolor(PALETTE["surface"])
fig.patch.set_facecolor(PALETTE["bg"])

tr_m, tr_s = tr_sc.mean(axis=1), tr_sc.std(axis=1)
vl_m, vl_s = val_sc.mean(axis=1), val_sc.std(axis=1)
ax.plot(train_sz, tr_m, "o-", color=PALETTE["accent1"], lw=2, label="Training R2")
ax.fill_between(train_sz, tr_m-tr_s, tr_m+tr_s, alpha=0.2, color=PALETTE["accent1"])
ax.plot(train_sz, vl_m, "s-", color=PALETTE["accent3"], lw=2, label="Validation R2")
ax.fill_between(train_sz, vl_m-vl_s, vl_m+vl_s, alpha=0.2, color=PALETTE["accent3"])
ax.set_xlabel("Training Size"); ax.set_ylabel("R2 Score")
ax.set_title(f"Learning Curve — {best_name}", fontsize=13,
             fontweight="bold", color=PALETTE["text"])
ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(0, 1.05)
fig.tight_layout()
save_fig("11_learning_curve.png")

# ── Plot 12: Prediction error distribution ────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor(PALETTE["bg"])
fig.suptitle("Prediction Error Distribution", fontsize=15,
             fontweight="bold", color=PALETTE["text"])
for ax in axes: ax.set_facecolor(PALETTE["surface"])

pv_dollar = np.expm1(pv_best)
va_dollar = np.expm1(y_val)
pct_err   = (pv_dollar - va_dollar) / va_dollar * 100
abs_err   = np.abs(pv_dollar - va_dollar)

axes[0].hist(pct_err, bins=40, color=PALETTE["accent1"],
             alpha=0.8, edgecolor=PALETTE["bg"])
axes[0].axvline(0, color=PALETTE["yellow"], lw=2, ls="--")
axes[0].axvline(pct_err.mean(), color=PALETTE["accent2"], lw=1.5, ls="-",
                label=f"Mean: {pct_err.mean():.1f}%")
w10 = (np.abs(pct_err) <= 10).mean()*100
w20 = (np.abs(pct_err) <= 20).mean()*100
axes[0].text(0.97, 0.95, f"Within +/-10%: {w10:.1f}%\nWithin +/-20%: {w20:.1f}%",
             transform=axes[0].transAxes, fontsize=10, va="top", ha="right",
             color=PALETTE["text"],
             bbox=dict(boxstyle="round,pad=0.4", facecolor=PALETTE["card"], alpha=0.85))
axes[0].set_xlabel("% Error"); axes[0].set_ylabel("Count")
axes[0].set_title(f"% Error — {best_name}")
axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)

# CDF of absolute error
sorted_err = np.sort(abs_err)
cdf        = np.arange(1, len(sorted_err)+1) / len(sorted_err)
axes[1].plot(sorted_err/1000, cdf*100,
             color=PALETTE["accent3"], lw=2.5)
axes[1].axvline(np.percentile(abs_err,50)/1000, color=PALETTE["yellow"],
                ls="--", lw=1.5, label=f"P50: ${np.percentile(abs_err,50):,.0f}")
axes[1].axvline(np.percentile(abs_err,90)/1000, color=PALETTE["accent2"],
                ls="--", lw=1.5, label=f"P90: ${np.percentile(abs_err,90):,.0f}")
axes[1].set_xlabel("Absolute Error ($K)"); axes[1].set_ylabel("Cumulative %")
axes[1].set_title("CDF of Absolute Error")
axes[1].legend(); axes[1].grid(alpha=0.3)

fig.tight_layout()
save_fig("12_error_distribution.png")

# ── Plot 13: SHAP Analysis ────────────────────────────────────
if HAS_SHAP and "Gradient Boosting" in results:
    try:
        print("  Running SHAP analysis...")
        gbm_model = results["Gradient Boosting"]["model"]
        explainer  = shap.TreeExplainer(gbm_model)
        shap_vals  = explainer.shap_values(X_val[:100])

        feat_names = list(all_data.columns)
        shap_df    = pd.DataFrame(np.abs(shap_vals), columns=feat_names)
        mean_shap  = shap_df.mean().sort_values(ascending=False).head(20)

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_facecolor(PALETTE["surface"])
        fig.patch.set_facecolor(PALETTE["bg"])
        ax.barh(mean_shap.index[::-1], mean_shap.values[::-1],
                color=PALETTE["accent1"], alpha=0.85, edgecolor=PALETTE["bg"])
        ax.set_xlabel("Mean |SHAP Value|")
        ax.set_title("SHAP Feature Importance — Gradient Boosting\n(Top 20)",
                     fontsize=13, fontweight="bold", color=PALETTE["text"])
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(labelsize=8)
        fig.tight_layout()
        save_fig("13_shap_importance.png")
    except Exception as e:
        print(f"  [WARN] SHAP failed: {e}")

# ── Plot 14: CV RMSLE leaderboard ────────────────────────────
cv_data = {n: disp[n]["cv_rmsle"] for n in disp_names if "cv_rmsle" in disp[n]}
cv_std  = {n: disp[n].get("cv_std",0) for n in cv_data}
sorted_cv = sorted(cv_data, key=lambda k: cv_data[k])

fig, ax = plt.subplots(figsize=(12, 6))
ax.set_facecolor(PALETTE["surface"])
fig.patch.set_facecolor(PALETTE["bg"])

cv_vals2  = [cv_data[n] for n in sorted_cv]
cv_errs   = [cv_std[n]  for n in sorted_cv]
bar_c3    = [MODEL_COLORS.get(n, PALETTE["subtext"]) for n in sorted_cv]
bars_cv   = ax.barh(range(len(sorted_cv)), cv_vals2,
                    color=bar_c3, alpha=0.85, edgecolor=PALETTE["bg"],
                    xerr=cv_errs, error_kw=dict(ecolor=PALETTE["subtext"], lw=1.2))
ax.set_yticks(range(len(sorted_cv)))
ax.set_yticklabels(sorted_cv, fontsize=9)
ax.set_xlabel("CV RMSLE  (lower = better)")
ax.set_title("Model Leaderboard — 5-Fold CV RMSLE",
             fontsize=13, fontweight="bold", color=PALETTE["text"])
ax.grid(axis="x", alpha=0.3)
for i, (n, v) in enumerate(zip(sorted_cv, cv_vals2)):
    ax.text(v+0.0003, i, f"{v:.4f}", va="center", fontsize=8.5, color=PALETTE["text"])
# Gold star for winner
ax.text(cv_vals2[0]-0.001, 0, "[BEST]",
        va="center", ha="right", fontsize=9, color=PALETTE["yellow"],
        fontweight="bold")
fig.tight_layout()
save_fig("14_cv_leaderboard.png")

# ── Plot 15: Final Dashboard ──────────────────────────────────
fig = plt.figure(figsize=(18, 12))
fig.patch.set_facecolor(PALETTE["bg"])
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.5, wspace=0.4)

# Title panel
ax_title = fig.add_subplot(gs[0, :])
ax_title.set_facecolor(PALETTE["card"])
ax_title.axis("off")
ax_title.text(0.5, 0.65, "House Price Prediction — Advanced ML Pipeline",
              ha="center", va="center", fontsize=22, fontweight="bold",
              color=PALETTE["text"], transform=ax_title.transAxes)
ax_title.text(0.5, 0.25,
              f"Models: {len(models_def)} algorithms + Stacking Ensemble  |  "
              f"Features: {X.shape[1]}  |  "
              f"Best Model: {best_name}  |  "
              f"Best Val R2: {disp[best_name]['val_r2']:.4f}",
              ha="center", va="center", fontsize=11,
              color=PALETTE["subtext"], transform=ax_title.transAxes)

# Metrics table
ax_m = fig.add_subplot(gs[1, 0:2])
ax_m.set_facecolor(PALETTE["card"])
ax_m.axis("off")
tbl_data = [["Model", "Val R2", "Val RMSLE", "Val MAE"]]
for n in sorted(disp, key=lambda k: disp[k]["val_rmsle"]):
    r = disp[n]
    tbl_data.append([n, f"{r['val_r2']:.4f}",
                     f"{r['val_rmsle']:.5f}",
                     f"${r['val_mae_dollar']:,.0f}"])
tbl = ax_m.table(cellText=tbl_data[1:], colLabels=tbl_data[0],
                 loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(8)
for (r,c), cell in tbl.get_celld().items():
    bg = PALETTE["card"] if r % 2 == 0 else PALETTE["surface"]
    if r == 0: bg = PALETTE["accent1"]
    cell.set_facecolor(bg)
    cell.set_edgecolor(PALETTE["border"])
    cell.set_text_props(color=PALETTE["text"],
                        fontweight="bold" if r==0 else "normal")
ax_m.set_title("Model Leaderboard", fontsize=11,
               fontweight="bold", color=PALETTE["text"], pad=8)

# R2 bar chart
ax_r2 = fig.add_subplot(gs[1, 2:])
ax_r2.set_facecolor(PALETTE["surface"])
ax_r2.barh([n.replace(" ","\n") for n in disp_names],
           [disp[n]["val_r2"] for n in disp_names],
           color=disp_colors, alpha=0.85)
ax_r2.set_xlabel("Val R2"); ax_r2.grid(axis="x", alpha=0.3)
ax_r2.set_title("Validation R2 by Model", fontsize=11, color=PALETTE["text"])
ax_r2.tick_params(labelsize=8)

# Actual vs predicted (best)
ax_avp = fig.add_subplot(gs[2, 0:2])
ax_avp.set_facecolor(PALETTE["surface"])
ax_avp.scatter(y_val, pv_best, alpha=0.4, s=12,
               color=MODEL_COLORS.get(best_name, PALETTE["accent1"]),
               edgecolors="none")
mn2, mx2 = y_val.min(), y_val.max()
ax_avp.plot([mn2,mx2],[mn2,mx2],"--", color=PALETTE["yellow"], lw=1.5)
ax_avp.set_xlabel("Actual log(Price)"); ax_avp.set_ylabel("Predicted")
ax_avp.set_title(f"Actual vs Predicted — {best_name}", fontsize=10,
                 color=PALETTE["text"])
ax_avp.grid(alpha=0.25)

# Residuals
ax_res = fig.add_subplot(gs[2, 2:])
ax_res.set_facecolor(PALETTE["surface"])
ax_res.hist(resid, bins=35, color=PALETTE["accent3"],
            alpha=0.8, edgecolor=PALETTE["bg"])
ax_res.axvline(0, color=PALETTE["yellow"], lw=1.5, ls="--")
ax_res.set_xlabel("Residual"); ax_res.set_ylabel("Count")
ax_res.set_title("Residual Distribution", fontsize=10, color=PALETTE["text"])
ax_res.grid(axis="y", alpha=0.25)

save_fig("15_final_dashboard.png")

# ================================================================
# 10.  GENERATE SUBMISSION
# ================================================================
section("STEP 9 -- Generating Submissions")

# Primary: best single model
best_model_obj = disp[best_name]["model"]
use_sc_sub     = disp[best_name]["scaled"]
Xte_sub        = X_te_s if use_sc_sub else X_test_final

preds_best = np.expm1(best_model_obj.predict(Xte_sub))
sub_best   = pd.DataFrame({"Id": test_ids, "SalePrice": preds_best})
p = os.path.join(OUTPUT_DIR, f"submission_{best_name.lower().replace(' ','_')}.csv")
sub_best.to_csv(p, index=False)
print(f"  [OK] {p}")

# Stacking ensemble submission
preds_stack = np.expm1(pred_stack_te)
sub_stack   = pd.DataFrame({"Id": test_ids, "SalePrice": preds_stack})
p2 = os.path.join(OUTPUT_DIR, "submission_stacking_ensemble.csv")
sub_stack.to_csv(p2, index=False)
print(f"  [OK] {p2}")

# ================================================================
# 11.  FINAL SUMMARY
# ================================================================
elapsed = time.time() - t_start
section("FINAL SUMMARY")

print(f"""
  Dataset     : House Prices - Advanced Regression Techniques
  Features    : {X.shape[1]} (after engineering + OHE + Box-Cox)
  Train size  : {X_tr.shape[0]:,}  |  Val size: {X_val.shape[0]:,}
  Test size   : {X_test_final.shape[0]:,}
  Models run  : {len(models_def)} base + 1 stacking ensemble
  Total time  : {elapsed:.1f}s

  LEADERBOARD (Val RMSLE - lower is better):
  -------------------------------------------""")

for n in sorted(disp, key=lambda k: disp[k]["val_rmsle"]):
    r = disp[n]
    star = " <-- BEST" if n == sorted(disp, key=lambda k: disp[k]["val_rmsle"])[0] else ""
    print(f"  {n:<25}  R2={r['val_r2']:.4f}  "
          f"RMSLE={r['val_rmsle']:.5f}  "
          f"MAE=${r['val_mae_dollar']:>8,.0f}{star}")

print(f"""
  Output saved to:
    {OUTPUT_DIR}

  Plots generated: 15 premium visualizations
  Submissions    : 2 CSV files (best model + stacking ensemble)

  [DONE] Pipeline complete!
""")
