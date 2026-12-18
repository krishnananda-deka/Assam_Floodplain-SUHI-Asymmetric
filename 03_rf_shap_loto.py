"""Step 3: Random Forest + SHAP driver attribution with two validations:
   (a) spatial: Leave-One-Town-Out (LOTO)   (b) temporal: train 2015-21, test 2022-25.
   Also runs the 6-town sensitivity (excluding Tezpur and Tinsukia).
   NOTE: report spatial and temporal R2 separately; they answer different questions."""
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

SEED = 42
SUHI_CSV = "data/Assam_towns_SUHI_seasonal_2015_2025.csv"
DRV_CSV = "data/Assam_towns_drivers_seasonal_2015_2025.csv"
FEATURES = ["built_frac", "ntl", "urban_NDVI", "delta_NDVI", "rain_mm", "t2m", "elev_diff"]

s = pd.read_csv(SUHI_CSV).drop(columns=["system:index", ".geo"], errors="ignore")
d = pd.read_csv(DRV_CSV).drop(columns=["system:index", ".geo"], errors="ignore")
overlap = [c for c in d.columns if c in s.columns and c not in ["town", "year", "season"]]
df = s.merge(d.drop(columns=overlap), on=["town", "year", "season"], how="inner")
df["SUHI_day"] = df["urban_day"] - df["rural_day"]
df["SUHI_night"] = df["urban_night"] - df["rural_night"]
df["delta_NDVI"] = df["urban_NDVI"] - df["rural_NDVI"]
df["elev_diff"] = df["urban_elev"] - df["rural_elev"]
df = df[(df["n_day_urban"] >= 2) & (df["n_day_rural"] >= 2)].reset_index(drop=True)

# collinearity screen (|r| > 0.70)
corr = df[FEATURES].corr()
for i, a in enumerate(FEATURES):
    for b in FEATURES[i + 1:]:
        if abs(corr.loc[a, b]) > 0.70:
            print(f"High collinearity: {a} vs {b}: r = {corr.loc[a, b]:.3f}")

def make_rf():
    return RandomForestRegressor(n_estimators=300, max_depth=5, min_samples_leaf=4, random_state=SEED)

def evaluate(data, target, label, save_shap=False):
    X, y, groups = data[FEATURES], data[target], data["town"]
    oof, oof_shap, per_town = np.zeros(len(data)), np.zeros((len(data), len(FEATURES))), []
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        rf = make_rf().fit(X.iloc[tr], y.iloc[tr])
        p = rf.predict(X.iloc[te]); oof[te] = p
        oof_shap[te] = shap.TreeExplainer(rf).shap_values(X.iloc[te])
        per_town.append({"Town": groups.iloc[te[0]],
                         "RMSE": np.sqrt(mean_squared_error(y.iloc[te], p)),
                         "MAE": mean_absolute_error(y.iloc[te], p),
                         "Bias": (p - y.iloc[te]).mean()})
    res = {"Subset": label, "Target": target, "N": len(data),
           "LOTO_RMSE": np.sqrt(mean_squared_error(y, oof)),
           "LOTO_MAE": mean_absolute_error(y, oof), "LOTO_R2": r2_score(y, oof)}

    tr_m, te_m = data["year"] <= 2021, data["year"] >= 2022
    rf_t = make_rf().fit(X[tr_m], y[tr_m]); pt = rf_t.predict(X[te_m])
    res.update({"Time_RMSE": np.sqrt(mean_squared_error(y[te_m], pt)), "Time_R2": r2_score(y[te_m], pt)})

    print(f"\n=== {label} | {target} ===")
    print(pd.DataFrame(per_town).round(3).to_string(index=False))
    imp = np.abs(oof_shap).mean(axis=0)
    print(pd.DataFrame({"Driver": FEATURES, "MeanAbsSHAP": imp, "Rel_%": 100 * imp / imp.sum()})
          .sort_values("MeanAbsSHAP", ascending=False).round(3).to_string(index=False))
    if save_shap:
        plt.figure(figsize=(8, 5), dpi=300)
        shap.summary_plot(oof_shap, X, show=False)
        plt.title(f"{target}: out-of-fold SHAP", fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"outputs/figures/Fig_SHAP_{target}_{label.split()[0]}.png", dpi=300, bbox_inches="tight")
        plt.close()
    return res

rows = []
for tgt in ["SUHI_day", "SUHI_night"]:
    rows.append(evaluate(df, tgt, "8towns", save_shap=True))
sub = df[~df["town"].isin(["Tezpur", "Tinsukia"])].reset_index(drop=True)
for tgt in ["SUHI_day", "SUHI_night"]:
    rows.append(evaluate(sub, tgt, "6towns", save_shap=True))

out = pd.DataFrame(rows).round(3)
print("\n", out.to_string(index=False))
out.to_csv("outputs/tables/RF_validation_summary.csv", index=False)
