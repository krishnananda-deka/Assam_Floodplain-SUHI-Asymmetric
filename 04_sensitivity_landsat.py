"""Step 4: buffer/mask sensitivity and Landsat 30 m vs MODIS 1 km cross-validation."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_squared_error

BUF = "data/Assam_towns_SUHI_buffer_sensitivity.csv"
MOD = "data/Assam_towns_SUHI_seasonal_2015_2025.csv"
LS = "data/Landsat_validation_SUHI.csv"

# ---- A. buffer and mask sensitivity
b = pd.read_csv(BUF)
b["SUHI_day"] = b["urban_day"] - b["rural_day"]
b["SUHI_night"] = b["urban_night"] - b["rural_night"]
tc = b.groupby(["town", "config"])[["SUHI_day", "SUHI_night"]].mean().unstack()
base_d, base_n = tc["SUHI_day"]["base"], tc["SUHI_night"]["base"]

rows = []
for cfg in ["base", "u2km", "u5km", "ring5_10", "ring10_20", "nomask"]:
    dc, nc = tc["SUHI_day"][cfg], tc["SUHI_night"][cfg]
    if cfg == "base":
        rows.append({"Config": cfg, "Mean_Day": dc.mean(), "Bias_Day": 0, "Rho_Day": 1, "p_Day": 0,
                     "Mean_Night": nc.mean(), "Bias_Night": 0, "Rho_Night": 1, "p_Night": 0})
    else:
        rd, pd_ = spearmanr(base_d, dc); rn, pn = spearmanr(base_n, nc)
        rows.append({"Config": cfg, "Mean_Day": dc.mean(), "Bias_Day": (dc - base_d).mean(),
                     "Rho_Day": rd, "p_Day": pd_, "Mean_Night": nc.mean(),
                     "Bias_Night": (nc - base_n).mean(), "Rho_Night": rn, "p_Night": pn})
sens = pd.DataFrame(rows).round(3)
print(sens.to_string(index=False))
sens.to_csv("outputs/tables/Table_Buffer_Mask_Sensitivity.csv", index=False)

# ---- B. Landsat vs MODIS
m = pd.read_csv(MOD)
m["SUHI_modis"] = m["urban_day"] - m["rural_day"]
l = pd.read_csv(LS)
mg = m[["town", "year", "season", "SUHI_modis", "urban_day", "rural_day"]].merge(
    l[["town", "year", "season", "SUHI_landsat", "urban_landsat", "rural_landsat"]],
    on=["town", "year", "season"], how="inner")
r, p = pearsonr(mg["SUHI_modis"], mg["SUHI_landsat"])
rmse = np.sqrt(mean_squared_error(mg["SUHI_modis"], mg["SUHI_landsat"]))
bias = (mg["SUHI_modis"] - mg["SUHI_landsat"]).mean()
r_u, _ = pearsonr(mg["urban_day"], mg["urban_landsat"])
r_r, _ = pearsonr(mg["rural_day"], mg["rural_landsat"])
print(f"\nLandsat vs MODIS (n={len(mg)}): SUHI r={r:.3f} (p={p:.4g}), RMSE={rmse:.3f} C, bias={bias:+.3f} C")
print(f"Urban LST r={r_u:.2f} | Rural LST r={r_r:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)
ax[0].scatter(mg["urban_landsat"], mg["urban_day"], c="#d95f02", alpha=.75, label=f"Urban (r={r_u:.2f})")
ax[0].scatter(mg["rural_landsat"], mg["rural_day"], c="#1b9e77", marker="s", alpha=.75, label=f"Rural (r={r_r:.2f})")
ax[0].plot([18, 36], [18, 36], "k--", label="1:1"); ax[0].set_xlim(18, 36); ax[0].set_ylim(18, 36)
ax[0].set_xlabel("Landsat 8/9 LST (°C)"); ax[0].set_ylabel("MODIS daytime LST (°C)"); ax[0].legend()
ax[0].set_title(f"A. Cross-sensor LST (n = {len(mg)})", fontweight="bold")
for t, g in mg.groupby("town"):
    ax[1].scatter(g["SUHI_landsat"], g["SUHI_modis"], s=55, alpha=.85, label=t)
ax[1].plot([-2.5, 2.5], [-2.5, 2.5], "k--"); ax[1].set_xlim(-2.5, 2.5); ax[1].set_ylim(-2.5, 2.5)
ax[1].set_xlabel("Landsat daytime SUHI (°C)"); ax[1].set_ylabel("MODIS daytime SUHI (°C)"); ax[1].legend()
ax[1].set_title(f"B. Daytime SUHI (r = {r:.2f})", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/figures/Fig_Landsat_MODIS_Validation.png", dpi=300)
