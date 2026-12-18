"""Step 2: Mann-Kendall + Sen's slope (annual and seasonal) and diurnal asymmetry."""
import pandas as pd
import numpy as np
import pymannkendall as mk
import matplotlib.pyplot as plt

IN_CSV = "data/Assam_towns_SUHI_seasonal_2015_2025.csv"
df = pd.read_csv(IN_CSV)
df["SUHI_day"] = df["urban_day"] - df["rural_day"]
df["SUHI_night"] = df["urban_night"] - df["rural_night"]
df["SUHI_asym"] = df["SUHI_day"] - df["SUHI_night"]
df = df[(df["n_day_urban"] >= 2) & (df["n_day_rural"] >= 2)]  # drop severe cloud contamination

# ---- Annual (n = 11 years per town)
ann = df.groupby(["town", "year"])[["SUHI_day", "SUHI_night", "SUHI_asym"]].mean().reset_index()
rows = []
for town, g in ann.groupby("town"):
    g = g.sort_values("year")
    d, n, a = (mk.original_test(g[c]) for c in ["SUHI_day", "SUHI_night", "SUHI_asym"])
    m_asym = g["SUHI_day"].mean() - g["SUHI_night"].mean()
    regime = ("Daytime-Dominated" if m_asym > 0.1 else
              "Nighttime-Dominated" if m_asym < -0.1 else "Symmetric")
    rows.append({
        "Town": town,
        "Mean_Day": round(g["SUHI_day"].mean(), 3), "Mean_Night": round(g["SUHI_night"].mean(), 3),
        "Mean_Asym(D-N)": round(m_asym, 3), "Regime": regime,
        "Slope_Day": round(d.slope, 4), "p_Day": round(d.p, 4),
        "Slope_Night": round(n.slope, 4), "p_Night": round(n.p, 4),
        "Slope_Asym": round(a.slope, 4), "p_Asym": round(a.p, 4),
        "Night_Minus_Day_Slope": round(n.slope - d.slope, 4),
    })
annual = pd.DataFrame(rows).sort_values("Mean_Day", ascending=False)
print(annual.to_string(index=False))
annual.to_csv("outputs/tables/Table_Annual_MK_Sens_Trends.csv", index=False)

# ---- Seasonal (town x season)
rows = []
for (town, season), g in df.groupby(["town", "season"]):
    if len(g) < 6:
        continue
    g = g.sort_values("year")
    d, n = mk.original_test(g["SUHI_day"]), mk.original_test(g["SUHI_night"])
    rows.append({"Town": town, "Season": season,
                 "Mean_Day": round(g["SUHI_day"].mean(), 3), "Mean_Night": round(g["SUHI_night"].mean(), 3),
                 "Slope_Day": round(d.slope, 4), "p_Day": round(d.p, 4),
                 "Slope_Night": round(n.slope, 4), "p_Night": round(n.p, 4)})
seasonal = pd.DataFrame(rows)

# Benjamini-Hochberg FDR across all seasonal tests (q = 0.05)
def bh_fdr(p):
    p = np.asarray(p); n = len(p); order = np.argsort(p)
    adj = np.empty(n); prev = 1.0
    for rank, idx in zip(range(n, 0, -1), order[::-1]):
        prev = min(prev, p[idx] * n / rank); adj[idx] = prev
    return adj
allp = np.concatenate([seasonal["p_Day"], seasonal["p_Night"]])
adj = bh_fdr(allp)
seasonal["q_Day"] = adj[:len(seasonal)].round(4)
seasonal["q_Night"] = adj[len(seasonal):].round(4)
seasonal.to_csv("outputs/tables/Table_Seasonal_MK_Sens_Trends.csv", index=False)
print(seasonal[(seasonal.p_Day < 0.1) | (seasonal.p_Night < 0.1)].to_string(index=False))

# ---- Figure: day vs night trajectories
fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True, sharey=True, dpi=300)
for ax, town in zip(axes.flatten(), sorted(ann["town"].unique())):
    t = ann[ann["town"] == town].sort_values("year")
    ax.plot(t["year"], t["SUHI_day"], "o-", color="#d95f02", label="Daytime SUHI")
    ax.plot(t["year"], t["SUHI_night"], "s-", color="#1b9e77", label="Nighttime SUHI")
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_title(town, fontweight="bold"); ax.grid(True, ls=":", alpha=0.5)
axes[0, 0].legend(fontsize=8); axes[0, 0].set_ylabel("SUHI (°C)"); axes[1, 0].set_ylabel("SUHI (°C)")
plt.suptitle("Inter-annual daytime vs nighttime SUHI, Assam towns (2015–2025)", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/figures/Fig_SUHI_Day_vs_Night_Trends_8Towns.png", dpi=300)
