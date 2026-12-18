"""Step 1: QC of the seasonal MODIS SUHI table (missing, duplicates, outliers, elevation gap)."""
import pandas as pd

IN_CSV = "data/Assam_towns_SUHI_seasonal_2015_2025.csv"
OUT_CSV = "outputs/tables/Cleaned_Assam_towns_SUHI_seasonal_2015_2025.csv"
ELEV_THRESHOLD = 5.0   # m, moderate gap
ELEV_HIGH = 10.0       # m, high gap
LAPSE_RATE = 0.0065    # degC per m
MIN_OBS = 3            # clear-sky MODIS pixels

df = pd.read_csv(IN_CSV)
df_clean = df.drop(columns=[c for c in ["system:index", ".geo"] if c in df.columns]).copy()
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} cols")

print("\n--- Missing values ---")
missing = df_clean.isnull().sum()
print("None" if missing.sum() == 0 else missing[missing > 0])
print("Duplicate town-year-season rows:", df_clean.duplicated(subset=["town", "year", "season"]).sum())

df_clean["SUHI_day"] = df_clean["urban_day"] - df_clean["rural_day"]
df_clean["SUHI_night"] = df_clean["urban_night"] - df_clean["rural_night"]

print("\n--- IQR outliers ---")
df_clean["outlier_flag"] = ""
for col in ["SUHI_day", "SUHI_night", "urban_day", "rural_day", "rain_mm", "ntl"]:
    q1, q3 = df_clean[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (df_clean[col] < lo) | (df_clean[col] > hi)
    df_clean.loc[mask, "outlier_flag"] += f"{col}_outlier; "
    print(f"{col}: {mask.sum()} outliers (range {lo:.2f} to {hi:.2f})")

low_obs = (df_clean["n_day_urban"] < MIN_OBS) | (df_clean["n_day_rural"] < MIN_OBS)
df_clean.loc[low_obs, "outlier_flag"] += f"Low_MODIS_obs(<{MIN_OBS}); "
print(f"Low clear-sky obs rows flagged: {low_obs.sum()}")

print("\n--- Urban vs rural elevation ---")
df_clean["elev_diff"] = df_clean["urban_elev"] - df_clean["rural_elev"]
df_clean["abs_elev_diff"] = df_clean["elev_diff"].abs()
print(df_clean.groupby("town")[["urban_elev", "rural_elev", "elev_diff", "abs_elev_diff"]]
      .mean().sort_values("abs_elev_diff", ascending=False).round(2))

def elevation_note(row):
    if row["abs_elev_diff"] > ELEV_HIGH:
        return f"HIGH ELEV GAP ({row['elev_diff']:.1f}m): lapse-rate correction recommended"
    if row["abs_elev_diff"] > ELEV_THRESHOLD:
        return f"MODERATE ELEV GAP ({row['elev_diff']:.1f}m): minor terrain bias"
    return "OK"

df_clean["elevation_note"] = df_clean.apply(elevation_note, axis=1)
# Sensitivity only: bring rural LST to urban elevation
df_clean["rural_day_elev_corr"] = df_clean["rural_day"] - df_clean["elev_diff"] * LAPSE_RATE
df_clean["SUHI_day_elev_corr"] = df_clean["urban_day"] - df_clean["rural_day_elev_corr"]

df_clean.to_csv(OUT_CSV, index=False)
print(f"\nSaved {OUT_CSV}")
