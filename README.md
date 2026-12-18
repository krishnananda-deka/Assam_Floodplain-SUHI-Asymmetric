# Assam_Floodplain-SUHI-Asymmetric

Code for diurnal asymmetry and biophysical drivers of surface urban heat islands (SUHI) in eight secondary floodplain towns of Assam, NE India (2015–2025).

**Towns:** Barpeta, Nalbari, Mangaldai, Tezpur, Silchar, Lakhimpur, Jorhat, Tinsukia

## Method summary
- **Data:** MODIS MOD11A2/MYD11A2 1 km 8-day LST (day and night), seasonal composites (DJF, MAM, JJAS, ON); N = 352 town-season observations.
- **Design:** urban core 0–3 km vs masked rural ring 3–7 km (non-rural pixels excluded).
- **Trends:** Mann–Kendall + Sen's slope, annual and seasonal, with Benjamini–Hochberg FDR.
- **Drivers:** Random Forest + out-of-fold SHAP (built fraction, NTL, urban NDVI, ΔNDVI, rainfall, T2m, elevation difference).
- **Validation:** Leave-One-Town-Out (spatial), 2015–21 → 2022–25 split (temporal), buffer/mask sensitivity, Landsat 8/9 30 m cross-check.

> Spatial (LOTO) and temporal R² are different tests and must be reported separately. Daytime LOTO R² is near zero, so daytime driver rankings are interpretive, not predictive.

## Structure
```
scripts/   01_clean_data.py, 02_trend_analysis.py, 03_rf_shap_loto.py, 04_sensitivity_landsat.py
gee/       Google Earth Engine scripts (add here)
data/      input CSVs (see data/README.md)
outputs/   tables/ and figures/
```

## Run
```bash
pip install -r requirements.txt
python scripts/01_clean_data.py
python scripts/02_trend_analysis.py
python scripts/03_rf_shap_loto.py
python scripts/04_sensitivity_landsat.py
```
Random seed: `random_state = 42`.

## Citation
Manuscript under review. Citation and DOI will be added after acceptance.

## License
See `LICENSE`.
