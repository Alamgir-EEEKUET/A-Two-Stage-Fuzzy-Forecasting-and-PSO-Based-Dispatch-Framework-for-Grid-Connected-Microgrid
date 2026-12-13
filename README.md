# Code and data for "Restoring Fuzzy Rules in High-Dimensional TSK Forecasting for BESS–V2G Microgrid Energy Management"

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21427697.svg)](https://doi.org/10.5281/zenodo.21427697)

Archived on Zenodo: https://doi.org/10.5281/zenodo.21427697 (all versions). This release (V3) supersedes the V1 release, which accompanied an earlier draft of the paper with a 20-day evaluation; the V1 files remain in the repository history and in the V1 Zenodo record.

Md. Alamgir Hossain and Md. Shahjahan, Department of Electrical and Electronic Engineering, Khulna University of Engineering & Technology (KUET), Bangladesh. Contact: mah@eee.kuet.ac.bd

This repository contains the data, the MATLAB code, the result logs and the result files behind every number, table and figure in the paper.

## Requirements

- MATLAB R2020a or later (`exportgraphics`).
- Deep Learning Toolbox, for the LSTM benchmark (`trainNetwork`, `lstmLayer`).
- Statistics and Machine Learning Toolbox (`signrank`, `ttest`, `tcdf`).
- Parallel Computing Toolbox is optional. The multi-day loop uses `parfor`; without the toolbox it runs serially and gives the same results, because every day is seeded independently.
- The Fuzzy Logic Toolbox is **not** needed. FCM, the membership functions, HTSK firing and the ridge consequents are all implemented in the script.

## Data

| File | Content |
|---|---|
| `Microgrid_data.csv` | Raw, unmodified file from the district-microgrid dataset of Yao et al. (2025), https://github.com/FLYao123/District-microgrid-dataset. Kept for provenance; not read by the scripts. Its PV and load columns are labelled kWh but are in W. |
| `Microgrid_with_EV.csv` | The file read by the main script: 8,784 hourly samples for 2012. |

Columns of `Microgrid_with_EV.csv`:

| Column | Origin | Used in the paper |
|---|---|---|
| `PV`, `Load`, `Price` | Yao et al. (2025), identical to `Microgrid_data.csv` (PV and load in W; the script converts them to kW) | Yes: forecast targets and lagged inputs |
| `Unmeet_kWh_`, `CI_gco2_kWh_` | Yao et al. (2025), identical to `Microgrid_data.csv` | No |
| `EV_SoC`, `Vehicle_Count` | Synthetic, added by the authors (see below) | Yes: lagged inputs only |
| `EV_Charging_kW`, `EV_Discharging_kW` | Synthetic, added by the authors (see below) | No |
| `SoC` | Synthetic, added by the authors; origin not documented | No (read only by an illustrative clustering whose plots are not in the paper) |

The source dataset contains no EV data. The four EV columns are synthetic and are not measured data. They were generated with a generative AI assistant (ChatGPT). `EV_Charging_kW`, `EV_Discharging_kW` and `Vehicle_Count` follow the hour-of-day means of the corresponding columns of a public Kaggle file, `EV_Capacity_Reliability_Dataset.csv` (Kaggle dataset ID 8545262, downloaded 22 April 2026), with lower variance; that file is not redistributed here. `EV_SoC` equals 0.95 in 99.0% of the hours. EV SoC and vehicle count enter the forecasters only as lagged inputs (Section 3 of the paper); their absolute correlation with PV, load or price is at most 0.11 at every lead and lag up to 24 h. The EV dispatch scenario (40 kWh battery, arrival SoC 35%, departure requirement 70%, 3.6 kW limit, 2.0 kWh V2G service in 17:00–21:00) is set by fixed parameters in the script and does not depend on these columns.

If you use the PV, load and price data, please cite: F. Yao, W. Zhao, M. Forshaw, Y. Song, "A holistic power optimization approach for microgrid control based on deep reinforcement learning", *Neurocomputing* 654 (2025) 131375.

## How to reproduce the paper

Run all scripts from this folder.

1. **`fcm_tsk_pso_de_EV_V2G_multiday_FFNN_LSTM_V3.m`** is the main script. It runs both stages:
   - **Stage A:** 72 HTSK forecasters plus benchmarks B1–B5, then forecasts for all 1,312 test windows.
   - **Stage B:** PSO and DE dispatch for the representative day (2012-11-07, 20 runs) and all 55 test days (10 runs per day), plus the ablations, the oracle-, persistence- and ridge-driven dispatch, and the demand-charge sweep.

   It writes:
   - `result_log_V3.txt`, the console log
   - `rerun_results_V3.mat`, the results archive
   - `multiday_results_55days_10runs_V3.csv`
   - the figure windows

   The full run takes many hours. All seeds are fixed, and the LSTM is trained on the CPU for bit-reproducibility. If `stageA_htsk_models.mat` is present, the script checks the re-identified HTSK consequents against it; the log reports `max |delta consequent| = 0`.
2. **`analyze_rerun_results_V3('rerun_results_V3.mat', 'analysis_V3')`** computes all statistics. It writes the CSV tables in `analysis_V3/` and `analysis_V3/analysis_log_V3.txt`.
3. **`make_figs_v4('analysis_V3', 'figures')`** redraws Figs. 2, 4 and 7 from those CSVs.

## Where each result comes from

| Paper item | File |
|---|---|
| Table 3 (HTSK structure and firing) | `analysis_V3/stageA_structure.csv`, `analysis_V3/htsk_firing.csv` |
| Table 4 (forecast accuracy) | `analysis_V3/forecast_accuracy_test.csv`; "Product TSK" row: see `supplementary_V2_diagnostics/` |
| Table 5, Fig. 2 (DM-HLN tests) | `analysis_V3/dm_summary.csv`, `analysis_V3/dm_per_horizon.csv` |
| 55-day forecast comparison (Sec. 8.2) | `analysis_V3/forecast_multiday.csv` |
| Fig. 4 (rule firing by hour) | `analysis_V3/htsk_rule_by_hour.csv` |
| Table 6 (representative day) | `analysis_V3/single_day_dispatch.csv` |
| Table 7, value of forecasts | `analysis_V3/dispatch_multiday.csv`, `analysis_V3/value_of_forecast.csv`, `analysis_V3/ablations.csv`, `analysis_V3/ev_v2g_peak.csv` |
| Table 8 (PSO vs DE) | `analysis_V3/pso_vs_de.csv` |
| Table 9, Fig. 7 (demand-charge sweep), payback | `analysis_V3/rho_sweep.csv`, `analysis_V3/payback.csv` |
| Validation MSE ratios HTSK/B5 (acceptance rule) | `result_log_V3.txt` ("Mean validation MSE HTSK vs ridge"); `supplementary_V2_diagnostics/stageA_htsk_select.m` |

Fig. 1 is a drawing. Figs. 3, 5 and 6 are drawn by the main script and were saved from the figure windows. The figure files used in the paper are in `figures/`:

| File | Figure |
|---|---|
| `framework.pdf` | Fig. 1 |
| `dm_per_horizon_v4.eps` | Fig. 2 |
| `pvmmf.eps`, `loadmmf.eps`, `pricemmf.eps` | Fig. 3 |
| `htsk_rule_by_hour_h1.eps` | Fig. 4 |
| `ffnn_compare.eps` | Fig. 5 |
| `dispatch.eps` | Fig. 6 |
| `rho_sweep_v4.eps` | Fig. 7 |

**Names in the code versus the paper:**

| Code | Paper |
|---|---|
| `fcm` (column names, CSVs) | HTSK |
| `b2`, "Persistence" | B2 seasonal persistence |
| `ridge` | B5 |
| "DE (dither)" | adaptive DE |
| "DE (standard)" | standard DE |
| `S3a no-V2G` | S3a |
| "Oracle" | perfect-forecast dispatch |

## supplementary_V2_diagnostics/

These scripts produced the results on the product-T-norm FCM-TSK model: Sec. 8.1 and the "Product TSK" row of Table 4. They run in the workspace of the earlier version `fcm_tsk_pso_de_EV_V2G_multiday_FFNN_LSTM_V2.m` after its Stage A, using its `rerun_results_V2.mat`.

- `diag_firing_strength.m`: firing-collapse diagnostic (floor-dominated, uniform and crisp shares).
- `ablation_A0_ridge.m`: ridge versus product-T-norm FCM-TSK, with pooled DM tests.
- `stageA_htsk_select.m`: HTSK identification and the acceptance rule fixed before testing (HTSK accepted if its mean validation MSE ≤ 1.01 × ridge). It writes `stageA_htsk_models.mat`, which the V3 script uses for its reproducibility check.

The V3 script contains the same HTSK identification, so V3 alone reproduces every result except Sec. 8.1 and the Product TSK row.

## Citation

If you use this code or data, please cite the paper (full reference to be added on publication) and this archive:

Md. Alamgir Hossain, Md. Shahjahan, *Code and data for "Restoring Fuzzy Rules in High-Dimensional TSK Forecasting for BESS–V2G Microgrid Energy Management"*, Zenodo, https://doi.org/10.5281/zenodo.21427697.

## License

The code and the authors' files in this repository are released under CC BY 4.0 (see `LICENSE`). The PV, load, price, unmet-energy and carbon-intensity columns come from the district-microgrid dataset of Yao et al.; please cite their paper when you use them.
