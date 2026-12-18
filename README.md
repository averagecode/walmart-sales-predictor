# Walmart M5 Constraint-Informed Demand Forecaster (LightGBM)

Per-store retail demand forecasting pipeline on the **Kaggle M5 Forecasting - Accuracy** dataset implementing the **Constraint-Informed LightGBM Build Plan** (`context/M5_constraint-informed_LightGBM_build_plan.md`).

## Architecture & Build Plan Modules

- **Phase 0 — Store-Partitioned Ingestion (`src/preprocessing.py`)**: Melts wide sales data per store, joins `calendar` + `sell_prices` + state-matched `snap`, drops pre-launch rows, asserts exact unit-sum conservation and zero key nulls, and writes downcasted Parquet files (`data/processed/panel_by_store/{store}.parquet`).
- **Phase 1 — Exact 12-Level WRMSSE & Counterfactual PED Checker (`src/metrics.py`)**: Sparse 12-level summing matrix `S` (`scipy.sparse`), random-walk MSE scale from each series' first non-zero sale, pre-origin 28-day dollar weights, per-level bias, paired Wilcoxon signed-rank test on per-series RMSSE, and counterfactual own-price elasticity diagnostics at `+5%` and `+10%`.
- **Phase 2 & 3 — Leak-Free Features & M4 Stock-Out Censoring (`src/features.py`)**:
  - Direct lags (`28, 29, 30, 35, 42, 49, 56`), rolling `7/14/28/56` means/stds, and same-weekday demand profiles.
  - Non-ambiguous **M1** own-price features (`log_price`, `price_rel_max52`, `price_rel_dept_store`, `price_wow_change`, `discount_depth`) + static `item_base_price`, with exact counterfactual `rebuild_price_features`.
  - Intermittency (`adi_56`, `cv2_56`, `zero_run_28`, `days_since_sale_28`), `item_age`, and **M4** Poisson stock-out censoring detection ($P(L \mid \hat{\lambda}) < 10^{-3}$ for short zero runs $L < 28$).
- **Phase 4 & 5 — Baselines & Constraint Modules (`src/constraints.py`, `src/train.py`, `src/predict.py`)**:
  - **B0**: Seasonal Naive (`sales_lag_28`).
  - **B1**: Per-store Vanilla Tweedie LightGBM ($\rho = 1.1$, early-stopped on CV Fold `F5: d_1886..d_1913`, evaluated untouched on Locked Hold-Out `d_1914..d_1941`).
  - **CIML (`M1 + M2 + M3 + M4`)**: Per-store Constraint-Informed LightGBM combining **M1** monotone price splits (post-train asserted), **M2** WRMSSE-aligned row weights + Sprangers sparse hierarchical daily loss, **M3** counterfactual twin-row elasticity penalty (`+5%`/`+10%`) with Wang–Teng–Perdikaris gradient-norm balancing and per-series `init_score = log(mean_sales)`, and **M4** stock-out zero masking.
  - **M5**: Sparse conjugate-gradient WLS structural reconciliation (`wls_struct_reconcile`).

## Usage

```bash
# Run unit tests (leakage spike test, M1-M4 checks, M5 WLS coherence)
python3 -m tests.test_pipeline

# 1. Ingest store-partitioned panels (default: 2 years d_1184..d_1969 across all 10 stores)
python3 -m src.preprocessing --start-day 1184

# 2. Build Phase 3 + M4 features per store
python3 -m src.features --start-day 1184

# 3. Train per-store B1 + CIML models and run 12-level WRMSSE & Wilcoxon ablation
python3 -m src.train --both

# 4. Export full 60,980-row 28-day forecasts (reports/submissions/submission_b1.csv & submission_ciml.csv)
python3 -m src.predict --both

# 5. Train 4-week horizon-bucketed CIML models (W1=lag7, W2=lag14, W3=lag21, W4=lag28) across all 10 stores
python3 -m src.weekly_horizon
```
