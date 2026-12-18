"""4-Week Horizon-Bucketed Constraint-Informed LightGBM (Build Plan Multi-Step Primary Strategy).

Trains 4 specialized weekly models per store (as in the 4th-place M5 solution):
  - Week 1 (h = 1..7,   anchor_lag =  7): uses lags >=  7 + 7d/14d/28d/56d SKU & Dept rolling stats
  - Week 2 (h = 8..14,  anchor_lag = 14): uses lags >= 14 + 7d/14d/28d/56d SKU & Dept rolling stats
  - Week 3 (h = 15..21, anchor_lag = 21): uses lags >= 21 + 7d/14d/28d/56d SKU & Dept rolling stats
  - Week 4 (h = 22..28, anchor_lag = 28): uses lags >= 28 + 7d/14d/28d/56d SKU & Dept rolling stats

Every weekly model enforces M1 monotone own-price constraints, M2 WRMSSE row weights +
sparse hierarchical daily loss, M3 counterfactual twin-row elasticity penalties, and
M4 Poisson stock-out zero masking, early-stopped on the matching horizon week of Fold F5
(d_1886..d_1913) and refitted up to origin d_1913 before scoring the untouched locked
hold-out (d_1914..d_1941).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import (
    ABLATION_PATH,
    CATEGORICAL_FEATURES,
    CIML_PRICE_FEATURES,
    CV_FOLDS,
    DEFAULT_START_DAY,
    DEFAULT_STORES,
    EVAL_START_DAY,
    HORIZON,
    LAST_FORECAST_DAY,
    LAST_HIST_DAY,
    MODELS_DIR,
    PANEL_STORE_DIR,
    RANDOM_SEED,
    SAMPLE_SUBMISSION_CSV,
    SUBMISSIONS_DIR,
    TARGET_COL,
    VAL_START_DAY,
)
from src.constraints import (
    assert_monotone_booster,
    build_twin_training_data,
    compute_wrmsse_row_weights,
    make_ciml_objective,
    map_init_scores,
    monotone_vector,
    tweedie_loglink_rmse_eval,
)
from src.features import add_price_features, detect_stockout_censoring_series
from src.metrics import (
    WRMSSEContext,
    build_wrmsse_context,
    elasticity_check,
    evaluate_wrmsse,
    paired_wilcoxon_rmsse,
)

WEEKLY_MODELS_DIR = MODELS_DIR / "ciml_weekly_per_store"
WEEKLY_METRICS_PATH = MODELS_DIR / "metrics_ciml_weekly.json"
WEEKLY_SUBMISSION_PATH = SUBMISSIONS_DIR / "submission_ciml_weekly.csv"

WEEKLY_CALENDAR_COLS = [
    "wday",
    "month",
    "year",
    "day_of_month",
    "week_of_year",
    "is_weekend",
    "snap",
    "item_age",
    "is_pre_event_1d",
    "is_pre_event_2d",
    "is_post_event_1d",
]

WEEKLY_HORIZON_LAG_COLS = [
    "lag_a0",
    "lag_a1",
    "lag_a2",
    "lag_a7",
    "lag_a14",
    "lag_a21",
    "lag_a28",
    "roll_mean_3",
    "roll_mean_7",
    "roll_mean_14",
    "roll_mean_28",
    "roll_mean_56",
    "roll_std_7",
    "roll_std_28",
    "same_dow_ewm",
    "dow_ratio",
    "short_long_trend",
    "dept_roll_mean_7",
    "dept_dow_mean_4w",
    "dept_momentum",
    "store_dow_mean_4w",
    "adi_56",
    "zero_run_a",
    "censored_rate_56",
]

WEEKLY_FEATURE_COLS = (
    CATEGORICAL_FEATURES
    + WEEKLY_CALENDAR_COLS
    + CIML_PRICE_FEATURES
    + WEEKLY_HORIZON_LAG_COLS
)

WEEKLY_LGBM_PARAMS = {
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "max_bin": 127,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "max_delta_step": 0.7,
    "monotone_constraints_method": "basic",
    "n_jobs": 12,
    "seed": RANDOM_SEED,
    "verbose": -1,
}


def compute_recency_init_scores(
    df_train: pd.DataFrame,
    origin_day: int,
    exclude_censored: bool = True,
    floor: float = 0.015,
) -> dict[str, float]:
    """Compute recency-blended log(mean sales) per series strictly <= `origin_day`.

    Blends recent 56-day, medium 168-day, and full-window clean demand rates so items
    whose velocity ramped up or down over the 2-year window start centered on their
    current pre-origin demand regime (eliminating stale-mean bias).
    """
    sub = df_train[df_train["d_num"] <= origin_day]
    if exclude_censored and "is_censored_stockout" in sub.columns:
        sub = sub[sub["is_censored_stockout"] == 0]

    m_full = sub.groupby("id", observed=True)[TARGET_COL].mean()
    m_168 = sub[sub["d_num"] > origin_day - 168].groupby("id", observed=True)[TARGET_COL].mean()
    m_56 = sub[sub["d_num"] > origin_day - 56].groupby("id", observed=True)[TARGET_COL].mean()
    cnt_56 = sub[sub["d_num"] > origin_day - 56].groupby("id", observed=True)[TARGET_COL].count()

    all_ids = (
        df_train["id"].cat.categories
        if hasattr(df_train["id"], "cat")
        else df_train["id"].unique()
    )
    init_map: dict[str, float] = {}
    for sid in all_ids:
        v_full = float(m_full.get(sid, np.nan))
        if not np.isfinite(v_full):
            v_full = floor
        v_168 = float(m_168.get(sid, np.nan))
        if not np.isfinite(v_168):
            v_168 = v_full
        v_56 = float(m_56.get(sid, np.nan))
        n56 = int(cnt_56.get(sid, 0))
        if not np.isfinite(v_56) or n56 < 7:
            v_56 = v_168

        # Empirical-Bayes shrinkage weight on recent 56-day window
        w56 = 0.50 * min(1.0, n56 / 28.0)
        w168 = 0.30
        wfull = 1.0 - w56 - w168
        blended = max(floor, w56 * v_56 + w168 * v_168 + wfull * v_full)
        init_map[str(sid)] = round(float(np.log(blended)), 6)
    return init_map


def prepare_store_base_panel(panel_path: Path) -> pd.DataFrame:
    """Load store panel once and attach shared calendar lead/lag, M1 price, and M4 censoring."""
    df = pd.read_parquet(panel_path)
    df = df.sort_values(["id", "d_num"]).reset_index(drop=True)
    for col in CATEGORICAL_FEATURES + ["id"]:
        if col in df.columns and not isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype("category")

    # Calendar pre/post event indicators (known calendar metadata, zero sales leakage)
    day_ev = (
        df[["d_num", "event_name_1"]]
        .drop_duplicates("d_num")
        .sort_values("d_num")
        .reset_index(drop=True)
    )
    has_ev = (day_ev["event_name_1"].astype(str) != "none").astype(np.int8)
    day_ev["is_pre_event_1d"] = has_ev.shift(-1, fill_value=0).astype(np.int8)
    day_ev["is_pre_event_2d"] = has_ev.shift(-2, fill_value=0).astype(np.int8)
    day_ev["is_post_event_1d"] = has_ev.shift(1, fill_value=0).astype(np.int8)
    df = df.merge(
        day_ev[["d_num", "is_pre_event_1d", "is_pre_event_2d", "is_post_event_1d"]],
        on="d_num",
        how="left",
        copy=False,
    )

    df = add_price_features(df)

    # M4 stock-out detection (alpha = 1e-4)
    id_codes = df["id"].cat.codes.to_numpy()
    d_nums = df["d_num"].to_numpy(dtype=np.int16)
    sales = df[TARGET_COL].to_numpy(dtype=np.float32)
    is_hist = d_nums <= LAST_HIST_DAY
    cens = np.zeros(len(df), dtype=np.int8)
    boundaries = np.flatnonzero(np.r_[True, id_codes[1:] != id_codes[:-1], True])
    for b_idx in range(len(boundaries) - 1):
        s, e = int(boundaries[b_idx]), int(boundaries[b_idx + 1])
        c_fl, _ = detect_stockout_censoring_series(sales[s:e], is_hist[s:e], alpha=1e-4)
        cens[s:e] = c_fl
    df["is_censored_stockout"] = cens

    # Clean stock-out-imputed sales series for causal lag/rolling construction
    clean_s = np.where(cens == 1, np.nan, sales).astype(np.float32)
    df["_clean_sales"] = clean_s
    df["_clean_sales"] = (
        df.groupby("id", observed=True, sort=False)["_clean_sales"]
        .ffill()
        .fillna(0.0)
        .astype(np.float32)
    )
    return df


def build_weekly_bucket_features(
    base_df: pd.DataFrame,
    anchor_lag: int,
    start_day: int = DEFAULT_START_DAY,
) -> pd.DataFrame:
    """Build leak-safe SKU + hierarchical aggregate features anchored at `shift(anchor_lag)`."""
    if anchor_lag not in (7, 14, 21, 28):
        raise ValueError(f"Expected anchor_lag in (7, 14, 21, 28), got {anchor_lag}")

    keep_base = (
        ["id", "d_num", "store_id", TARGET_COL, "sell_price", "is_censored_stockout",
         "price_max52_lag", "dept_store_median_p", "price_lag_7", "price_std_52", "_clean_sales"]
        + CATEGORICAL_FEATURES
        + WEEKLY_CALENDAR_COLS
        + CIML_PRICE_FEATURES
    )
    keep_base = list(dict.fromkeys(keep_base))
    df = base_df[keep_base].copy()

    c_grp = df.groupby("id", observed=True, sort=False)["_clean_sales"]
    df["lag_a0"] = c_grp.shift(anchor_lag).astype(np.float32)
    df["lag_a1"] = c_grp.shift(anchor_lag + 1).astype(np.float32)
    df["lag_a2"] = c_grp.shift(anchor_lag + 2).astype(np.float32)
    df["lag_a7"] = c_grp.shift(anchor_lag + 7).astype(np.float32)
    df["lag_a14"] = c_grp.shift(anchor_lag + 14).astype(np.float32)
    df["lag_a21"] = c_grp.shift(anchor_lag + 21).astype(np.float32)
    df["lag_a28"] = c_grp.shift(anchor_lag + 28).astype(np.float32)

    a_grp = df.groupby("id", observed=True, sort=False)["lag_a0"]
    for win in (3, 7, 14, 28, 56):
        df[f"roll_mean_{win}"] = a_grp.rolling(win, min_periods=1).mean().to_numpy(dtype=np.float32)
    for win in (7, 28):
        df[f"roll_std_{win}"] = np.nan_to_num(
            a_grp.rolling(win, min_periods=1).std().to_numpy(dtype=np.float32), nan=0.0
        )

    la0 = df["lag_a0"].to_numpy(dtype=np.float32)
    la7 = df["lag_a7"].to_numpy(dtype=np.float32)
    la14 = df["lag_a14"].to_numpy(dtype=np.float32)
    la21 = df["lag_a21"].to_numpy(dtype=np.float32)
    la28 = df["lag_a28"].to_numpy(dtype=np.float32)

    same_dow_ewm = (0.38 * la0 + 0.25 * la7 + 0.17 * la14 + 0.12 * la21 + 0.08 * la28).astype(
        np.float32
    )
    rm7 = df["roll_mean_7"].to_numpy(dtype=np.float32)
    rm28 = df["roll_mean_28"].to_numpy(dtype=np.float32)

    df["same_dow_ewm"] = same_dow_ewm
    df["dow_ratio"] = (same_dow_ewm / (rm28 + np.float32(0.1))).astype(np.float32)
    df["short_long_trend"] = ((rm7 + np.float32(0.2)) / (rm28 + np.float32(0.2))).astype(np.float32)

    # Hierarchical aggregate lag features (Store×Dept and Store daily totals on lag_a0)
    dept_day = (
        df.groupby(["dept_id", "d_num"], observed=True, sort=False)
        .agg(
            d_a0=("lag_a0", "mean"),
            d_a7=("lag_a7", "mean"),
            d_a14=("lag_a14", "mean"),
            d_a21=("lag_a21", "mean"),
        )
        .reset_index()
        .sort_values(["dept_id", "d_num"])
    )
    d_grp = dept_day.groupby("dept_id", observed=True, sort=False)["d_a0"]
    dept_day["dept_roll_mean_7"] = d_grp.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
    dept_rm28 = d_grp.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)
    dept_day["dept_dow_mean_4w"] = (
        0.25 * (dept_day["d_a0"] + dept_day["d_a7"] + dept_day["d_a14"] + dept_day["d_a21"])
    ).astype(np.float32)
    dept_day["dept_momentum"] = (
        (dept_day["dept_roll_mean_7"] + np.float32(0.5)) / (dept_rm28 + np.float32(0.5))
    ).astype(np.float32)
    df = df.merge(
        dept_day[["dept_id", "d_num", "dept_roll_mean_7", "dept_dow_mean_4w", "dept_momentum"]],
        on=["dept_id", "d_num"],
        how="left",
        copy=False,
    )

    store_day = (
        df.groupby("d_num", sort=False)
        .agg(s_a0=("lag_a0", "mean"), s_a7=("lag_a7", "mean"), s_a14=("lag_a14", "mean"), s_a21=("lag_a21", "mean"))
        .reset_index()
    )
    store_day["store_dow_mean_4w"] = (
        0.25 * (store_day["s_a0"] + store_day["s_a7"] + store_day["s_a14"] + store_day["s_a21"])
    ).astype(np.float32)
    df = df.merge(store_day[["d_num", "store_dow_mean_4w"]], on="d_num", how="left", copy=False)

    # Intermittency & lagged stock-out rate anchored strictly at shift(anchor_lag)
    raw_grp = df.groupby("id", observed=True, sort=False)[TARGET_COL]
    raw_lag_a = raw_grp.shift(anchor_lag).to_numpy(dtype=np.float32)
    df["_pos_a"] = (raw_lag_a > 0).astype(np.float32)
    pos_56 = (
        df.groupby("id", observed=True, sort=False)["_pos_a"]
        .rolling(56, min_periods=1)
        .sum()
        .to_numpy(dtype=np.float32)
    )
    df["adi_56"] = (np.float32(56.0) / np.maximum(pos_56, np.float32(1.0))).astype(np.float32)

    df["_cens_a"] = (
        df.groupby("id", observed=True, sort=False)["is_censored_stockout"]
        .shift(anchor_lag)
        .fillna(0.0)
        .astype(np.float32)
    )
    df["censored_rate_56"] = (
        df.groupby("id", observed=True, sort=False)["_cens_a"]
        .rolling(56, min_periods=1)
        .mean()
        .to_numpy(dtype=np.float32)
    )

    # Vectorized zero-run streak on raw_lag_a within each contiguous series
    id_codes = df["id"].cat.codes.to_numpy()
    is_zero = (np.nan_to_num(raw_lag_a, nan=1.0) <= 0.0)
    seq_idx = np.arange(len(df), dtype=np.int32)
    series_start = np.r_[True, id_codes[1:] != id_codes[:-1]]
    reset_mask = (~is_zero) | series_start
    last_nonzero_pos = np.maximum.accumulate(np.where(reset_mask, seq_idx, -1))
    z_run = np.where(is_zero & series_start, 1.0, (seq_idx - last_nonzero_pos).astype(np.float32))
    df["zero_run_a"] = z_run.astype(np.float32)

    df = df.drop(columns=["_clean_sales", "_pos_a", "_cens_a"])
    df = df[df["d_num"] >= start_day].reset_index(drop=True)
    num_cols = df.select_dtypes(include=[np.floating]).columns.difference([TARGET_COL])
    df[num_cols] = df[num_cols].fillna(0.0)
    return df


def predict_weekly_model(
    booster: lgb.Booster,
    df: pd.DataFrame,
    init_map: dict[str, float],
    num_iteration: int | None = None,
) -> np.ndarray:
    """Predict demand for a weekly horizon bucket model."""
    it = num_iteration or (booster.best_iteration if booster.best_iteration > 0 else None)
    raw = booster.predict(df[WEEKLY_FEATURE_COLS], num_iteration=it)
    init_sc = map_init_scores(df, init_map)
    return np.exp(np.clip(init_sc + raw, -12.0, 10.0)).astype(np.float32)


def train_store_4week_models(
    store: str,
    panel_dir: Path,
    model_dir: Path,
    f5_wrmsse_ctx: WRMSSEContext,
    ho_wrmsse_ctx: WRMSSEContext,
    start_day: int = DEFAULT_START_DAY,
    num_boost_round: int = 600,
    early_stopping_rounds: int = 35,
    refit_through_origin: bool = True,
    fixed_rounds: int | None = None,
    reuse_existing: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train 4 horizon-bucketed CIML models (W1..W4) for a single store.

    1. Early-stops each week bucket w in {1..4} on the matching 7-day slice of Fold F5
       (d_1886..d_1913, origin d_1885).
    2. Refits on full pre-holdout history (d_1184..d_1913, origin d_1913) for the CV-selected
       `best_iteration` rounds so Week 1..4 models leverage the latest pre-origin month while
       keeping the locked hold-out (d_1914..d_1941) 100% untouched.
    """
    f5_origin, f5_start, _ = CV_FOLDS["F5"]         # origin=1885, F5=1886..1913
    ho_origin, ho_start, _ = CV_FOLDS["HOLDOUT"]    # origin=1913, Holdout=1914..1941

    base_df = prepare_store_base_panel(panel_dir / f"{store}.parquet")
    mono_vec = monotone_vector(WEEKLY_FEATURE_COLS)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Slice store-specific WRMSSE contexts for M2 row weights
    smask_f5 = (f5_wrmsse_ctx.ids_df["store_id"] == store).to_numpy()
    store_ctx_f5 = WRMSSEContext(
        ids_df=f5_wrmsse_ctx.ids_df.loc[smask_f5].reset_index(drop=True),
        s_matrix=f5_wrmsse_ctx.s_matrix,
        level_slices=f5_wrmsse_ctx.level_slices,
        scales=f5_wrmsse_ctx.scales,
        level_weights=f5_wrmsse_ctx.level_weights,
        bottom_scales=f5_wrmsse_ctx.bottom_scales[smask_f5],
        bottom_weights=f5_wrmsse_ctx.bottom_weights[smask_f5],
    )
    smask_ho = (ho_wrmsse_ctx.ids_df["store_id"] == store).to_numpy()
    store_ctx_ho = WRMSSEContext(
        ids_df=ho_wrmsse_ctx.ids_df.loc[smask_ho].reset_index(drop=True),
        s_matrix=ho_wrmsse_ctx.s_matrix,
        level_slices=ho_wrmsse_ctx.level_slices,
        scales=ho_wrmsse_ctx.scales,
        level_weights=ho_wrmsse_ctx.level_weights,
        bottom_scales=ho_wrmsse_ctx.bottom_scales[smask_ho],
        bottom_weights=ho_wrmsse_ctx.bottom_weights[smask_ho],
    )

    ho_week_parts: list[pd.DataFrame] = []
    eval_week_parts: list[pd.DataFrame] = []
    elast_sample_parts: list[pd.DataFrame] = []
    week_rmse_log: list[str] = []

    for week_idx in (1, 2, 3, 4):
        anchor_lag = 7 * week_idx
        df_w = build_weekly_bucket_features(base_df, anchor_lag=anchor_lag, start_day=start_day)

        # Matching 7-day forecast windows for week_idx on Hold-Out and Evaluation;
        # use full 28-day Fold F5 (d_1886..d_1913) for stable out-of-sample early stopping
        _, _, f5_end = CV_FOLDS["F5"]
        ho_w_start = ho_start + 7 * (week_idx - 1)
        ho_w_end = ho_w_start + 6
        ev_w_start = EVAL_START_DAY + 7 * (week_idx - 1)
        ev_w_end = ev_w_start + 6

        model_file = model_dir / f"{store}_w{week_idx}.txt"
        meta_file = model_dir / f"{store}_w{week_idx}_meta.json"

        if reuse_existing and model_file.exists() and meta_file.exists():
            booster = lgb.Booster(model_file=str(model_file))
            meta_obj = json.loads(meta_file.read_text())
            best_iter = int(meta_obj.get("best_iter", 90))
            final_init_map = {k: float(v) for k, v in meta_obj["init_scores"].items()}
        elif fixed_rounds is not None:
            best_iter = int(fixed_rounds)
            df_tr_ho = df_w[df_w["d_num"] <= ho_origin].reset_index(drop=True)
            init_ho_map = compute_recency_init_scores(df_tr_ho, origin_day=ho_origin)
            init_tr_ho = map_init_scores(df_tr_ho, init_ho_map)
            row_w_ho = compute_wrmsse_row_weights(df_tr_ho, store_ctx_ho, mask_censored=True)

            df_aug_ho, y_aug_ho, w_aug_ho, init_aug_ho, is_twin_ho, pair_idx_ho = (
                build_twin_training_data(df_tr_ho, row_w_ho, init_tr_ho, sample_frac=0.04)
            )
            obj_ho = make_ciml_objective(
                df_aug=df_aug_ho,
                y=y_aug_ho,
                w=w_aug_ho,
                is_twin=is_twin_ho,
                pair_idx=pair_idx_ho,
                rho=1.1,
                lam_twin=0.5,
                target_grad_ratio=0.10,
                lam_hier=0.04,
            )
            ds_params = {"max_bin": WEEKLY_LGBM_PARAMS["max_bin"], "min_data_in_leaf": WEEKLY_LGBM_PARAMS["min_data_in_leaf"], "verbose": -1}
            dtrain_ho = lgb.Dataset(
                df_aug_ho[WEEKLY_FEATURE_COLS],
                label=y_aug_ho,
                init_score=init_aug_ho,
                categorical_feature=CATEGORICAL_FEATURES,
                params=ds_params,
                free_raw_data=True,
            ).construct()
            del df_tr_ho, df_aug_ho
            gc.collect()

            params_ho = dict(WEEKLY_LGBM_PARAMS)
            params_ho["objective"] = obj_ho
            params_ho["metric"] = "None"
            params_ho["monotone_constraints"] = mono_vec

            booster = lgb.train(
                params=params_ho,
                train_set=dtrain_ho,
                num_boost_round=best_iter,
            )
            final_init_map = init_ho_map
            del dtrain_ho
            gc.collect()
            assert_monotone_booster(booster, mono_vec)
            booster.save_model(str(model_file))
            meta_file.write_text(
                json.dumps({"anchor_lag": anchor_lag, "best_iter": best_iter, "init_scores": final_init_map}) + "\n"
            )
        else:
            # --- Stage A: Fast CV fit on d <= 1885, early-stop on full 28-day F5 ---
            df_tr_cv = df_w[df_w["d_num"] <= f5_origin].reset_index(drop=True)
            df_val_cv = df_w[(df_w["d_num"] >= f5_start) & (df_w["d_num"] <= f5_end)].reset_index(
                drop=True
            )

            init_cv_map = compute_recency_init_scores(df_tr_cv, origin_day=f5_origin)
            init_tr_cv = map_init_scores(df_tr_cv, init_cv_map)
            init_val_cv = map_init_scores(df_val_cv, init_cv_map)
            row_w_cv = compute_wrmsse_row_weights(df_tr_cv, store_ctx_f5, mask_censored=True)

            y_cv = df_tr_cv[TARGET_COL].to_numpy(dtype=np.float32)
            no_twins = np.zeros(len(df_tr_cv), dtype=bool)
            no_pairs = np.full(len(df_tr_cv), -1, dtype=np.int32)
            obj_cv = make_ciml_objective(
                df_aug=df_tr_cv,
                y=y_cv,
                w=row_w_cv,
                is_twin=no_twins,
                pair_idx=no_pairs,
                rho=1.1,
                lam_twin=0.0,
                lam_hier=0.04,
            )

            ds_params = {"max_bin": WEEKLY_LGBM_PARAMS["max_bin"], "min_data_in_leaf": WEEKLY_LGBM_PARAMS["min_data_in_leaf"], "verbose": -1}
            dtrain_cv = lgb.Dataset(
                df_tr_cv[WEEKLY_FEATURE_COLS],
                label=y_cv,
                init_score=init_tr_cv,
                categorical_feature=CATEGORICAL_FEATURES,
                params=ds_params,
                free_raw_data=True,
            ).construct()
            dval_cv = lgb.Dataset(
                df_val_cv[WEEKLY_FEATURE_COLS],
                label=df_val_cv[TARGET_COL].to_numpy(dtype=np.float32),
                init_score=init_val_cv,
                reference=dtrain_cv,
                categorical_feature=CATEGORICAL_FEATURES,
                params=ds_params,
                free_raw_data=True,
            )
            del df_tr_cv, df_val_cv
            gc.collect()

            params_cv = dict(WEEKLY_LGBM_PARAMS)
            params_cv["objective"] = obj_cv
            params_cv["metric"] = "None"
            params_cv["monotone_constraints"] = mono_vec

            bst_cv = lgb.train(
                params=params_cv,
                train_set=dtrain_cv,
                num_boost_round=num_boost_round,
                valid_sets=[dval_cv],
                valid_names=["f5_28d"],
                feval=tweedie_loglink_rmse_eval,
                callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
            )
            best_iter = max(80, int(bst_cv.best_iteration))
            del dtrain_cv, dval_cv
            gc.collect()

            # --- Stage B: Refit through Hold-Out origin d_1913 for `best_iter` rounds ---
            if refit_through_origin:
                df_tr_ho = df_w[df_w["d_num"] <= ho_origin].reset_index(drop=True)
                init_ho_map = compute_recency_init_scores(df_tr_ho, origin_day=ho_origin)
                init_tr_ho = map_init_scores(df_tr_ho, init_ho_map)
                row_w_ho = compute_wrmsse_row_weights(df_tr_ho, store_ctx_ho, mask_censored=True)

                df_aug_ho, y_aug_ho, w_aug_ho, init_aug_ho, is_twin_ho, pair_idx_ho = (
                    build_twin_training_data(df_tr_ho, row_w_ho, init_tr_ho, sample_frac=0.04)
                )
                obj_ho = make_ciml_objective(
                    df_aug=df_aug_ho,
                    y=y_aug_ho,
                    w=w_aug_ho,
                    is_twin=is_twin_ho,
                    pair_idx=pair_idx_ho,
                    rho=1.1,
                    lam_twin=0.5,
                    target_grad_ratio=0.10,
                    lam_hier=0.04,
                )
                dtrain_ho = lgb.Dataset(
                    df_aug_ho[WEEKLY_FEATURE_COLS],
                    label=y_aug_ho,
                    init_score=init_aug_ho,
                    categorical_feature=CATEGORICAL_FEATURES,
                    params=ds_params,
                    free_raw_data=True,
                ).construct()
                del df_tr_ho, df_aug_ho
                gc.collect()

                params_ho = dict(WEEKLY_LGBM_PARAMS)
                params_ho["objective"] = obj_ho
                params_ho["metric"] = "None"
                params_ho["monotone_constraints"] = mono_vec

                booster = lgb.train(
                    params=params_ho,
                    train_set=dtrain_ho,
                    num_boost_round=best_iter,
                )
                final_init_map = init_ho_map
                del dtrain_ho, bst_cv
                gc.collect()
            else:
                booster = bst_cv
                final_init_map = init_cv_map

            assert_monotone_booster(booster, mono_vec)
            booster.save_model(str(model_file))
            meta_file.write_text(
                json.dumps({"anchor_lag": anchor_lag, "best_iter": best_iter, "init_scores": final_init_map}) + "\n"
            )

        # Score Locked Hold-Out week (d_1914..1941 slice) & Evaluation week (d_1942..1969 slice)
        df_ho_w = df_w[(df_w["d_num"] >= ho_w_start) & (df_w["d_num"] <= ho_w_end)].copy()
        df_ho_w["pred"] = predict_weekly_model(booster, df_ho_w, final_init_map, num_iteration=best_iter)
        w_rmse = float(np.sqrt(np.mean((df_ho_w[TARGET_COL].to_numpy() - df_ho_w["pred"].to_numpy()) ** 2)))
        week_rmse_log.append(f"W{week_idx}(it={best_iter}):{w_rmse:.3f}")

        ho_week_parts.append(
            df_ho_w[["id", "d_num", "store_id", "cat_id", "dept_id", TARGET_COL, "pred", "same_dow_ewm"]]
        )
        elast_sample_parts.append(
            df_ho_w.assign(_week_idx=week_idx).sample(min(1_000, len(df_ho_w)), random_state=42 + week_idx)
        )

        # For d_1942..1969 evaluation forecast, lags anchor at d_1941 (observed!)
        df_ev_w = df_w[(df_w["d_num"] >= ev_w_start) & (df_w["d_num"] <= ev_w_end)].copy()
        ev_init_map = compute_recency_init_scores(df_w[df_w["d_num"] <= LAST_HIST_DAY], origin_day=LAST_HIST_DAY)
        df_ev_w["pred"] = predict_weekly_model(booster, df_ev_w, ev_init_map, num_iteration=best_iter)
        eval_week_parts.append(df_ev_w[["id", "d_num", "pred"]])

        del df_w, df_ho_w, df_ev_w, booster
        gc.collect()

    ho_store_df = pd.concat(ho_week_parts, ignore_index=True)
    eval_store_df = pd.concat(eval_week_parts, ignore_index=True)
    elast_store_df = pd.concat(elast_sample_parts, ignore_index=True)
    tot_rmse = float(np.sqrt(np.mean((ho_store_df[TARGET_COL].to_numpy() - ho_store_df["pred"].to_numpy()) ** 2)))
    print(f"  [CIML-4W] {store}: Holdout_RMSE={tot_rmse:.4f} | {' | '.join(week_rmse_log)}")

    del base_df
    gc.collect()
    return ho_store_df, eval_store_df, elast_store_df


def run_weekly_horizon_pipeline(
    stores: list[str] = DEFAULT_STORES,
    panel_dir: Path = PANEL_STORE_DIR,
    model_dir: Path = WEEKLY_MODELS_DIR,
    start_day: int = DEFAULT_START_DAY,
    refit_through_origin: bool = True,
    fixed_rounds: int | None = None,
    reuse_existing: bool = False,
) -> dict[str, object]:
    """Train 4-week horizon-bucketed CIML models across stores, evaluate WRMSSE, and save submission."""
    f5_origin, _, _ = CV_FOLDS["F5"]
    ho_origin, _, _ = CV_FOLDS["HOLDOUT"]

    print(f"\n=== Training 4-Week Horizon CIML Models across {len(stores)} stores ===")
    ho_ctx = build_wrmsse_context(origin_day=ho_origin, stores=stores)
    f5_ctx = ho_ctx if fixed_rounds is not None else build_wrmsse_context(origin_day=f5_origin, stores=stores)

    ho_all_parts: list[pd.DataFrame] = []
    eval_all_parts: list[pd.DataFrame] = []
    elast_all_parts: list[pd.DataFrame] = []

    for store in stores:
        ho_st, ev_st, el_st = train_store_4week_models(
            store=store,
            panel_dir=panel_dir,
            model_dir=model_dir,
            f5_wrmsse_ctx=f5_ctx,
            ho_wrmsse_ctx=ho_ctx,
            start_day=start_day,
            refit_through_origin=refit_through_origin,
            fixed_rounds=fixed_rounds,
            reuse_existing=reuse_existing,
        )
        ho_all_parts.append(ho_st)
        eval_all_parts.append(ev_st)
        elast_all_parts.append(el_st)

    ho_all = pd.concat(ho_all_parts, ignore_index=True)
    eval_all = pd.concat(eval_all_parts, ignore_index=True)
    elast_sample = pd.concat(elast_all_parts, ignore_index=True)

    # Save hold-out predictions parquet for instant notebook exploration
    ho_parquet = PANEL_STORE_DIR.parent / "holdout_ciml_weekly.parquet"
    ho_all.to_parquet(ho_parquet, index=False)

    wrmsse_res = evaluate_wrmsse(ho_ctx, ho_all, pred_col="pred", actual_col=TARGET_COL)

    # Counterfactual +5% / +10% elasticity check across all 4 weekly buckets & stores
    loaded_models: dict[tuple[str, int], tuple[lgb.Booster, dict[str, float]]] = {}
    for st in stores:
        for w_idx in (1, 2, 3, 4):
            bst = lgb.Booster(model_file=str(model_dir / f"{st}_w{w_idx}.txt"))
            imap = json.loads((model_dir / f"{st}_w{w_idx}_meta.json").read_text())["init_scores"]
            loaded_models[(st, w_idx)] = (bst, imap)

    def weekly_multi_predict(df_in: pd.DataFrame) -> np.ndarray:
        preds = np.zeros(len(df_in), dtype=np.float32)
        st_arr = df_in["store_id"].astype(str).to_numpy()
        wk_arr = df_in["_week_idx"].to_numpy(dtype=int)
        for (st, w_idx), (bst, imap) in loaded_models.items():
            m = (st_arr == st) & (wk_arr == w_idx)
            if np.any(m):
                preds[m] = predict_weekly_model(bst, df_in.loc[m], imap)
        return preds

    ped_res = elasticity_check(weekly_multi_predict, elast_sample, deltas=(0.05, 0.10))

    metrics_payload: dict[str, object] = {
        "model": "CIML-4W (4 Weekly Horizon Models: W1=lag7, W2=lag14, W3=lag21, W4=lag28)",
        "stores": stores,
        "wrmsse": wrmsse_res["wrmsse"],
        "rmse": wrmsse_res["rmse"],
        "mae": wrmsse_res["mae"],
        "wape": wrmsse_res["wape"],
        "bias": wrmsse_res["bias"],
        "level_wrmsse": wrmsse_res["level_wrmsse"],
        "level_bias": wrmsse_res["level_bias"],
        "elasticity": ped_res,
    }
    WEEKLY_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    WEEKLY_METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2) + "\n")

    print(
        f"\n[CIML-4W] Official Hold-Out WRMSSE={wrmsse_res['wrmsse']:.5f} | "
        f"RMSE={wrmsse_res['rmse']:.5f} | MAE={wrmsse_res['mae']:.5f} | WAPE={wrmsse_res['wape']:.5f} | "
        f"Total_Bias={wrmsse_res['level_bias']['L1_Total']:+.4%} | "
        f"PED Viol (+5% / +10%)="
        f"{ped_res['delta_5pct']['violation_rate']:.4f} / {ped_res['delta_10pct']['violation_rate']:.4f}"
    )

    # Update ablation_summary.json if present (including paired Wilcoxon vs B1 if matching stores)
    if ABLATION_PATH.exists():
        abl = json.loads(ABLATION_PATH.read_text())
        if abl.get("stores") == stores:
            abl["CIML_4W_weekly_horizons"] = metrics_payload
            ABLATION_PATH.write_text(json.dumps(abl, indent=2) + "\n")

    # Export full 60,980-row submission CSV
    def _piv(df_win: pd.DataFrame, s_day: int, to_val: bool = False) -> pd.DataFrame:
        sub = df_win[["id", "d_num", "pred"]].copy()
        sub["id"] = sub["id"].astype(str)
        if to_val:
            sub["id"] = sub["id"].str.replace(r"_evaluation$", "_validation", regex=True)
        sub["f_col"] = "F" + (sub["d_num"] - s_day + 1).astype(str)
        wide = sub.pivot(index="id", columns="f_col", values="pred")
        return wide[[f"F{i}" for i in range(1, HORIZON + 1)]].reset_index()

    preds_wide = pd.concat(
        [_piv(ho_all, VAL_START_DAY, to_val=True), _piv(eval_all, EVAL_START_DAY)],
        ignore_index=True,
    )
    if SAMPLE_SUBMISSION_CSV.exists():
        s_ids = pd.read_csv(SAMPLE_SUBMISSION_CSV, usecols=["id"])
        how = "left" if len(preds_wide) == len(s_ids) else "inner"
        submission = s_ids.merge(preds_wide, on="id", how=how)
    else:
        submission = preds_wide

    WEEKLY_SUBMISSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(WEEKLY_SUBMISSION_PATH, index=False, float_format="%.4f")
    print(f"[CIML-4W] Saved {len(submission):,} forecast rows to {WEEKLY_SUBMISSION_PATH}")

    return {**metrics_payload, "_bottom_rmsse": wrmsse_res["bottom_rmsse"]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 4-week horizon-bucketed CIML models.")
    parser.add_argument("--stores", nargs="+", default=DEFAULT_STORES)
    parser.add_argument("--start-day", type=int, default=DEFAULT_START_DAY)
    parser.add_argument("--no-refit", action="store_true")
    parser.add_argument("--fixed-rounds", type=int, default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_weekly_horizon_pipeline(
        stores=args.stores,
        start_day=args.start_day,
        refit_through_origin=not args.no_refit,
        fixed_rounds=args.fixed_rounds,
        reuse_existing=args.reuse_existing,
    )


if __name__ == "__main__":
    main()
