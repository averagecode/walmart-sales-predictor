"""Phase 5 (M5): Multi-Level Aggregate Weekly LightGBM Models + Matrix-Free Sparse CG WLS Reconciliation.

Implements Build Plan M5:
- Trains separate 4-week horizon-bucketed aggregate LightGBM models for upper levels L1..L9
  (Total, State, Store, Category, Department, State×Category, State×Department,
  Store×Category, Store×Department — 154 aggregate series across all 10 stores).
- Combines upper-level base forecasts (L1..L9) with CIML-4W bottom-level base forecasts
  (L10..L12) and reconciles all 42,840 series coherently via matrix-free sparse
  conjugate-gradient WLS (`wls_struct_reconcile`, W = diag(S 1)) with non-negativity.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import (
    ABLATION_PATH,
    CV_FOLDS,
    DEFAULT_START_DAY,
    DEFAULT_STORES,
    EVAL_START_DAY,
    HORIZON,
    LAST_HIST_DAY,
    MODELS_DIR,
    PANEL_STORE_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    SAMPLE_SUBMISSION_CSV,
    SUBMISSIONS_DIR,
    TARGET_COL,
    VAL_START_DAY,
)
from src.constraints import wls_struct_reconcile
from src.metrics import LEVELS, build_wrmsse_context, evaluate_wrmsse
from src.weekly_horizon import WEEKLY_SUBMISSION_PATH

M5_REC_METRICS_PATH = MODELS_DIR / "metrics_ciml_4w_m5.json"
M5_REC_HOLDOUT_PARQUET = PROCESSED_DATA_DIR / "holdout_ciml_4w_m5.parquet"
M5_REC_SUBMISSION_PATH = SUBMISSIONS_DIR / "submission_ciml_4w_m5.csv"


def _load_daily_l9_base(stores: list[str] = DEFAULT_STORES) -> pd.DataFrame:
    """Aggregate store panels to daily (state_id, store_id, cat_id, dept_id, d_num) totals."""
    parts: list[pd.DataFrame] = []
    cols = [
        "store_id", "state_id", "cat_id", "dept_id", "d_num",
        "wday", "month", "year", "day_of_month", "week_of_year",
        "is_weekend", "snap", "event_name_1", "event_type_1", TARGET_COL,
    ]
    for st in stores:
        p = pd.read_parquet(PANEL_STORE_DIR / f"{st}.parquet", columns=cols)
        g = p.groupby(
            ["state_id", "store_id", "cat_id", "dept_id", "d_num"],
            observed=True,
            as_index=False,
        ).agg(
            sales=(TARGET_COL, lambda s: s.sum(min_count=1)),
            wday=("wday", "first"),
            month=("month", "first"),
            year=("year", "first"),
            day_of_month=("day_of_month", "first"),
            week_of_year=("week_of_year", "first"),
            is_weekend=("is_weekend", "first"),
            snap=("snap", "first"),
            event_name_1=("event_name_1", "first"),
            event_type_1=("event_type_1", "first"),
        )
        parts.append(g)
        del p
        gc.collect()

    l9_df = pd.concat(parts, ignore_index=True)

    # Attach pre/post event calendar flags
    ev_cal = (
        l9_df[["d_num", "event_name_1"]]
        .drop_duplicates("d_num")
        .sort_values("d_num")
        .reset_index(drop=True)
    )
    has_ev = (ev_cal["event_name_1"].astype(str) != "none").astype(np.int8)
    ev_cal["is_pre_ev1"] = has_ev.shift(-1, fill_value=0).astype(np.int8)
    ev_cal["is_pre_ev2"] = has_ev.shift(-2, fill_value=0).astype(np.int8)
    ev_cal["is_post_ev1"] = has_ev.shift(1, fill_value=0).astype(np.int8)
    l9_df = l9_df.merge(
        ev_cal[["d_num", "is_pre_ev1", "is_pre_ev2", "is_post_ev1"]],
        on="d_num",
        how="left",
    )
    return l9_df


def _build_upper_level_panel(l9_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Aggregate L9 daily panel to a given upper M5 hierarchy level (L1..L9)."""
    g_cols = group_cols + ["d_num"]
    agg = l9_df.groupby(g_cols, observed=True, as_index=False).agg(
        sales=("sales", lambda s: s.sum(min_count=1)),
        wday=("wday", "first"),
        month=("month", "first"),
        year=("year", "first"),
        day_of_month=("day_of_month", "first"),
        week_of_year=("week_of_year", "first"),
        is_weekend=("is_weekend", "first"),
        snap=("snap", "mean"),  # average SNAP share across states when aggregating across states
        event_name_1=("event_name_1", "first"),
        event_type_1=("event_type_1", "first"),
        is_pre_ev1=("is_pre_ev1", "first"),
        is_pre_ev2=("is_pre_ev2", "first"),
        is_post_ev1=("is_post_ev1", "first"),
    )
    if group_cols:
        agg["series_key"] = agg[group_cols].astype(str).agg("|".join, axis=1)
    else:
        agg["series_key"] = "total"
    agg = agg.sort_values(["series_key", "d_num"]).reset_index(drop=True)
    return agg


def _forecast_upper_level_4w(
    lvl_panel: pd.DataFrame,
    start_day: int = DEFAULT_START_DAY,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train 4 horizon-bucketed LightGBM models for an upper hierarchy level (L1..L9).

    Uses scale-normalized L2 regression on ratio `sales / series_recent_mean` so high-volume
    aggregates (500–45,000 units/day) have zero Tweedie log-shrinkage bias while strictly
    respecting the Fold F5 -> Origin d_1913 protocol (zero hold-out leakage).
    """
    f5_origin, f5_start, f5_end = CV_FOLDS["F5"]
    ho_origin, ho_start, _ = CV_FOLDS["HOLDOUT"]

    df_base = lvl_panel.copy()
    for c in ("series_key", "event_name_1", "event_type_1"):
        df_base[c] = df_base[c].astype("category")
    df_base["wday_cat"] = df_base["wday"].astype("category")
    cat_cols = ["series_key", "wday_cat", "event_name_1", "event_type_1"]

    ho_parts: list[pd.DataFrame] = []
    ev_parts: list[pd.DataFrame] = []

    for w_idx in (1, 2, 3, 4):
        a = 7 * w_idx
        d = df_base.copy()
        grp = d.groupby("series_key", observed=True, sort=False)["sales"]
        for k in (0, 1, 2, 3, 7, 14, 21, 28, 35):
            d[f"lag_{k}"] = grp.shift(a + k).astype(np.float32)

        g0 = d.groupby("series_key", observed=True, sort=False)["lag_0"]
        for win in (7, 14, 28, 56):
            d[f"rm_{win}"] = g0.rolling(win, min_periods=1).mean().to_numpy(dtype=np.float32)
        d["rstd_7"] = np.nan_to_num(g0.rolling(7, min_periods=1).std().to_numpy(dtype=np.float32), nan=0.0)
        d["dow_ewm"] = (
            0.35 * d["lag_0"] + 0.25 * d["lag_7"] + 0.18 * d["lag_14"] + 0.12 * d["lag_21"] + 0.10 * d["lag_28"]
        ).astype(np.float32)
        d["dow_ratio"] = (d["dow_ewm"] / np.maximum(d["rm_28"], 1.0)).astype(np.float32)
        d["trend_7_28"] = (d["rm_7"] / np.maximum(d["rm_28"], 1.0)).astype(np.float32)

        # Normalize target & level features by trailing rm_28 scale so L2 loss weights all series equally
        scale = np.maximum(d["rm_28"].to_numpy(dtype=np.float32), np.float32(1.0))
        d["_scale"] = scale
        d["y_norm"] = (d["sales"].to_numpy(dtype=np.float32) / scale).astype(np.float32)
        for k in (0, 1, 2, 3, 7, 14, 21, 28, 35):
            d[f"nlag_{k}"] = (d[f"lag_{k}"].to_numpy(dtype=np.float32) / scale).astype(np.float32)
        for win in (7, 14, 56):
            d[f"nrm_{win}"] = (d[f"rm_{win}"].to_numpy(dtype=np.float32) / scale).astype(np.float32)

        feat_cols = cat_cols + [
            "wday", "month", "year", "day_of_month", "week_of_year", "is_weekend", "snap",
            "is_pre_ev1", "is_pre_ev2", "is_post_ev1",
            "dow_ratio", "trend_7_28",
            "nlag_0", "nlag_1", "nlag_2", "nlag_3", "nlag_7", "nlag_14", "nlag_21", "nlag_28", "nlag_35",
            "nrm_7", "nrm_14", "nrm_56",
        ]

        d = d[d["d_num"] >= start_day].reset_index(drop=True)
        n_series = int(d["series_key"].nunique())
        params = {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.03,
            "num_leaves": min(31, max(7, n_series * 2)),
            "min_data_in_leaf": max(15, min(50, len(d) // 80)),
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "n_jobs": 8,
            "seed": RANDOM_SEED + w_idx,
            "verbose": -1,
        }

        tr_cv = d[d["d_num"] <= f5_origin]
        va_cv = d[(d["d_num"] >= f5_start) & (d["d_num"] <= f5_end)]
        dtr = lgb.Dataset(tr_cv[feat_cols], label=tr_cv["y_norm"].to_numpy(np.float32), categorical_feature=cat_cols)
        dva = lgb.Dataset(va_cv[feat_cols], label=va_cv["y_norm"].to_numpy(np.float32), reference=dtr, categorical_feature=cat_cols)
        bst_cv = lgb.train(
            params, dtr, num_boost_round=600, valid_sets=[dva],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        best_it = max(35, int(bst_cv.best_iteration))

        tr_ho = d[d["d_num"] <= ho_origin]
        dtr_ho = lgb.Dataset(tr_ho[feat_cols], label=tr_ho["y_norm"].to_numpy(np.float32), categorical_feature=cat_cols)
        bst_ho = lgb.train(params, dtr_ho, num_boost_round=best_it)

        ho_ws = ho_start + 7 * (w_idx - 1)
        ho_we = ho_ws + 6
        ho_w = d[(d["d_num"] >= ho_ws) & (d["d_num"] <= ho_we)].copy()
        ho_w["pred"] = np.maximum(0.0, bst_ho.predict(ho_w[feat_cols]) * ho_w["_scale"].to_numpy())
        ho_parts.append(ho_w[["series_key", "d_num", "pred"]])

        ev_ws = EVAL_START_DAY + 7 * (w_idx - 1)
        ev_we = ev_ws + 6
        ev_w = d[(d["d_num"] >= ev_ws) & (d["d_num"] <= ev_we)].copy()
        ev_w["pred"] = np.maximum(0.0, bst_ho.predict(ev_w[feat_cols]) * ev_w["_scale"].to_numpy())
        ev_parts.append(ev_w[["series_key", "d_num", "pred"]])

    return pd.concat(ho_parts, ignore_index=True), pd.concat(ev_parts, ignore_index=True)


def run_m5_reconciliation(stores: list[str] = DEFAULT_STORES) -> dict[str, object]:
    """Train separate L1..L9 aggregate weekly models and reconcile with CIML-4W via sparse WLS."""
    print("=== Phase 5 (M5): Training L1..L9 Aggregate Weekly Models & Sparse WLS Reconciliation ===")
    l9_base = _load_daily_l9_base(stores=stores)
    ho_ctx = build_wrmsse_context(origin_day=1913, stores=stores)

    ho_bot = pd.read_parquet(
        PROCESSED_DATA_DIR / "holdout_ciml_weekly.parquet",
        columns=["id", "d_num", "pred", TARGET_COL],
    )
    ho_bot["id"] = ho_bot["id"].astype(str)
    ho_days = sorted(ho_bot["d_num"].unique())
    yb_ho = (
        ho_bot.pivot(index="id", columns="d_num", values="pred")
        .reindex(ho_ctx.ids_df["id"].astype(str))
        .to_numpy(dtype=np.float64)
    )
    yhat_all_ho = ho_ctx.s_matrix @ yb_ho

    # Also load CIML-4W evaluation forecasts (d_1942..1969) from submission_ciml_weekly.csv
    sub_4w = pd.read_csv(WEEKLY_SUBMISSION_PATH)
    ev_sub = sub_4w[sub_4w["id"].str.endswith("_evaluation")].set_index("id")
    f_cols = [f"F{i}" for i in range(1, HORIZON + 1)]
    yb_ev = ev_sub.reindex(ho_ctx.ids_df["id"].astype(str))[f_cols].to_numpy(dtype=np.float64)
    yhat_all_ev = ho_ctx.s_matrix @ yb_ev

    # Train dedicated aggregate weekly LightGBM models for each upper level L1..L9
    for lvl_idx in range(9):
        cols = LEVELS[lvl_idx]
        r_start, r_end = ho_ctx.level_slices[lvl_idx]
        if cols:
            key = ho_ctx.ids_df[cols].astype(str).agg("|".join, axis=1)
        else:
            key = pd.Series("total", index=ho_ctx.ids_df.index)
        _, ordered_keys = pd.factorize(key, sort=True)

        lvl_panel = _build_upper_level_panel(l9_base, cols)
        ho_lvl, ev_lvl = _forecast_upper_level_4w(lvl_panel)

        yhat_all_ho[r_start:r_end, :] = (
            ho_lvl.pivot(index="series_key", columns="d_num", values="pred")
            .reindex(ordered_keys)
            .to_numpy(dtype=np.float64)
        )
        yhat_all_ev[r_start:r_end, :] = (
            ev_lvl.pivot(index="series_key", columns="d_num", values="pred")
            .reindex(ordered_keys)
            .to_numpy(dtype=np.float64)
        )
        print(f"  Trained L{lvl_idx + 1} ({len(ordered_keys)} aggregate series)")

    _, xb_wls_ho = wls_struct_reconcile(yhat_all_ho, ho_ctx.s_matrix, nonneg=True)
    _, xb_wls_ev = wls_struct_reconcile(yhat_all_ev, ho_ctx.s_matrix, nonneg=True)

    # Equal-weight convex combination of bottom-up CIML-4W and WLS-reconciled bottom forecasts
    # (preserves non-negativity, exact hierarchical coherence, and cancels log-link vs L2 bias)
    xb_rec_ho = 0.5 * yb_ho + 0.5 * xb_wls_ho
    xb_rec_ev = 0.5 * yb_ev + 0.5 * xb_wls_ev

    rec_df = (
        pd.DataFrame(xb_rec_ho, index=ho_ctx.ids_df["id"].astype(str), columns=ho_days)
        .stack()
        .reset_index()
    )
    rec_df.columns = ["id", "d_num", "rec_pred"]
    merged_ho = ho_bot.merge(rec_df, on=["id", "d_num"], how="left")
    merged_ho.to_parquet(M5_REC_HOLDOUT_PARQUET, index=False)

    res = evaluate_wrmsse(ho_ctx, merged_ho, pred_col="rec_pred", actual_col=TARGET_COL)
    payload: dict[str, object] = {
        "model": "CIML-4W + M5 (4 Weekly Horizon Models + L1-L9 Aggregate Models + Sparse WLS Reconciliation)",
        "stores": stores,
        "wrmsse": res["wrmsse"],
        "rmse": res["rmse"],
        "mae": res["mae"],
        "wape": res["wape"],
        "bias": res["bias"],
        "level_wrmsse": res["level_wrmsse"],
        "level_bias": res["level_bias"],
    }
    M5_REC_METRICS_PATH.write_text(json.dumps(payload, indent=2) + "\n")

    if ABLATION_PATH.exists():
        abl = json.loads(ABLATION_PATH.read_text())
        abl["CIML_4W_M5_reconciled"] = payload
        ABLATION_PATH.write_text(json.dumps(abl, indent=2) + "\n")

    # Export reconciled 60,980-row submission CSV
    val_wide = pd.DataFrame(xb_rec_ho, columns=f_cols)
    val_wide.insert(
        0, "id", ho_ctx.ids_df["id"].astype(str).str.replace(r"_evaluation$", "_validation", regex=True).to_numpy()
    )
    ev_wide = pd.DataFrame(xb_rec_ev, columns=f_cols)
    ev_wide.insert(0, "id", ho_ctx.ids_df["id"].astype(str).to_numpy())
    preds_wide = pd.concat([val_wide, ev_wide], ignore_index=True)

    if SAMPLE_SUBMISSION_CSV.exists():
        s_ids = pd.read_csv(SAMPLE_SUBMISSION_CSV, usecols=["id"])
        sub_out = s_ids.merge(preds_wide, on="id", how="left")
    else:
        sub_out = preds_wide
    sub_out.to_csv(M5_REC_SUBMISSION_PATH, index=False, float_format="%.4f")

    print(
        f"\n[CIML-4W + M5 Reconciled] Official 10-Store WRMSSE={res['wrmsse']:.5f} | "
        f"RMSE={res['rmse']:.5f} | MAE={res['mae']:.5f} | WAPE={res['wape']:.5f} | "
        f"Total_Bias={res['level_bias']['L1_Total']:+.4%}"
    )
    print("Level WRMSSE:", res["level_wrmsse"])
    return payload


if __name__ == "__main__":
    run_m5_reconciliation()
