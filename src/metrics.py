"""Phase 1: Exact 12-level M5 WRMSSE, hierarchical diagnostics, and counterfactual PED checks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import wilcoxon

from src.config import CALENDAR_CSV, HORIZON, ID_COLS, SALES_EVAL_CSV, SELL_PRICES_CSV
from src.features import rebuild_price_features

# Official 12 M5 hierarchy aggregation levels
LEVELS: list[list[str]] = [
    [],
    ["state_id"],
    ["store_id"],
    ["cat_id"],
    ["dept_id"],
    ["state_id", "cat_id"],
    ["state_id", "dept_id"],
    ["store_id", "cat_id"],
    ["store_id", "dept_id"],
    ["item_id"],
    ["item_id", "state_id"],
    ["item_id", "store_id"],
]

LEVEL_NAMES: list[str] = [
    "L1_Total",
    "L2_State",
    "L3_Store",
    "L4_Category",
    "L5_Department",
    "L6_State_Category",
    "L7_State_Department",
    "L8_Store_Category",
    "L9_Store_Department",
    "L10_Item",
    "L11_Item_State",
    "L12_Item_Store",
]


def build_summing_matrix(ids_df: pd.DataFrame) -> tuple[sp.csr_matrix, list[tuple[int, int]]]:
    """Build sparse summing matrix S (n_all_levels, n_bottom) across all 12 M5 levels."""
    clean_ids = ids_df.reset_index(drop=True)
    n_bottom = len(clean_ids)
    blocks: list[sp.csr_matrix] = []
    level_slices: list[tuple[int, int]] = []
    row_cursor = 0

    for cols in LEVELS:
        if cols:
            key = clean_ids[cols].astype(str).agg("|".join, axis=1)
        else:
            key = pd.Series("total", index=clean_ids.index)
        codes, uniques = pd.factorize(key, sort=True)
        n_agg = len(uniques)
        mat = sp.csr_matrix(
            (np.ones(n_bottom, dtype=np.float64), (codes, np.arange(n_bottom))),
            shape=(n_agg, n_bottom),
        )
        blocks.append(mat)
        level_slices.append((row_cursor, row_cursor + n_agg))
        row_cursor += n_agg

    return sp.vstack(blocks).tocsr(), level_slices


@dataclass
class WRMSSEContext:
    """Precomputed hierarchy scales and pre-origin dollar weights for a fold origin."""

    ids_df: pd.DataFrame
    s_matrix: sp.csr_matrix
    level_slices: list[tuple[int, int]]
    scales: np.ndarray           # (n_all_levels,) first-nonzero diff^2 scale
    level_weights: np.ndarray    # (n_all_levels,) normalized within each of the 12 levels
    bottom_scales: np.ndarray    # (n_bottom,)
    bottom_weights: np.ndarray   # (n_bottom,) normalized to sum to 1


def _compute_series_scales(agg_hist: np.ndarray) -> np.ndarray:
    """Compute M5 random-walk MSE scale starting from each series' first non-zero sale."""
    n_series, n_days = agg_hist.shape
    scales = np.ones(n_series, dtype=np.float64)
    nz_mask = agg_hist > 0
    has_sale = nz_mask.any(axis=1)
    first_nz = np.argmax(nz_mask, axis=1)

    for i in range(n_series):
        if not has_sale[i]:
            scales[i] = 1.0
            continue
        start = int(first_nz[i])
        if start >= n_days - 1:
            scales[i] = 1.0
            continue
        diffs = np.diff(agg_hist[i, start:])
        mse = float(np.mean(diffs * diffs))
        scales[i] = mse if mse > 1e-8 else 1.0
    return scales


def build_wrmsse_context(
    origin_day: int,
    stores: list[str] | None = None,
    sales_path: Path = SALES_EVAL_CSV,
    calendar_path: Path = CALENDAR_CSV,
    prices_path: Path = SELL_PRICES_CSV,
) -> WRMSSEContext:
    """Build exact 12-level WRMSSE scale & dollar-weight context strictly up to `origin_day`."""
    hist_cols = [f"d_{d}" for d in range(1, origin_day + 1)]
    dtype_map = {c: np.int16 for c in hist_cols}
    raw = pd.read_csv(sales_path, usecols=ID_COLS + hist_cols, dtype=dtype_map)
    if stores:
        raw = raw[raw["store_id"].isin(stores)].reset_index(drop=True)
    raw = raw.sort_values("id").reset_index(drop=True)

    ids_df = raw[ID_COLS].copy()
    y_hist = raw[hist_cols].to_numpy(dtype=np.float32)
    del raw

    s_mat, level_slices = build_summing_matrix(ids_df)
    scales = np.ones(s_mat.shape[0], dtype=np.float64)
    for r_start, r_end in level_slices:
        lvl_hist = (s_mat[r_start:r_end] @ y_hist).astype(np.float64, copy=False)
        scales[r_start:r_end] = _compute_series_scales(lvl_hist)
        del lvl_hist

    # Dollar weights from the last 28 days strictly *before* (and including) origin_day
    w_start = max(1, origin_day - HORIZON + 1)
    cal = pd.read_csv(calendar_path, usecols=["d", "wm_yr_wk"])
    cal["d_num"] = cal["d"].str.slice(2).astype(int)
    cal_28 = cal[(cal["d_num"] >= w_start) & (cal["d_num"] <= origin_day)][
        ["d_num", "wm_yr_wk"]
    ].sort_values("d_num")

    prices = pd.read_csv(
        prices_path,
        dtype={"wm_yr_wk": np.int32, "sell_price": np.float64},
    )
    if stores:
        prices = prices[prices["store_id"].isin(stores)]
    prices = prices[prices["wm_yr_wk"].isin(cal_28["wm_yr_wk"].unique())]

    # Map each of the 28 days' prices onto the sorted bottom series
    key_df = ids_df[["store_id", "item_id"]].copy()
    y_last28 = y_hist[:, (w_start - 1) : origin_day]  # (n_bottom, 28)
    dollar_28 = np.zeros(len(ids_df), dtype=np.float64)

    for col_idx, wk in enumerate(cal_28["wm_yr_wk"].to_numpy()):
        p_wk = prices[prices["wm_yr_wk"] == wk][["store_id", "item_id", "sell_price"]]
        merged_p = key_df.merge(p_wk, on=["store_id", "item_id"], how="left")["sell_price"].fillna(
            0.0
        )
        dollar_28 += y_last28[:, col_idx] * merged_p.to_numpy(dtype=np.float64)

    agg_dollars = s_mat @ dollar_28
    level_weights = np.zeros_like(agg_dollars)
    for r_start, r_end in level_slices:
        tot = float(np.sum(agg_dollars[r_start:r_end]))
        if tot > 0:
            level_weights[r_start:r_end] = agg_dollars[r_start:r_end] / tot
        else:
            level_weights[r_start:r_end] = 1.0 / max(1, r_end - r_start)

    b_start, b_end = level_slices[-1]
    return WRMSSEContext(
        ids_df=ids_df,
        s_matrix=s_mat,
        level_slices=level_slices,
        scales=scales,
        level_weights=level_weights,
        bottom_scales=scales[b_start:b_end].copy(),
        bottom_weights=level_weights[b_start:b_end].copy(),
    )


def evaluate_wrmsse(
    ctx: WRMSSEContext,
    df_preds: pd.DataFrame,
    pred_col: str = "pred",
    actual_col: str = "sales",
) -> dict[str, object]:
    """Compute exact 12-level WRMSSE, per-level bias, flat metrics, and bottom RMSSE array."""
    # Pivot predictions and actuals aligned exactly to ctx.ids_df['id']
    sub = df_preds[["id", "d_num", actual_col, pred_col]].copy()
    sub["id"] = sub["id"].astype(str)

    y_true_wide = (
        sub.pivot(index="id", columns="d_num", values=actual_col)
        .reindex(ctx.ids_df["id"].astype(str))
        .to_numpy(dtype=np.float64)
    )
    y_pred_wide = (
        sub.pivot(index="id", columns="d_num", values=pred_col)
        .reindex(ctx.ids_df["id"].astype(str))
        .to_numpy(dtype=np.float64)
    )

    agg_true = ctx.s_matrix @ y_true_wide
    agg_pred = ctx.s_matrix @ y_pred_wide
    sq_err = np.mean((agg_pred - agg_true) ** 2, axis=1)
    rmsse_all = np.sqrt(sq_err / ctx.scales)

    per_level_wrmsse: dict[str, float] = {}
    per_level_bias: dict[str, float] = {}
    for lvl_name, (r_start, r_end) in zip(LEVEL_NAMES, ctx.level_slices):
        w_l = ctx.level_weights[r_start:r_end]
        per_level_wrmsse[lvl_name] = round(float(np.sum(w_l * rmsse_all[r_start:r_end])), 5)
        sum_y = float(np.sum(agg_true[r_start:r_end]))
        sum_yhat = float(np.sum(agg_pred[r_start:r_end]))
        per_level_bias[lvl_name] = round((sum_yhat - sum_y) / sum_y, 5) if sum_y > 0 else 0.0

    overall_wrmsse = round(float(np.mean(list(per_level_wrmsse.values()))), 5)

    # Flat bottom-level accuracy metrics
    err = y_pred_wide - y_true_wide
    rmse = round(float(np.sqrt(np.mean(err ** 2))), 5)
    mae = round(float(np.mean(np.abs(err))), 5)
    denom = float(np.sum(np.abs(y_true_wide)))
    wape = round(float(np.sum(np.abs(err)) / denom), 5) if denom > 0 else 0.0
    bias = round(float(np.mean(err)), 5)

    b_start, b_end = ctx.level_slices[-1]
    return {
        "wrmsse": overall_wrmsse,
        "rmse": rmse,
        "mae": mae,
        "wape": wape,
        "bias": bias,
        "level_wrmsse": per_level_wrmsse,
        "level_bias": per_level_bias,
        "bottom_rmsse": rmsse_all[b_start:b_end],
    }


def paired_wilcoxon_rmsse(rmsse_a: np.ndarray, rmsse_b: np.ndarray) -> dict[str, float]:
    """Paired Wilcoxon signed-rank test on per-series RMSSE (Build Plan Phase 7)."""
    diff = rmsse_b - rmsse_a
    nonzero = np.abs(diff) > 1e-10
    if int(nonzero.sum()) < 10:
        return {"median_delta_rmsse": 0.0, "p_value": 1.0}
    stat = wilcoxon(diff[nonzero], alternative="two-sided")
    return {
        "median_delta_rmsse": round(float(np.median(diff)), 6),
        "mean_delta_rmsse": round(float(np.mean(diff)), 6),
        "p_value": float(stat.pvalue),
    }


def elasticity_check(
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    df_sample: pd.DataFrame,
    deltas: tuple[float, ...] = (0.05, 0.10),
    tol: float = 1e-3,
) -> dict[str, object]:
    """Counterfactual own-price elasticity check at +5% and +10% shocks (Build Plan M1/M3)."""
    base = np.maximum(predict_fn(df_sample), 0.0)
    active = base > 1e-3
    depts = df_sample["dept_id"].astype(str).to_numpy()
    out: dict[str, object] = {}

    for d in deltas:
        xc = rebuild_price_features(df_sample, price_mult=1.0 + d)
        q = np.maximum(predict_fn(xc), 0.0)
        viol = float(np.mean(q[active] > base[active] * (1.0 + tol))) if np.any(active) else 0.0
        arc_all = (np.log(q + 1e-9) - np.log(base + 1e-9)) / np.log(1.0 + d)
        med_arc = float(np.median(arc_all[active])) if np.any(active) else 0.0

        dept_arcs: dict[str, float] = {}
        for dept_name in sorted(np.unique(depts)):
            dm = active & (depts == dept_name)
            if np.any(dm):
                dept_arcs[dept_name] = round(float(np.median(arc_all[dm])), 4)

        key = f"delta_{int(round(d * 100))}pct"
        out[key] = {
            "violation_rate": round(viol, 5),
            "median_arc_elasticity": round(med_arc, 5),
            "dept_median_arc_elasticity": dept_arcs,
        }
    return out
