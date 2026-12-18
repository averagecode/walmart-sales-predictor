"""Phase 3 & Phase 5 (M4): Store-partitioned feature engineering and stock-out censoring."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_START_DAY,
    DEFAULT_STORES,
    FEATURES_STORE_DIR,
    HORIZON,
    LAST_HIST_DAY,
    PANEL_STORE_DIR,
    ROLLING_WINDOWS,
    SALES_LAGS,
    TARGET_COL,
)


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute M1-compliant monotone price features, static base price, and B1 stats.

    Historical reference denominators (`price_max52_lag`, `price_lag_7`,
    `dept_store_median_p`) are stored explicitly so counterfactual own-price
    perturbations P_t -> (1 + delta) * P_t can recompute all dynamic price features
    consistently without altering pre-today history.
    """
    if not df["id"].is_monotonic_increasing:
        df = df.sort_values(["id", "d_num"]).reset_index(drop=True)

    p_grp = df.groupby("id", observed=True, sort=False)["sell_price"]

    # Lag-7 price (week-ago price); fill initial days with current price so wow_change=0
    p_lag7 = p_grp.shift(7).fillna(df["sell_price"]).astype(np.float32)
    df["price_lag_7"] = p_lag7

    # Trailing 52-week (364-day) max & std computed on lag-7 price (invariant to current P_t)
    lag7_grp = df.groupby("id", observed=True, sort=False)["price_lag_7"]
    max52_lag = (
        lag7_grp.rolling(364, min_periods=1)
        .max()
        .to_numpy(dtype=np.float32)
    )
    std52_lag = np.nan_to_num(
        lag7_grp.rolling(364, min_periods=1).std().to_numpy(dtype=np.float32),
        nan=0.0,
    )
    df["price_max52_lag"] = np.maximum(max52_lag, np.float32(1e-3))

    # Store-department weekly median price
    dept_med = (
        df.groupby(["dept_id", "wm_yr_wk"], observed=True, sort=False)["sell_price"]
        .transform("median")
        .astype(np.float32)
    )
    df["dept_store_median_p"] = np.maximum(dept_med, np.float32(1e-3))

    # Static tier feature (sign 0 w.r.t. today's shock) & causal B1-only price-variation count
    df["item_base_price"] = df["price_max52_lag"]
    df["price_std_52"] = std52_lag
    p_lag14 = p_grp.shift(14).fillna(p_lag7).astype(np.float32)
    df["_p_chg"] = (np.abs(p_lag7 - p_lag14) > 1e-4).astype(np.int16)
    df["price_nunique"] = (
        df.groupby("id", observed=True, sort=False)["_p_chg"].cumsum().astype(np.int16)
        + np.int16(1)
    )
    df = df.drop(columns=["_p_chg"])

    # Dynamic M1 price features
    df = apply_dynamic_price_formulas(df, df["sell_price"].to_numpy(dtype=np.float32))
    return df


def apply_dynamic_price_formulas(df: pd.DataFrame, current_price: np.ndarray) -> pd.DataFrame:
    """Compute all dynamic own-price features from `current_price` and stored denominators."""
    p = np.maximum(current_price.astype(np.float32, copy=False), np.float32(1e-3))
    max52 = df["price_max52_lag"].to_numpy(dtype=np.float32)
    dept_med = df["dept_store_median_p"].to_numpy(dtype=np.float32)
    p_lag7 = np.maximum(df["price_lag_7"].to_numpy(dtype=np.float32), np.float32(1e-3))

    rel_max52 = p / max52
    df["log_price"] = np.log(p).astype(np.float32)
    df["price_rel_max52"] = rel_max52.astype(np.float32)
    df["price_rel_dept_store"] = (p / dept_med).astype(np.float32)
    df["price_wow_change"] = ((p / p_lag7) - np.float32(1.0)).astype(np.float32)
    df["discount_depth"] = (np.float32(1.0) - rel_max52).astype(np.float32)
    return df


def rebuild_price_features(df: pd.DataFrame, price_mult: float = 1.0) -> pd.DataFrame:
    """Return a copy of `df` with current price multiplied by `price_mult` and all M1 features updated."""
    out = df.copy()
    shocked_p = out["sell_price"].to_numpy(dtype=np.float32) * np.float32(price_mult)
    out["sell_price"] = shocked_p
    return apply_dynamic_price_formulas(out, shocked_p)


def detect_stockout_censoring_series(
    sales: np.ndarray,
    is_historical: np.ndarray,
    alpha: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Plan M4: Flag improbable short zero runs (L < 28) while priced as stock-outs.

    For each zero run of length L, computes P(L | lambda_hat) = exp(-lambda_hat * L),
    where lambda_hat is the trailing 56-day mean sales rate strictly *before* the run.
    Runs with P < alpha and L < 28 are flagged as censored stock-outs (`censored = 1`);
    runs with L >= 28 are flagged separately as likely delistings (`delisted = 1`).
    """
    n = len(sales)
    censored = np.zeros(n, dtype=np.int8)
    delisted = np.zeros(n, dtype=np.int8)
    neg_log_alpha = -float(np.log(alpha))  # ~6.9078 for alpha=1e-3

    # Prefix sum of observed sales for O(1) trailing 56-day rate lookup before any run
    clean_s = np.where(is_historical & np.isfinite(sales), sales, 0.0)
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(clean_s, out=csum[1:])

    idx = 0
    while idx < n:
        if (not is_historical[idx]) or clean_s[idx] > 0.0:
            idx += 1
            continue
        run_start = idx
        while idx < n and is_historical[idx] and clean_s[idx] == 0.0:
            idx += 1
        run_end = idx  # exclusive
        run_len = run_end - run_start

        win_start = max(0, run_start - 56)
        win_len = run_start - win_start
        if win_len >= 14:
            lam_hat = (csum[run_start] - csum[win_start]) / float(win_len)
            # P(L | lam_hat) = exp(-lam_hat * L) < alpha  <=>  lam_hat * L > -ln(alpha)
            if lam_hat * run_len > neg_log_alpha:
                if run_len >= 28:
                    delisted[run_start:run_end] = 1
                else:
                    censored[run_start:run_end] = 1

    return censored, delisted


def add_intermittency_and_censoring(df: pd.DataFrame, alpha: float = 1e-4) -> pd.DataFrame:
    """Compute M4 stock-out flags and Phase 3 intermittency features on lag-28 sales."""
    n = len(df)
    id_codes = df["id"].cat.codes.to_numpy()
    d_nums = df["d_num"].to_numpy(dtype=np.int16)
    sales = df[TARGET_COL].to_numpy(dtype=np.float32)
    s_lag28 = df["sales_lag_28"].to_numpy(dtype=np.float32)
    is_hist = d_nums <= LAST_HIST_DAY

    censored_flag = np.zeros(n, dtype=np.int8)
    delisted_flag = np.zeros(n, dtype=np.int8)
    zero_run_28 = np.zeros(n, dtype=np.float32)
    days_since_sale_28 = np.zeros(n, dtype=np.float32)

    boundaries = np.flatnonzero(np.r_[True, id_codes[1:] != id_codes[:-1], True])
    for b_idx in range(len(boundaries) - 1):
        start, end = int(boundaries[b_idx]), int(boundaries[b_idx + 1])
        s_slice = sales[start:end]
        h_slice = is_hist[start:end]
        c_fl, d_fl = detect_stockout_censoring_series(s_slice, h_slice, alpha=alpha)
        censored_flag[start:end] = c_fl
        delisted_flag[start:end] = d_fl

        # Zero-run length and days-since-last-sale observed on lag-28 sales (leak-free!)
        l28_slice = s_lag28[start:end]
        z_streak = 0.0
        since_sale = 0.0
        for k in range(len(l28_slice)):
            val = l28_slice[k]
            if np.isnan(val):
                zero_run_28[start + k] = 0.0
                days_since_sale_28[start + k] = 0.0
            elif val <= 0.0:
                z_streak += 1.0
                since_sale += 1.0
                zero_run_28[start + k] = z_streak
                days_since_sale_28[start + k] = since_sale
            else:
                z_streak = 0.0
                zero_run_28[start + k] = 0.0
                days_since_sale_28[start + k] = 0.0
                since_sale = 0.0

    df["is_censored_stockout"] = censored_flag
    df["is_delisted_zero_run"] = delisted_flag
    df["zero_run_28"] = zero_run_28
    df["days_since_sale_28"] = days_since_sale_28

    # Vectorized 56-day ADI, CV^2, and lagged censored stock-out rate on lag-28 history
    df["_pos_28"] = (df["sales_lag_28"] > 0).astype(np.float32)
    df["_nz_sales_28"] = np.where(df["sales_lag_28"] > 0, df["sales_lag_28"], np.nan).astype(
        np.float32
    )
    df["_cens_lag28"] = (
        df.groupby("id", observed=True, sort=False)["is_censored_stockout"]
        .shift(HORIZON)
        .fillna(0.0)
        .astype(np.float32)
    )

    pos_cnt_56 = (
        df.groupby("id", observed=True, sort=False)["_pos_28"]
        .rolling(56, min_periods=1)
        .sum()
        .to_numpy(dtype=np.float32)
    )
    df["adi_56"] = (np.float32(56.0) / np.maximum(pos_cnt_56, np.float32(1.0))).astype(np.float32)

    nz_grp = df.groupby("id", observed=True, sort=False)["_nz_sales_28"]
    nz_mean = np.nan_to_num(
        nz_grp.rolling(56, min_periods=1).mean().to_numpy(dtype=np.float32), nan=0.0
    )
    nz_std = np.nan_to_num(
        nz_grp.rolling(56, min_periods=1).std().to_numpy(dtype=np.float32), nan=0.0
    )
    df["cv2_56"] = np.where(
        nz_mean > 1e-3, (nz_std / np.maximum(nz_mean, 1e-3)) ** 2, np.float32(0.0)
    ).astype(np.float32)

    df["censored_rate_56"] = (
        df.groupby("id", observed=True, sort=False)["_cens_lag28"]
        .rolling(56, min_periods=1)
        .mean()
        .to_numpy(dtype=np.float32)
    )

    df = df.drop(columns=["_pos_28", "_nz_sales_28", "_cens_lag28"])
    return df


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Phase 3 direct lags (>= 28d), rolling windows, and same-weekday profiles."""
    if not df["id"].is_monotonic_increasing:
        df = df.sort_values(["id", "d_num"]).reset_index(drop=True)

    # M4 Variant (c): exclude flagged stock-out zeros when computing lagged rolling demand signals
    clean_target = np.where(
        df["is_censored_stockout"].to_numpy() == 1,
        np.nan,
        df[TARGET_COL].to_numpy(dtype=np.float32),
    ).astype(np.float32)
    df["_clean_sales"] = clean_target
    df["_clean_sales"] = (
        df.groupby("id", observed=True, sort=False)["_clean_sales"]
        .ffill()
        .fillna(0.0)
        .astype(np.float32)
    )

    clean_grp = df.groupby("id", observed=True, sort=False)["_clean_sales"]
    for lag in SALES_LAGS:
        if lag < HORIZON:
            raise ValueError(f"Lag {lag} < HORIZON {HORIZON} causes future leakage!")
        df[f"sales_lag_{lag}"] = clean_grp.shift(lag).astype(np.float32)

    shifted_grp = df.groupby("id", observed=True, sort=False)["sales_lag_28"]
    for win in ROLLING_WINDOWS:
        rolling = shifted_grp.rolling(window=win, min_periods=1)
        df[f"sales_roll_mean_28_{win}"] = rolling.mean().to_numpy(dtype=np.float32)
        df[f"sales_roll_std_28_{win}"] = np.nan_to_num(
            rolling.std().to_numpy(dtype=np.float32), nan=0.0
        )

    l28 = df["sales_lag_28"].to_numpy(dtype=np.float32)
    l35 = df["sales_lag_35"].to_numpy(dtype=np.float32)
    l42 = df["sales_lag_42"].to_numpy(dtype=np.float32)
    l49 = df["sales_lag_49"].to_numpy(dtype=np.float32)
    l56 = df["sales_lag_56"].to_numpy(dtype=np.float32)

    same_dow_mean = 0.25 * (l28 + l35 + l42 + l49)
    same_dow_ewm = 0.35 * l28 + 0.25 * l35 + 0.18 * l42 + 0.12 * l49 + 0.10 * l56
    roll_28 = df["sales_roll_mean_28_28"].to_numpy(dtype=np.float32)

    df["same_dow_mean_4w"] = same_dow_mean.astype(np.float32)
    df["same_dow_ewm_5w"] = same_dow_ewm.astype(np.float32)
    df["dow_seasonality_ratio"] = (same_dow_ewm / (roll_28 + np.float32(0.1))).astype(np.float32)

    df = df.drop(columns=["_clean_sales"])
    return df


def build_store_features(df: pd.DataFrame, start_day: int = DEFAULT_START_DAY) -> pd.DataFrame:
    """Run complete Phase 3 + M4 feature pipeline for a single store panel."""
    df = df.sort_values(["id", "d_num"]).reset_index(drop=True)
    df = add_price_features(df)

    # First detect M4 stock-out runs so rolling features can impute censored stock-outs
    id_codes = df["id"].cat.codes.to_numpy()
    d_nums = df["d_num"].to_numpy(dtype=np.int16)
    sales = df[TARGET_COL].to_numpy(dtype=np.float32)
    is_hist = d_nums <= LAST_HIST_DAY
    cens = np.zeros(len(df), dtype=np.int8)
    boundaries = np.flatnonzero(np.r_[True, id_codes[1:] != id_codes[:-1], True])
    for b_idx in range(len(boundaries) - 1):
        s, e = int(boundaries[b_idx]), int(boundaries[b_idx + 1])
        c_fl, _ = detect_stockout_censoring_series(sales[s:e], is_hist[s:e])
        cens[s:e] = c_fl
    df["is_censored_stockout"] = cens

    df = add_lag_and_rolling_features(df)
    df = add_intermittency_and_censoring(df)
    df = df[df["d_num"] >= start_day].reset_index(drop=True)

    # Fill any leading post-launch lag NaNs (for items launched within the window) with 0
    num_cols = df.select_dtypes(include=[np.floating]).columns.difference([TARGET_COL])
    df[num_cols] = df[num_cols].fillna(0.0)
    return df


def build_all_store_features(
    input_dir: Path = PANEL_STORE_DIR,
    output_dir: Path = FEATURES_STORE_DIR,
    stores: list[str] | None = DEFAULT_STORES,
    start_day: int = DEFAULT_START_DAY,
) -> None:
    """Process store panels sequentially to keep peak RAM < 600 MB."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = (
        [input_dir / f"{s}.parquet" for s in stores]
        if stores
        else sorted(input_dir.glob("*.parquet"))
    )
    for idx, fpath in enumerate(files, start=1):
        store = fpath.stem
        chunk = pd.read_parquet(fpath)
        chunk = build_store_features(chunk, start_day=start_day)
        cens_pct = 100.0 * float(chunk.loc[chunk["d_num"] <= LAST_HIST_DAY, "is_censored_stockout"].mean())
        out_path = output_dir / f"{store}.parquet"
        chunk.to_parquet(out_path, index=False)
        mem_mb = chunk.memory_usage(deep=True).sum() / (1024 ** 2)
        print(
            f"  [{idx}/{len(files)}] {store}: {chunk.shape} | "
            f"M4 stock-out flagged={cens_pct:.2f}% | RAM={mem_mb:,.1f} MB"
        )
        del chunk
        gc.collect()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3 & M4: Build store-partitioned features.")
    parser.add_argument("--input-dir", type=Path, default=PANEL_STORE_DIR)
    parser.add_argument("--output-dir", type=Path, default=FEATURES_STORE_DIR)
    parser.add_argument("--stores", nargs="+", default=DEFAULT_STORES)
    parser.add_argument("--start-day", type=int, default=DEFAULT_START_DAY)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Building Phase 3 + M4 features (start_day={args.start_day}, stores={args.stores})...")
    build_all_store_features(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        stores=args.stores,
        start_day=args.start_day,
    )


if __name__ == "__main__":
    main()
