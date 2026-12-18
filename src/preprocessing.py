"""Phase 0: Store-partitioned M5 data ingestion, downcasting, and integrity checks."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CALENDAR_CSV,
    DEFAULT_START_DAY,
    DEFAULT_STORES,
    ID_COLS,
    LAST_FORECAST_DAY,
    LAST_HIST_DAY,
    MAX_LAG_BUFFER,
    PANEL_STORE_DIR,
    SALES_EVAL_CSV,
    SELL_PRICES_CSV,
    TARGET_COL,
)


def load_calendar(calendar_path: Path = CALENDAR_CSV) -> pd.DataFrame:
    """Load and downcast M5 calendar metadata."""
    cal = pd.read_csv(calendar_path)
    cal["d_num"] = cal["d"].str.slice(2).astype(np.int16)

    dt = pd.to_datetime(cal["date"])
    cal["day_of_month"] = dt.dt.day.astype(np.int8)
    cal["week_of_year"] = dt.dt.isocalendar().week.astype(np.int8)
    cal["is_weekend"] = cal["wday"].isin([1, 2]).astype(np.int8)

    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype(np.int16)
    cal["wday"] = cal["wday"].astype(np.int8)
    cal["wday_cat"] = cal["wday"].astype("category")
    cal["month"] = cal["month"].astype(np.int8)
    cal["year"] = cal["year"].astype(np.int16)

    for col in ("snap_CA", "snap_TX", "snap_WI"):
        cal[col] = cal[col].astype(np.int8)

    for col in ("event_name_1", "event_type_1", "event_name_2", "event_type_2"):
        cal[col] = cal[col].fillna("none").astype("category")

    keep_cols = [
        "d_num",
        "wm_yr_wk",
        "wday",
        "wday_cat",
        "month",
        "year",
        "day_of_month",
        "week_of_year",
        "is_weekend",
        "event_name_1",
        "event_type_1",
        "event_name_2",
        "event_type_2",
        "snap_CA",
        "snap_TX",
        "snap_WI",
    ]
    return cal[keep_cols]


def load_launch_weeks(prices_path: Path = SELL_PRICES_CSV) -> pd.DataFrame:
    """Compute each (store_id, item_id)'s launch week (first priced wm_yr_wk)."""
    prices = pd.read_csv(
        prices_path,
        usecols=["store_id", "item_id", "wm_yr_wk"],
        dtype={"wm_yr_wk": np.int16},
    )
    launch = (
        prices.groupby(["store_id", "item_id"], as_index=False)["wm_yr_wk"]
        .min()
        .rename(columns={"wm_yr_wk": "launch_wm_yr_wk"})
    )
    return launch


def ingest_store_panels(
    start_day: int = DEFAULT_START_DAY,
    stores: list[str] | None = DEFAULT_STORES,
    output_dir: Path = PANEL_STORE_DIR,
    sales_path: Path = SALES_EVAL_CSV,
    calendar_path: Path = CALENDAR_CSV,
    prices_path: Path = SELL_PRICES_CSV,
) -> dict[str, tuple[int, float]]:
    """Build downcasted long panels partitioned by store and verify unit sum integrity."""
    output_dir.mkdir(parents=True, exist_ok=True)
    load_from_day = max(1, start_day - MAX_LAG_BUFFER)
    hist_day_cols = [f"d_{d}" for d in range(load_from_day, LAST_HIST_DAY + 1)]
    dtype_map = {col: np.int16 for col in hist_day_cols}

    sales_all = pd.read_csv(
        sales_path,
        usecols=ID_COLS + hist_day_cols,
        dtype=dtype_map,
    )
    if stores:
        sales_all = sales_all[sales_all["store_id"].isin(stores)].reset_index(drop=True)

    cal_full = load_calendar(calendar_path)
    wk_to_first_d = cal_full.groupby("wm_yr_wk")["d_num"].min().to_dict()
    cal = cal_full[cal_full["d_num"] >= load_from_day].reset_index(drop=True)

    prices_all = pd.read_csv(
        prices_path,
        dtype={"wm_yr_wk": np.int16, "sell_price": np.float32},
    )
    launch_df = (
        prices_all.groupby(["store_id", "item_id"], as_index=False)["wm_yr_wk"]
        .min()
        .rename(columns={"wm_yr_wk": "launch_wm_yr_wk"})
    )
    launch_df["launch_d_num"] = (
        launch_df["launch_wm_yr_wk"].map(wk_to_first_d).fillna(1).astype(np.int16)
    )

    min_wk = int(cal["wm_yr_wk"].min())
    prices_all = prices_all[prices_all["wm_yr_wk"] >= min_wk].reset_index(drop=True)

    target_stores = stores if stores else sorted(sales_all["store_id"].unique().tolist())
    summary: dict[str, tuple[int, float]] = {}

    for idx, store in enumerate(target_stores, start=1):
        s_wide = sales_all[sales_all["store_id"] == store].copy()
        raw_unit_sum = float(s_wide[hist_day_cols].to_numpy(dtype=np.float64).sum())

        for col in ID_COLS:
            s_wide[col] = s_wide[col].astype("category")

        rename_map = {f"d_{d}": d for d in range(load_from_day, LAST_HIST_DAY + 1)}
        s_wide = s_wide.rename(columns=rename_map)

        future_cols = {
            d: np.full(len(s_wide), -1, dtype=np.int16)
            for d in range(LAST_HIST_DAY + 1, LAST_FORECAST_DAY + 1)
        }
        s_wide = pd.concat([s_wide, pd.DataFrame(future_cols, index=s_wide.index)], axis=1)

        panel = s_wide.melt(id_vars=ID_COLS, var_name="d_num", value_name=TARGET_COL)
        del s_wide

        panel["d_num"] = panel["d_num"].astype(np.int16)
        panel[TARGET_COL] = panel[TARGET_COL].astype(np.float32)
        panel.loc[panel["d_num"] > LAST_HIST_DAY, TARGET_COL] = np.nan

        panel = panel.merge(cal, on="d_num", how="left", copy=False)

        state = str(panel["state_id"].iloc[0])
        snap_col = f"snap_{state}"
        panel["snap"] = panel[snap_col].astype(np.int8)
        panel = panel.drop(columns=["snap_CA", "snap_TX", "snap_WI"])

        store_prices = prices_all[prices_all["store_id"] == store][
            ["item_id", "wm_yr_wk", "sell_price"]
        ].copy()
        store_prices["item_id"] = store_prices["item_id"].astype(panel["item_id"].dtype)
        panel = panel.merge(store_prices, on=["item_id", "wm_yr_wk"], how="left", copy=False)

        store_launch = launch_df[launch_df["store_id"] == store][
            ["item_id", "launch_d_num"]
        ].copy()
        store_launch["item_id"] = store_launch["item_id"].astype(panel["item_id"].dtype)
        panel = panel.merge(store_launch, on="item_id", how="left", copy=False)

        # Phase 0 assertion: pre-launch rows must carry 0 sales before dropping
        is_future = panel["d_num"] > LAST_HIST_DAY
        pre_launch_mask = (~is_future) & panel["sell_price"].isna()
        pre_launch_sales = float(panel.loc[pre_launch_mask, TARGET_COL].sum())
        if pre_launch_sales != 0.0:
            raise AssertionError(
                f"Store {store} has non-zero sales ({pre_launch_sales}) prior to price launch!"
            )

        panel = panel[is_future | panel["sell_price"].notna()].reset_index(drop=True)
        panel["item_age"] = np.maximum(
            np.int16(0), panel["d_num"] - panel["launch_d_num"].fillna(1).astype(np.int16)
        ).astype(np.int16)
        panel = panel.drop(columns=["launch_d_num"])

        # Phase 0 Done-When Checks: exact unit match & zero nulls in keys
        ingested_sum = float(panel.loc[~is_future, TARGET_COL].sum())
        if abs(ingested_sum - raw_unit_sum) > 1e-2:
            raise AssertionError(
                f"Unit sum mismatch for {store}: ingested={ingested_sum} vs raw={raw_unit_sum}"
            )
        if panel[["id", "item_id", "d_num", "sell_price"]].isna().any().any():
            raise AssertionError(f"Null key/price detected in store {store} post-launch panel!")

        panel = panel.sort_values(["id", "d_num"]).reset_index(drop=True)
        out_file = output_dir / f"{store}.parquet"
        panel.to_parquet(out_file, index=False)
        mem_mb = panel.memory_usage(deep=True).sum() / (1024 ** 2)
        print(
            f"  [{idx}/{len(target_stores)}] {store}: {len(panel):,} rows | "
            f"units={ingested_sum:,.0f} (verified) | RAM={mem_mb:,.1f} MB -> {out_file.name}"
        )
        summary[store] = (len(panel), ingested_sum)
        del panel, store_prices, store_launch
        gc.collect()

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 0: Ingest store-partitioned M5 panels.")
    parser.add_argument("--start-day", type=int, default=DEFAULT_START_DAY)
    parser.add_argument("--stores", nargs="+", default=DEFAULT_STORES)
    parser.add_argument("--output-dir", type=Path, default=PANEL_STORE_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Phase 0 Ingestion (start_day={args.start_day}, stores={args.stores})...")
    ingest_store_panels(
        start_day=args.start_day,
        stores=args.stores,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
