"""Generate 28-day M5 demand forecasts from per-store B1 or CIML LightGBM models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from src.config import (
    B1_FEATURE_COLS,
    B1_MODELS_DIR,
    CATEGORICAL_FEATURES,
    CIML_FEATURE_COLS,
    CIML_MODELS_DIR,
    CIML_SUBMISSION_PATH,
    DEFAULT_STORES,
    EVAL_START_DAY,
    FEATURES_STORE_DIR,
    HORIZON,
    LAST_FORECAST_DAY,
    LAST_HIST_DAY,
    SAMPLE_SUBMISSION_CSV,
    SUBMISSION_PATH,
    VAL_START_DAY,
)
from src.train import predict_store_df


def _pivot_horizon(
    df_window: pd.DataFrame,
    start_day: int,
    id_transform: str | None = None,
) -> pd.DataFrame:
    """Pivot long predictions for a 28-day window into wide F1..F28 format."""
    out = df_window[["id", "d_num", "pred"]].copy()
    out["id"] = out["id"].astype(str)
    if id_transform == "to_validation":
        out["id"] = out["id"].str.replace(r"_evaluation$", "_validation", regex=True)

    out["f_col"] = "F" + (out["d_num"] - start_day + 1).astype(str)
    wide = out.pivot(index="id", columns="f_col", values="pred")
    ordered_cols = [f"F{i}" for i in range(1, HORIZON + 1)]
    return wide[ordered_cols].reset_index()


def generate_forecasts(
    stores: list[str] = DEFAULT_STORES,
    features_dir: Path = FEATURES_STORE_DIR,
    ciml: bool = False,
    sample_submission_path: Path = SAMPLE_SUBMISSION_CSV,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Predict validation (d_1914..d_1941) and evaluation (d_1942..d_1969) horizons per store."""
    model_dir = CIML_MODELS_DIR if ciml else B1_MODELS_DIR
    feat_cols = CIML_FEATURE_COLS if ciml else B1_FEATURE_COLS
    out_file = output_path or (CIML_SUBMISSION_PATH if ciml else SUBMISSION_PATH)

    val_parts: list[pd.DataFrame] = []
    eval_parts: list[pd.DataFrame] = []

    for store in stores:
        booster = lgb.Booster(model_file=str(model_dir / f"{store}.txt"))
        init_map: dict[str, float] = {}
        meta_path = model_dir / f"{store}_meta.json"
        if ciml and meta_path.exists():
            init_map = {
                k: float(v)
                for k, v in json.loads(meta_path.read_text()).get("init_scores", {}).items()
            }

        df = pd.read_parquet(
            features_dir / f"{store}.parquet",
            columns=["id", "d_num"] + feat_cols,
            filters=[("d_num", ">=", VAL_START_DAY)],
        )
        for col in CATEGORICAL_FEATURES + ["id"]:
            if not isinstance(df[col].dtype, pd.CategoricalDtype):
                df[col] = df[col].astype("category")

        df["pred"] = predict_store_df(booster, df, feat_cols, ciml=ciml, init_map=init_map)
        val_parts.append(df[(df["d_num"] >= VAL_START_DAY) & (df["d_num"] <= LAST_HIST_DAY)][["id", "d_num", "pred"]])
        eval_parts.append(df[(df["d_num"] >= EVAL_START_DAY) & (df["d_num"] <= LAST_FORECAST_DAY)][["id", "d_num", "pred"]])

    val_wide = _pivot_horizon(pd.concat(val_parts, ignore_index=True), start_day=VAL_START_DAY, id_transform="to_validation")
    eval_wide = _pivot_horizon(pd.concat(eval_parts, ignore_index=True), start_day=EVAL_START_DAY)
    preds_wide = pd.concat([val_wide, eval_wide], ignore_index=True)

    if sample_submission_path.exists():
        sample_ids = pd.read_csv(sample_submission_path, usecols=["id"])
        how = "left" if len(preds_wide) == len(sample_ids) else "inner"
        submission = sample_ids.merge(preds_wide, on="id", how=how)
    else:
        submission = preds_wide

    if submission.isna().any().any():
        n_missing = int(submission.isna().sum().sum())
        raise RuntimeError(f"Forecast table contains {n_missing} missing values.")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_file, index=False, float_format="%.4f")
    tag = "CIML" if ciml else "B1"
    print(f"[{tag}] Saved {len(submission):,} forecast rows to {out_file}")
    return submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate per-store M5 28-day forecasts.")
    parser.add_argument("--features-dir", type=Path, default=FEATURES_STORE_DIR)
    parser.add_argument("--stores", nargs="+", default=DEFAULT_STORES)
    parser.add_argument("--sample-submission", type=Path, default=SAMPLE_SUBMISSION_CSV)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--ciml", action="store_true")
    parser.add_argument("--both", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.both:
        generate_forecasts(stores=args.stores, features_dir=args.features_dir, ciml=False, sample_submission_path=args.sample_submission)
        generate_forecasts(stores=args.stores, features_dir=args.features_dir, ciml=True, sample_submission_path=args.sample_submission)
    else:
        generate_forecasts(
            stores=args.stores,
            features_dir=args.features_dir,
            ciml=args.ciml,
            sample_submission_path=args.sample_submission,
            output_path=args.output,
        )


if __name__ == "__main__":
    main()
