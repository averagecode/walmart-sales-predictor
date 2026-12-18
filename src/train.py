"""Phase 4 & 5: Per-store LightGBM training (B1 baseline & M1-M4 CIML) + Hold-out evaluation."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    ABLATION_PATH,
    B1_FEATURE_COLS,
    B1_LGBM_PARAMS,
    B1_MODELS_DIR,
    CATEGORICAL_FEATURES,
    CIML_FEATURE_COLS,
    CIML_LGBM_PARAMS,
    CIML_METRICS_PATH,
    CIML_MODELS_DIR,
    CV_FOLDS,
    DEFAULT_EARLY_STOPPING_ROUNDS,
    DEFAULT_NUM_BOOST_ROUND,
    DEFAULT_STORES,
    FEATURES_STORE_DIR,
    FIGURES_DIR,
    METRICS_PATH,
    TARGET_COL,
)
from src.constraints import (
    assert_monotone_booster,
    build_twin_training_data,
    compute_series_init_scores,
    compute_wrmsse_row_weights,
    make_ciml_objective,
    map_init_scores,
    monotone_vector,
    tweedie_loglink_rmse_eval,
)
from src.metrics import (
    WRMSSEContext,
    build_wrmsse_context,
    elasticity_check,
    evaluate_wrmsse,
    paired_wilcoxon_rmsse,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute flat demand forecasting accuracy metrics."""
    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(abs_errors))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(abs_errors) / denom) if denom > 0 else 0.0
    bias = float(np.mean(errors))
    return {
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "wape": round(wape, 5),
        "bias": round(bias, 5),
    }


def predict_store_df(
    booster: lgb.Booster,
    df: pd.DataFrame,
    feature_cols: list[str],
    ciml: bool = False,
    init_map: dict[str, float] | None = None,
) -> np.ndarray:
    """Predict mean demand for a single store DataFrame (handling log-link init_score for CIML)."""
    X = df[feature_cols]
    best_iter = booster.best_iteration if booster.best_iteration > 0 else None
    raw = booster.predict(X, num_iteration=best_iter)
    if ciml:
        init_sc = map_init_scores(df, init_map or {})
        return np.exp(np.clip(init_sc + raw, -12.0, 10.0)).astype(np.float32)
    return np.clip(raw, 0.0, None).astype(np.float32)


def save_feature_importance(booster: lgb.Booster, output_path: Path, title_prefix: str = "") -> None:
    """Plot top-25 LightGBM feature importances by total gain."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imp = (
        pd.Series(booster.feature_importance(importance_type="gain"), index=booster.feature_name())
        .sort_values(ascending=True)
        .tail(25)
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    imp.plot.barh(ax=ax, color="#1f77b4")
    ax.set_title(f"{title_prefix}Top {len(imp)} Features (Total Gain)")
    ax.set_xlabel("Total Gain")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_single_store(
    store: str,
    features_dir: Path,
    model_dir: Path,
    ciml: bool,
    train_wrmsse_ctx: WRMSSEContext | None,
    num_boost_round: int = DEFAULT_NUM_BOOST_ROUND,
    early_stopping_rounds: int = DEFAULT_EARLY_STOPPING_ROUNDS,
) -> tuple[lgb.Booster, dict[str, float], pd.DataFrame]:
    """Train per-store B1 or CIML model using Fold F5 for early stopping and score Hold-out."""
    _, f5_start, f5_end = CV_FOLDS["F5"]          # d_1886..d_1913 (early-stopping CV fold)
    _, ho_start, ho_end = CV_FOLDS["HOLDOUT"]     # d_1914..d_1941 (untouched locked hold-out)

    df = pd.read_parquet(features_dir / f"{store}.parquet")
    for col in CATEGORICAL_FEATURES + ["id"]:
        if not isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype("category")

    df_train = df[df["d_num"] < f5_start].reset_index(drop=True)
    df_f5 = df[(df["d_num"] >= f5_start) & (df["d_num"] <= f5_end)].reset_index(drop=True)
    df_holdout = df[(df["d_num"] >= ho_start) & (df["d_num"] <= ho_end)].reset_index(drop=True)
    del df
    gc.collect()

    feat_cols = CIML_FEATURE_COLS if ciml else B1_FEATURE_COLS
    init_map: dict[str, float] = {}

    if ciml:
        # M1: Monotone price constraints
        mono_vec = monotone_vector(feat_cols)
        # Per-series log(mean) init_score strictly on d < f5_start
        init_map = compute_series_init_scores(df_train, exclude_censored=True)
        init_train = map_init_scores(df_train, init_map)
        init_f5 = map_init_scores(df_f5, init_map)

        # M2 + M4: WRMSSE-aligned row weights with stock-out censoring mask
        store_ctx = None
        if train_wrmsse_ctx is not None:
            smask = (train_wrmsse_ctx.ids_df["store_id"] == store).to_numpy()
            store_ctx = WRMSSEContext(
                ids_df=train_wrmsse_ctx.ids_df.loc[smask].reset_index(drop=True),
                s_matrix=train_wrmsse_ctx.s_matrix,
                level_slices=train_wrmsse_ctx.level_slices,
                scales=train_wrmsse_ctx.scales,
                level_weights=train_wrmsse_ctx.level_weights,
                bottom_scales=train_wrmsse_ctx.bottom_scales[smask],
                bottom_weights=train_wrmsse_ctx.bottom_weights[smask],
            )
        row_w = compute_wrmsse_row_weights(df_train, store_ctx, mask_censored=True)

        # M3: Counterfactual twin-row augmentation (+5% & +10% own-price shocks)
        df_aug, y_aug, w_aug, init_aug, is_twin, pair_idx = build_twin_training_data(
            df_train, row_w, init_train, sample_frac=0.08
        )
        ciml_obj = make_ciml_objective(
            df_aug=df_aug,
            y=y_aug,
            w=w_aug,
            is_twin=is_twin,
            pair_idx=pair_idx,
            rho=1.1,
            lam_twin=0.5,
            target_grad_ratio=0.10,
            lam_hier=0.05,
        )

        train_set = lgb.Dataset(
            df_aug[feat_cols],
            label=y_aug,
            init_score=init_aug,
            categorical_feature=CATEGORICAL_FEATURES,
            free_raw_data=True,
        ).construct()
        val_set = lgb.Dataset(
            df_f5[feat_cols],
            label=df_f5[TARGET_COL].to_numpy(dtype=np.float32),
            init_score=init_f5,
            reference=train_set,
            categorical_feature=CATEGORICAL_FEATURES,
            free_raw_data=True,
        )
        del df_train, df_aug
        gc.collect()

        params = dict(CIML_LGBM_PARAMS)
        params["objective"] = ciml_obj
        params["metric"] = "None"
        params["monotone_constraints"] = mono_vec
        feval_fn = tweedie_loglink_rmse_eval
    else:
        mono_vec = []
        train_set = lgb.Dataset(
            df_train[feat_cols],
            label=df_train[TARGET_COL].to_numpy(dtype=np.float32),
            categorical_feature=CATEGORICAL_FEATURES,
            free_raw_data=True,
        ).construct()
        val_set = lgb.Dataset(
            df_f5[feat_cols],
            label=df_f5[TARGET_COL].to_numpy(dtype=np.float32),
            reference=train_set,
            categorical_feature=CATEGORICAL_FEATURES,
            free_raw_data=True,
        )
        del df_train
        gc.collect()

        params = dict(B1_LGBM_PARAMS)
        feval_fn = None

    booster = lgb.train(
        params=params,
        train_set=train_set,
        num_boost_round=num_boost_round,
        valid_sets=[val_set],
        valid_names=["f5_val"],
        feval=feval_fn,
        callbacks=[
            lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
        ],
    )

    if ciml:
        assert_monotone_booster(booster, mono_vec)

    model_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_dir / f"{store}.txt"))
    if ciml:
        (model_dir / f"{store}_meta.json").write_text(json.dumps({"init_scores": init_map}) + "\n")

    # Predict untouched locked hold-out (d_1914..d_1941) and Fold F5 (d_1886..d_1913)
    f5_preds = predict_store_df(booster, df_f5, feat_cols, ciml=ciml, init_map=init_map)
    f5_rmse = float(np.sqrt(np.mean((df_f5[TARGET_COL].to_numpy() - f5_preds) ** 2)))

    ho_preds = predict_store_df(booster, df_holdout, feat_cols, ciml=ciml, init_map=init_map)
    ho_rmse = float(np.sqrt(np.mean((df_holdout[TARGET_COL].to_numpy() - ho_preds) ** 2)))

    tag = "CIML" if ciml else "B1"
    print(
        f"  [{tag}] {store}: best_iter={booster.best_iteration} | "
        f"F5_RMSE={f5_rmse:.4f} | Holdout_RMSE={ho_rmse:.4f}"
    )

    ho_out = df_holdout.copy()
    ho_out["pred"] = ho_preds
    del train_set, val_set, df_f5
    gc.collect()
    return booster, init_map, ho_out


def train_and_evaluate(
    stores: list[str] = DEFAULT_STORES,
    features_dir: Path = FEATURES_STORE_DIR,
    ciml: bool = False,
    num_boost_round: int = DEFAULT_NUM_BOOST_ROUND,
    early_stopping_rounds: int = DEFAULT_EARLY_STOPPING_ROUNDS,
) -> dict[str, object]:
    """Train per-store models across all selected stores and compute 12-level WRMSSE + PED checks."""
    f5_origin, _, _ = CV_FOLDS["F5"]           # d_1885 (strictly pre-F5 for training weights)
    ho_origin, _, _ = CV_FOLDS["HOLDOUT"]      # d_1913 (official hold-out origin for WRMSSE)

    tag = "CIML (M1+M2+M3+M4)" if ciml else "B1 (Vanilla Tweedie)"
    print(f"\n=== Training Per-Store {tag} across {len(stores)} stores: {stores} ===")

    train_ctx = build_wrmsse_context(origin_day=f5_origin, stores=stores) if ciml else None
    holdout_ctx = build_wrmsse_context(origin_day=ho_origin, stores=stores)

    model_dir = CIML_MODELS_DIR if ciml else B1_MODELS_DIR
    feat_cols = CIML_FEATURE_COLS if ciml else B1_FEATURE_COLS

    ho_parts: list[pd.DataFrame] = []
    elast_samples: list[pd.DataFrame] = []
    boosters: dict[str, tuple[lgb.Booster, dict[str, float]]] = {}
    best_iters: dict[str, int] = {}

    for store in stores:
        bst, init_map, ho_store = train_single_store(
            store=store,
            features_dir=features_dir,
            model_dir=model_dir,
            ciml=ciml,
            train_wrmsse_ctx=train_ctx,
            num_boost_round=num_boost_round,
            early_stopping_rounds=early_stopping_rounds,
        )
        boosters[store] = (bst, init_map)
        best_iters[store] = int(bst.best_iteration)
        ho_parts.append(ho_store[["id", "d_num", TARGET_COL, "pred", "sales_lag_28"]])
        elast_samples.append(ho_store.sample(min(4_000, len(ho_store)), random_state=42))

    # Save first store's feature importance chart as representative diagnostic
    first_store = stores[0]
    fig_file = FIGURES_DIR / ("feature_importance_ciml.png" if ciml else "feature_importance_b1.png")
    save_feature_importance(boosters[first_store][0], fig_file, title_prefix=f"{tag} ({first_store}) — ")

    ho_all = pd.concat(ho_parts, ignore_index=True)
    wrmsse_res = evaluate_wrmsse(holdout_ctx, ho_all, pred_col="pred", actual_col=TARGET_COL)

    # Counterfactual elasticity check (+5% and +10%) across pooled store samples
    sample_df = pd.concat(elast_samples, ignore_index=True)

    def multi_store_predict(df_in: pd.DataFrame) -> np.ndarray:
        preds = np.zeros(len(df_in), dtype=np.float32)
        st_arr = df_in["store_id"].astype(str).to_numpy()
        for st, (bst, imap) in boosters.items():
            m = st_arr == st
            if np.any(m):
                preds[m] = predict_store_df(bst, df_in.loc[m], feat_cols, ciml=ciml, init_map=imap)
        return preds

    ped_res = elasticity_check(multi_store_predict, sample_df, deltas=(0.05, 0.10))

    metrics_payload: dict[str, object] = {
        "model": tag,
        "stores": stores,
        "wrmsse": wrmsse_res["wrmsse"],
        "rmse": wrmsse_res["rmse"],
        "mae": wrmsse_res["mae"],
        "wape": wrmsse_res["wape"],
        "bias": wrmsse_res["bias"],
        "level_wrmsse": wrmsse_res["level_wrmsse"],
        "level_bias": wrmsse_res["level_bias"],
        "elasticity": ped_res,
        "best_iterations": best_iters,
    }

    out_metrics_path = CIML_METRICS_PATH if ciml else METRICS_PATH
    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    out_metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n")
    print(
        f"[{tag}] Locked Hold-Out WRMSSE={wrmsse_res['wrmsse']:.5f} | "
        f"RMSE={wrmsse_res['rmse']:.5f} | MAE={wrmsse_res['mae']:.5f} | WAPE={wrmsse_res['wape']:.5f} | "
        f"PED Viol (+5% / +10%)="
        f"{ped_res['delta_5pct']['violation_rate']:.4f} / {ped_res['delta_10pct']['violation_rate']:.4f}"
    )

    # Also compute B0 Seasonal Naive (lag_28) & Wilcoxon test if both B1 and CIML exist
    b0_res = evaluate_wrmsse(holdout_ctx, ho_all, pred_col="sales_lag_28", actual_col=TARGET_COL)
    metrics_payload["b0_seasonal_naive_wrmsse"] = b0_res["wrmsse"]
    out_metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n")

    return {**metrics_payload, "_bottom_rmsse": wrmsse_res["bottom_rmsse"], "_b0": b0_res}


def run_ablation_suite(
    stores: list[str] = DEFAULT_STORES,
    features_dir: Path = FEATURES_STORE_DIR,
    num_boost_round: int = DEFAULT_NUM_BOOST_ROUND,
    early_stopping_rounds: int = DEFAULT_EARLY_STOPPING_ROUNDS,
) -> dict[str, object]:
    """Train both B1 and CIML on the same 5-store dataset and run paired Wilcoxon RMSSE test."""
    b1 = train_and_evaluate(
        stores=stores,
        features_dir=features_dir,
        ciml=False,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
    )
    ciml = train_and_evaluate(
        stores=stores,
        features_dir=features_dir,
        ciml=True,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
    )

    wilc = paired_wilcoxon_rmsse(
        np.asarray(b1["_bottom_rmsse"]),
        np.asarray(ciml["_bottom_rmsse"]),
    )
    b0 = b1["_b0"]

    summary = {
        "stores": stores,
        "B0_seasonal_naive": {
            "wrmsse": b0["wrmsse"],
            "rmse": b0["rmse"],
            "mae": b0["mae"],
            "wape": b0["wape"],
            "bias": b0["bias"],
        },
        "B1_tweedie_lgbm": {k: v for k, v in b1.items() if not k.startswith("_")},
        "CIML_m1_m2_m3_m4": {k: v for k, v in ciml.items() if not k.startswith("_")},
        "wilcoxon_ciml_vs_b1": wilc,
    }
    ABLATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    ABLATION_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved full B0 / B1 / CIML ablation summary + Wilcoxon test to {ABLATION_PATH}")
    print(f"Wilcoxon signed-rank (CIML vs B1 per-series RMSSE): {wilc}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train per-store M5 LightGBM models.")
    parser.add_argument("--features-dir", type=Path, default=FEATURES_STORE_DIR)
    parser.add_argument("--stores", nargs="+", default=DEFAULT_STORES)
    parser.add_argument("--num-boost-round", type=int, default=DEFAULT_NUM_BOOST_ROUND)
    parser.add_argument("--early-stopping-rounds", type=int, default=DEFAULT_EARLY_STOPPING_ROUNDS)
    parser.add_argument("--ciml", action="store_true", help="Train only CIML model.")
    parser.add_argument("--both", action="store_true", help="Train B1 + CIML and run Wilcoxon comparison.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.both:
        run_ablation_suite(
            stores=args.stores,
            features_dir=args.features_dir,
            num_boost_round=args.num_boost_round,
            early_stopping_rounds=args.early_stopping_rounds,
        )
    else:
        train_and_evaluate(
            stores=args.stores,
            features_dir=args.features_dir,
            ciml=args.ciml,
            num_boost_round=args.num_boost_round,
            early_stopping_rounds=args.early_stopping_rounds,
        )


if __name__ == "__main__":
    main()
