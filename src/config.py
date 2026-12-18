"""Central configuration aligned with the M5 Constraint-Informed LightGBM Build Plan."""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PANEL_STORE_DIR = PROCESSED_DATA_DIR / "panel_by_store"
FEATURES_STORE_DIR = PROCESSED_DATA_DIR / "features_by_store"

MODELS_DIR = PROJECT_ROOT / "models"
B1_MODELS_DIR = MODELS_DIR / "b1_per_store"
CIML_MODELS_DIR = MODELS_DIR / "ciml_per_store"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SUBMISSIONS_DIR = REPORTS_DIR / "submissions"

# Raw M5 input files
CALENDAR_CSV = RAW_DATA_DIR / "calendar.csv"
SELL_PRICES_CSV = RAW_DATA_DIR / "sell_prices.csv"
SALES_EVAL_CSV = RAW_DATA_DIR / "sales_train_evaluation.csv"
SAMPLE_SUBMISSION_CSV = RAW_DATA_DIR / "sample_submission.csv"

# Aggregated metric & submission artifacts
METRICS_PATH = MODELS_DIR / "metrics_b1.json"
CIML_METRICS_PATH = MODELS_DIR / "metrics_ciml.json"
ABLATION_PATH = MODELS_DIR / "ablation_summary.json"
SUBMISSION_PATH = SUBMISSIONS_DIR / "submission_b1.csv"
CIML_SUBMISSION_PATH = SUBMISSIONS_DIR / "submission_ciml.csv"

# M5 timeline constants (doubled training window: 864 train days d_1050..d_1913)
HORIZON = 28
LAST_HIST_DAY = 1941
VAL_START_DAY = 1914          # Locked hold-out window: d_1914..d_1941 (origin d_1913)
EVAL_START_DAY = 1942         # Unlabelled test window: d_1942..d_1969 (origin d_1941)
LAST_FORECAST_DAY = 1969
DEFAULT_START_DAY = 1184      # Exact 2 years of training history (730 days: d_1184..d_1913)
MAX_LAG_BUFFER = 112          # Warmup buffer for 56-day lags/rolling + 52-week price stats

# Rolling CV folds from Phase 2 of the build plan
CV_FOLDS = {
    "F1": (1773, 1774, 1801),
    "F2": (1801, 1802, 1829),
    "F3": (1829, 1830, 1857),
    "F4": (1857, 1858, 1885),
    "F5": (1885, 1886, 1913),
    "HOLDOUT": (1913, 1914, 1941),
}

# All 10 M5 stores across CA, TX, and WI (30,490 bottom series; 42,840 hierarchical series)
DEFAULT_STORES = [
    "CA_1", "CA_2", "CA_3", "CA_4",
    "TX_1", "TX_2", "TX_3",
    "WI_1", "WI_2", "WI_3",
]

RANDOM_SEED = 42

# Column definitions
ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
TARGET_COL = "sales"

# Within a per-store model, store_id and state_id are constant; keep item/dept/cat + events
CATEGORICAL_FEATURES = [
    "item_id",
    "dept_id",
    "cat_id",
    "wday_cat",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
]

CALENDAR_FEATURES = [
    "wday",
    "month",
    "year",
    "day_of_month",
    "week_of_year",
    "is_weekend",
    "snap",
    "item_age",
]

# Phase 3 & M1 Price features
# Static pre-window reference price tier (invariant to counterfactual shock on current P_t)
STATIC_PRICE_FEATURES = [
    "item_base_price",
]

# Dynamic own-price features with strict monotone signs w.r.t. current price P_t (Build Plan M1)
PRICE_SIGNS: dict[str, int] = {
    "log_price": -1,
    "price_rel_max52": -1,
    "price_rel_dept_store": -1,
    "price_wow_change": -1,
    "discount_depth": +1,  # 1 - P_t / max52 rises when P_t falls
}

# Ambiguous price features explicitly excluded in M1/CIML because they break counterfactual monotonicity
AMBIGUOUS_PRICE_FEATURES = {
    "price_std_52",
    "price_nunique",
}

B1_PRICE_FEATURES = STATIC_PRICE_FEATURES + list(PRICE_SIGNS.keys()) + sorted(AMBIGUOUS_PRICE_FEATURES)
CIML_PRICE_FEATURES = STATIC_PRICE_FEATURES + list(PRICE_SIGNS.keys())

# Phase 3 Lags (28..56) and Rolling windows on lag-28 sales
SALES_LAGS = [28, 29, 30, 35, 42, 49, 56]
ROLLING_WINDOWS = [7, 14, 28, 56]

LAG_FEATURES = (
    [f"sales_lag_{lag}" for lag in SALES_LAGS]
    + [
        f"sales_roll_{stat}_28_{win}"
        for win in ROLLING_WINDOWS
        for stat in ("mean", "std")
    ]
    + [
        "same_dow_mean_4w",
        "same_dow_ewm_5w",
        "dow_seasonality_ratio",
    ]
)

# Phase 3 Intermittency & M4 Censoring features (computed strictly on lag-28 history)
INTERMITTENCY_FEATURES = [
    "adi_56",
    "cv2_56",
    "zero_run_28",
    "days_since_sale_28",
    "censored_rate_56",
]

B1_FEATURE_COLS = (
    CATEGORICAL_FEATURES
    + CALENDAR_FEATURES
    + B1_PRICE_FEATURES
    + LAG_FEATURES
    + INTERMITTENCY_FEATURES
)

# M1-compliant feature set (excludes AMBIGUOUS_PRICE_FEATURES)
CIML_FEATURE_COLS = (
    CATEGORICAL_FEATURES
    + CALENDAR_FEATURES
    + CIML_PRICE_FEATURES
    + LAG_FEATURES
    + INTERMITTENCY_FEATURES
)

# Phase 4 Baseline B1 Per-Store Tweedie LightGBM hyperparameters
B1_LGBM_PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "metric": "rmse",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "n_jobs": 12,
    "seed": RANDOM_SEED,
    "verbose": -1,
}

# Phase 5 Constraint-Informed Per-Store LightGBM hyperparameters
# Per Build Plan M1/M2/M3: feature_fraction=1.0 (preserves monotone guarantees) &
# bagging_fraction=1.0 (preserves twin-row pairs and hierarchical day blocks).
CIML_LGBM_PARAMS = {
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "max_delta_step": 0.7,
    "monotone_constraints_method": "basic",
    "n_jobs": 12,
    "seed": RANDOM_SEED,
    "verbose": -1,
}

DEFAULT_NUM_BOOST_ROUND = 900
DEFAULT_EARLY_STOPPING_ROUNDS = 40
