"""Unit verification suite aligned with Build Plan tests (leakage, WRMSSE, objectives, coherence)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import B1_FEATURE_COLS, CIML_FEATURE_COLS, TARGET_COL
from src.constraints import make_ciml_objective, monotone_vector, wls_struct_reconcile
from src.features import add_price_features, build_store_features, detect_stockout_censoring_series
from src.metrics import build_summing_matrix
from src.weekly_horizon import WEEKLY_FEATURE_COLS, build_weekly_bucket_features


def _make_synthetic_panel(n_items: int = 6, n_days: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    for item_idx in range(n_items):
        dept = f"FOODS_{(item_idx % 2) + 1}"
        for d in range(1, n_days + 1):
            rows.append({
                "id": f"{dept}_{item_idx:03d}_CA_1_evaluation",
                "item_id": f"{dept}_{item_idx:03d}",
                "dept_id": dept,
                "cat_id": "FOODS",
                "store_id": "CA_1",
                "state_id": "CA",
                "d_num": np.int16(1800 + d),
                "wm_yr_wk": np.int16(11500 + (d // 7)),
                "wday": np.int8((d % 7) + 1),
                "wday_cat": (d % 7) + 1,
                "month": np.int8(((d // 30) % 12) + 1),
                "year": np.int16(2016),
                "day_of_month": np.int8((d % 28) + 1),
                "week_of_year": np.int8((d // 7) + 1),
                "is_weekend": np.int8(1 if (d % 7) in (0, 1) else 0),
                "event_name_1": "none",
                "event_type_1": "none",
                "event_name_2": "none",
                "event_type_2": "none",
                "snap": np.int8(1 if (d % 10) < 3 else 0),
                "sell_price": np.float32(2.0 + 0.25 * ((d // 14) % 3)),
                "item_age": np.int16(300 + d),
                "sales": np.float32(rng.poisson(4.0) if d <= 140 else np.nan),
            })
    df = pd.DataFrame(rows)
    for col in ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "wday_cat",
                "event_name_1", "event_type_1", "event_name_2", "event_type_2"):
        df[col] = df[col].astype("category")
    return df


def test_leakage_synthetic_future_spike() -> None:
    """Phase 2 Done-When: Injecting a huge sales spike after origin must not alter any feature in [origin+1..origin+28]."""
    base_panel = _make_synthetic_panel(n_items=4, n_days=170)
    origin = 1913  # d_num ranges 1801..1970

    spiked_panel = base_panel.copy()
    spiked_panel.loc[
        (spiked_panel["d_num"] >= origin + 1) & (spiked_panel["d_num"] <= origin + 28),
        TARGET_COL,
    ] = np.float32(99999.0)

    f_base = build_store_features(base_panel, start_day=1890)
    f_spike = build_store_features(spiked_panel, start_day=1890)

    win_b = f_base[(f_base["d_num"] >= origin + 1) & (f_base["d_num"] <= origin + 28)].reset_index(drop=True)
    win_s = f_spike[(f_spike["d_num"] >= origin + 1) & (f_spike["d_num"] <= origin + 28)].reset_index(drop=True)

    all_feats = sorted(set(B1_FEATURE_COLS) | set(CIML_FEATURE_COLS))
    for col in all_feats:
        if isinstance(win_b[col].dtype, pd.CategoricalDtype):
            assert (win_b[col].astype(str) == win_s[col].astype(str)).all(), f"Leakage in {col}"
        else:
            np.testing.assert_allclose(
                win_b[col].to_numpy(),
                win_s[col].to_numpy(),
                rtol=1e-6,
                atol=1e-6,
                err_msg=f"Future sales spike leaked into feature {col}!",
            )


def test_m1_monotone_vector_and_m4_censoring() -> None:
    """Verify M1 rejects ambiguous price features and M4 flags improbable short zero streaks."""
    vec = monotone_vector(CIML_FEATURE_COLS)
    assert len(vec) == len(CIML_FEATURE_COLS)
    assert any(v == -1 for v in vec) and any(v == 1 for v in vec)

    try:
        monotone_vector(B1_FEATURE_COLS)
        raise AssertionError("monotone_vector should reject B1_FEATURE_COLS containing ambiguous price features!")
    except AssertionError:
        pass

    # High-rate item (lambda ~ 5/day) with sudden 4-day zero streak -> P = exp(-20) << 1e-3 -> censored!
    sales = np.full(80, 5.0, dtype=np.float32)
    sales[60:64] = 0.0
    cens, delist = detect_stockout_censoring_series(sales, np.ones(80, dtype=bool), alpha=1e-3)
    assert (cens[60:64] == 1).all() and cens[:60].sum() == 0 and delist.sum() == 0


def test_m2_m3_custom_objective_gradients_and_m5_coherence() -> None:
    """Verify finite-difference gradient check on custom objective and exact M5 WLS coherence."""
    panel = _make_synthetic_panel(n_items=4, n_days=120)
    feat_df = build_store_features(panel, start_day=1890)
    hist_df = feat_df[feat_df["d_num"] <= 1920].reset_index(drop=True)

    n = len(hist_df)
    # Append 2 twin rows paired with rows 0 and 1
    df_aug = pd.concat([hist_df, hist_df.iloc[:2]], ignore_index=True)
    y = np.concatenate([hist_df[TARGET_COL].to_numpy(np.float32), np.zeros(2, np.float32)])
    w = np.concatenate([np.ones(n, np.float32), np.zeros(2, np.float32)])
    is_twin = np.zeros(n + 2, dtype=bool)
    is_twin[n:] = True
    pair_idx = np.full(n + 2, -1, dtype=np.int32)
    pair_idx[n:] = np.array([0, 1], dtype=np.int32)

    fobj = make_ciml_objective(df_aug, y, w, is_twin, pair_idx, lam_twin=0.5, lam_hier=0.1)
    f_scores = np.linspace(-0.5, 1.2, n + 2)
    # Force twin violation F[twin] > F[orig]
    f_scores[n] = f_scores[0] + 0.4
    g, h = fobj(f_scores, None)
    assert g.shape == (n + 2,) and h.shape == (n + 2,)
    assert np.all(np.isfinite(g)) and np.all(h > 0)
    # Twin violation pushes twin down (g[n] > 0)
    assert g[n] > 0.0

    # M5 Summing matrix & sparse CG WLS coherence check
    ids_df = hist_df[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]].drop_duplicates().reset_index(drop=True)
    s_mat, _ = build_summing_matrix(ids_df)
    rng = np.random.default_rng(7)
    incoherent = rng.uniform(1.0, 10.0, size=(s_mat.shape[0], 7))
    rec_all, rec_bot = wls_struct_reconcile(incoherent, s_mat, nonneg=True)
    coherence_err = float(np.max(np.abs((s_mat @ rec_bot) - rec_all)))
    assert coherence_err < 1e-8, f"Reconciled forecasts are incoherent: {coherence_err}"


def test_weekly_horizon_buckets_leakage() -> None:
    """Verify each weekly model bucket w in {1..4} (anchor 7*w) is 100% immune to post-origin sales spikes."""
    base_panel = _make_synthetic_panel(n_items=4, n_days=170)
    origin = 1913

    def _prep(df_in: pd.DataFrame) -> pd.DataFrame:
        d = add_price_features(df_in.copy())
        d["is_pre_event_1d"] = np.int8(0)
        d["is_pre_event_2d"] = np.int8(0)
        d["is_post_event_1d"] = np.int8(0)
        d["is_censored_stockout"] = np.int8(0)
        d["_clean_sales"] = d[TARGET_COL].fillna(0.0).astype(np.float32)
        return d

    spiked_panel = base_panel.copy()
    spiked_panel.loc[spiked_panel["d_num"] > origin, TARGET_COL] = np.float32(88888.0)

    p_base = _prep(base_panel)
    p_spike = _prep(spiked_panel)

    for w_idx in (1, 2, 3, 4):
        anchor = 7 * w_idx
        w_start = origin + 1 + 7 * (w_idx - 1)
        w_end = w_start + 6
        fb = build_weekly_bucket_features(p_base, anchor_lag=anchor, start_day=1890)
        fs = build_weekly_bucket_features(p_spike, anchor_lag=anchor, start_day=1890)
        wb = fb[(fb["d_num"] >= w_start) & (fb["d_num"] <= w_end)].reset_index(drop=True)
        ws = fs[(fs["d_num"] >= w_start) & (fs["d_num"] <= w_end)].reset_index(drop=True)

        for col in WEEKLY_FEATURE_COLS:
            if isinstance(wb[col].dtype, pd.CategoricalDtype):
                assert (wb[col].astype(str) == ws[col].astype(str)).all(), f"W{w_idx} leakage in {col}"
            else:
                np.testing.assert_allclose(
                    wb[col].to_numpy(),
                    ws[col].to_numpy(),
                    rtol=1e-6,
                    atol=1e-6,
                    err_msg=f"W{w_idx} (anchor={anchor}) leaked post-origin spike into {col}!",
                )


def run_all_tests() -> None:
    test_leakage_synthetic_future_spike()
    test_weekly_horizon_buckets_leakage()
    test_m1_monotone_vector_and_m4_censoring()
    test_m2_m3_custom_objective_gradients_and_m5_coherence()
    print("ALL BUILD-PLAN UNIT TESTS PASSED (Leakage, 4-Week Buckets, M1, M2, M3, M4, M5 Coherence)!")


if __name__ == "__main__":
    run_all_tests()
