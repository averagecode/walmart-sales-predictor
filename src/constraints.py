"""Phase 5 Constraint-Informed LightGBM modules (M1, M2, M3, M4, M5) per Build Plan."""

from __future__ import annotations

from collections.abc import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import cg

from src.config import AMBIGUOUS_PRICE_FEATURES, PRICE_SIGNS, RANDOM_SEED, TARGET_COL
from src.features import rebuild_price_features
from src.metrics import WRMSSEContext


# ---------------------------------------------------------------------------
# M1: Monotone Own-Price Vector & Post-Training Booster Assertion
# ---------------------------------------------------------------------------
def monotone_vector(feature_names: list[str]) -> list[int]:
    """Build LightGBM monotone_constraints vector; assert no ambiguous price features."""
    bad = AMBIGUOUS_PRICE_FEATURES.intersection(feature_names)
    if bad:
        raise AssertionError(f"Drop ambiguous price features before M1 training: {bad}")
    return [PRICE_SIGNS.get(f, 0) for f in feature_names]


def assert_monotone_booster(booster: lgb.Booster, expected: list[int]) -> None:
    """Verify LightGBM did not silently drop monotone_constraints during training."""
    dumped = booster.dump_model()
    cfg_str = str(dumped.get("monotone_constraints", []))
    if any(v != 0 for v in expected) and cfg_str in ("[]", "None"):
        # Fallback check on booster params dictionary
        p_mc = booster.params.get("monotone_constraints")
        if not p_mc:
            raise AssertionError("Monotone constraints were silently dropped by LightGBM!")


# ---------------------------------------------------------------------------
# Per-Series Init Score (Build Plan M3: custom objectives skip boost_from_average)
# ---------------------------------------------------------------------------
def compute_series_init_scores(
    df_train: pd.DataFrame,
    exclude_censored: bool = True,
    floor: float = 0.02,
) -> dict[str, float]:
    """Compute log(mean sales) per series strictly on training history."""
    if exclude_censored and "is_censored_stockout" in df_train.columns:
        valid = df_train[df_train["is_censored_stockout"] == 0]
    else:
        valid = df_train

    means = valid.groupby("id", observed=True)[TARGET_COL].mean()
    all_ids = df_train["id"].cat.categories if hasattr(df_train["id"], "cat") else df_train["id"].unique()
    init_map: dict[str, float] = {}
    for sid in all_ids:
        m = float(means.get(sid, floor))
        if not np.isfinite(m) or m < floor:
            m = floor
        init_map[str(sid)] = round(float(np.log(m)), 6)
    return init_map


def map_init_scores(df: pd.DataFrame, init_map: dict[str, float], default: float = -3.912) -> np.ndarray:
    """Map series-level log(mean) init_score onto every row of `df`."""
    return df["id"].astype(str).map(init_map).fillna(default).to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# M2 & M4: WRMSSE-Aligned Row Weights + Stock-Out Censoring Mask
# ---------------------------------------------------------------------------
def compute_wrmsse_row_weights(
    df_train: pd.DataFrame,
    wrmsse_ctx: WRMSSEContext | None,
    mask_censored: bool = True,
) -> np.ndarray:
    """Build Plan M2 + M4: w_i proportional to dollar_weight_i / sqrt(scale_i), mean 1,
    with M4 censored stock-out days masked to weight 0."""
    if wrmsse_ctx is not None:
        ids = wrmsse_ctx.ids_df["id"].astype(str).to_numpy()
        raw_w = wrmsse_ctx.bottom_weights / np.sqrt(np.maximum(wrmsse_ctx.bottom_scales, 1e-6))
        # Smooth clip so temporarily dormant seasonal SKUs retain a small positive weight
        pos = raw_w[raw_w > 0]
        min_pos = float(np.percentile(pos, 5)) if len(pos) > 0 else 1.0
        max_pos = float(np.percentile(pos, 99)) if len(pos) > 0 else 1.0
        clipped_w = np.clip(raw_w, 0.25 * min_pos, max_pos)
        w_lookup = dict(zip(ids, clipped_w))
        row_w = df_train["id"].astype(str).map(w_lookup).fillna(min_pos).to_numpy(dtype=np.float32)
    else:
        row_w = np.ones(len(df_train), dtype=np.float32)

    # Normalize active weights to mean 1.0 before applying M4 zero-mask
    mean_w = float(np.mean(row_w))
    if mean_w > 0:
        row_w = (row_w / np.float32(mean_w)).astype(np.float32)

    if mask_censored and "is_censored_stockout" in df_train.columns:
        cens = df_train["is_censored_stockout"].to_numpy() == 1
        row_w = np.where(cens, np.float32(0.0), row_w)

    return row_w


# ---------------------------------------------------------------------------
# M3: Counterfactual Twin-Row Augmentation (+5% and +10% own-price shocks)
# ---------------------------------------------------------------------------
def build_twin_training_data(
    df_train: pd.DataFrame,
    row_weights: np.ndarray,
    init_scores: np.ndarray,
    sample_frac: float = 0.08,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Append counterfactual twin rows (y=0, w=0) for price-varying items (Build Plan M3)."""
    rng = np.random.default_rng(seed)
    n_orig = len(df_train)

    # Candidate pool: active non-censored rows whose item exhibits historical price variation
    has_p_var = (df_train["price_std_52"].to_numpy() > 1e-4) | (
        np.abs(df_train["price_rel_max52"].to_numpy() - 1.0) > 1e-3
    )
    eligible = np.flatnonzero((row_weights > 0) & has_p_var)
    if len(eligible) == 0:
        eligible = np.flatnonzero(row_weights > 0)

    n_twins = max(2, int(round(sample_frac * len(eligible))))
    n_twins = min(n_twins, len(eligible))
    chosen = rng.choice(eligible, size=n_twins, replace=False)

    half = n_twins // 2
    idx_5 = chosen[:half]
    idx_10 = chosen[half:]

    twins_5 = rebuild_price_features(df_train.iloc[idx_5], price_mult=1.05)
    twins_10 = rebuild_price_features(df_train.iloc[idx_10], price_mult=1.10)
    twin_orig_idx = np.concatenate([idx_5, idx_10]).astype(np.int32)

    df_aug = pd.concat([df_train, twins_5, twins_10], ignore_index=True)
    for col in df_train.columns:
        if isinstance(df_train[col].dtype, pd.CategoricalDtype):
            df_aug[col] = df_aug[col].astype(df_train[col].dtype)

    y_aug = np.concatenate([
        df_train[TARGET_COL].to_numpy(dtype=np.float32),
        np.zeros(n_twins, dtype=np.float32),
    ])
    w_aug = np.concatenate([
        row_weights.astype(np.float32),
        np.zeros(n_twins, dtype=np.float32),
    ])
    init_aug = np.concatenate([
        init_scores.astype(np.float64),
        init_scores[twin_orig_idx].astype(np.float64),
    ])
    is_twin = np.zeros(n_orig + n_twins, dtype=bool)
    is_twin[n_orig:] = True
    pair_idx = np.full(n_orig + n_twins, -1, dtype=np.int32)
    pair_idx[n_orig:] = twin_orig_idx

    return df_aug, y_aug, w_aug, init_aug, is_twin, pair_idx


# ---------------------------------------------------------------------------
# M2 + M3: Custom Tweedie + Sparse Hierarchical + Twin-Row Elasticity Objective
# ---------------------------------------------------------------------------
def make_ciml_objective(
    df_aug: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    is_twin: np.ndarray,
    pair_idx: np.ndarray,
    rho: float = 1.1,
    lam_twin: float = 0.5,
    target_grad_ratio: float = 0.10,
    lam_hier: float = 0.08,
    margin: float = 0.0,
    eps: float = 1e-6,
) -> Callable[[np.ndarray, lgb.Dataset], tuple[np.ndarray, np.ndarray]]:
    """Build Plan M2 + M3 custom objective w.r.t. raw log-score F.

    1. Weighted Tweedie deviance loss (rho = 1.1, always-positive Hessian).
    2. M3 Twin-row elasticity penalty: penalizes F[twin] - F[orig] + margin > 0 with
       Wang, Teng & Perdikaris (2021) gradient-norm-ratio balancing.
    3. M2 Sparse hierarchical loss (Sprangers et al.) across Store, Store×Cat, and
       Store×Dept daily aggregates using log-link chain rule.
    """
    y_f = y.astype(np.float32, copy=False)
    w_f = w.astype(np.float32, copy=False)
    twins = np.flatnonzero(is_twin).astype(np.int32)
    origs = pair_idx[twins].astype(np.int32)
    active_orig = np.flatnonzero((~is_twin) & (w_f > 0)).astype(np.int32)

    # Precompute daily hierarchical aggregation group codes on active non-twin rows:
    # 3 in-store levels: Store-Day, (Store, Cat)-Day, (Store, Dept)-Day
    sub = df_aug.iloc[active_orig]
    d_vals = sub["d_num"].to_numpy(dtype=np.int32)
    cat_vals = sub["cat_id"].cat.codes.to_numpy(dtype=np.int32)
    dept_vals = sub["dept_id"].cat.codes.to_numpy(dtype=np.int32)

    hier_groups: list[tuple[np.ndarray, np.ndarray, int]] = []
    for key_arr in (
        d_vals,
        d_vals * 16 + cat_vals,
        d_vals * 32 + dept_vals,
    ):
        codes, _ = pd.factorize(key_arr, sort=False)
        codes_i32 = codes.astype(np.int32)
        n_grp = int(codes_i32.max()) + 1 if len(codes_i32) > 0 else 0
        # Sprangers scale d = n_levels * aggregate_size
        counts = np.bincount(codes_i32, minlength=n_grp).astype(np.float32)
        d_scale = np.maximum(np.float32(3.0) * counts, np.float32(1.0))
        hier_groups.append((codes_i32, d_scale, n_grp))

    one_m_rho = np.float32(1.0 - rho)
    two_m_rho = np.float32(2.0 - rho)

    def fobj(f_raw: np.ndarray, _data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        f_clamped = np.clip(f_raw, -12.0, 10.0).astype(np.float32, copy=False)
        a = np.exp(one_m_rho * f_clamped)
        b = np.exp(two_m_rho * f_clamped)

        # 1. Weighted Tweedie gradient & Hessian
        g = w_f * (-y_f * a + b)
        h = w_f * (-y_f * one_m_rho * a + two_m_rho * b)

        # 2. M3 Twin-row elasticity penalty: F[twin] <= F[orig] - margin
        if lam_twin > 0.0 and len(twins) > 0:
            v = f_clamped[twins] - f_clamped[origs] + np.float32(margin)
            act = v > 0.0
            if np.any(act):
                # Gradient-norm-ratio balancing (Wang, Teng & Perdikaris 2021)
                mean_g_data = float(np.mean(np.abs(g[active_orig]))) if len(active_orig) > 0 else 1.0
                mean_v = float(np.mean(v[act]))
                lam_eff = float(lam_twin)
                if mean_v > 1e-5 and mean_g_data > 1e-6:
                    lam_eff = float(
                        np.clip(
                            0.5 * target_grad_ratio * mean_g_data / mean_v,
                            0.05 * lam_twin,
                            5.0 * lam_twin,
                        )
                    )
                gp = np.float32(2.0 * lam_eff) * np.where(act, v, np.float32(0.0))
                hp = np.float32(4.0 * lam_eff) * act.astype(np.float32)
                np.add.at(g, twins, gp)
                np.add.at(g, origs, -gp)
                np.add.at(h, twins, hp)
                np.add.at(h, origs, hp)

        # 3. M2 Sparse hierarchical loss across Store / Cat / Dept daily totals
        if lam_hier > 0.0 and len(active_orig) > 0:
            mu_act = b[active_orig] / np.maximum(a[active_orig], np.float32(1e-12))
            res_act = mu_act - y_f[active_orig]
            g_h = np.zeros(len(active_orig), dtype=np.float32)
            h_h = np.zeros(len(active_orig), dtype=np.float32)
            lh = np.float32(lam_hier)
            for codes_i32, d_scale, n_grp in hier_groups:
                agg_err = np.bincount(codes_i32, weights=res_act, minlength=n_grp).astype(
                    np.float32
                )
                scaled_err = agg_err / d_scale
                g_h += lh * scaled_err[codes_i32] * mu_act
                h_h += lh * (np.float32(1.0) / d_scale[codes_i32]) * (mu_act * mu_act)
            g[active_orig] += g_h
            h[active_orig] += h_h

        return g, np.maximum(h, np.float32(eps))

    return fobj


def tweedie_loglink_rmse_eval(
    f_raw: np.ndarray,
    eval_data: lgb.Dataset,
) -> tuple[str, float, bool]:
    """RMSE evaluation callback for log-link custom objectives (F includes init_score)."""
    y = eval_data.get_label()
    mu = np.exp(np.clip(f_raw, -12.0, 10.0))
    rmse = float(np.sqrt(np.mean((y - mu) ** 2)))
    return "rmse", rmse, False


# ---------------------------------------------------------------------------
# M5: Sparse WLS Structural Reconciliation via Conjugate Gradients
# ---------------------------------------------------------------------------
def wls_struct_reconcile(
    yhat_all: np.ndarray,
    s_matrix: sp.csr_matrix,
    nonneg: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconcile base forecasts across all levels using matrix-free sparse CG WLS (W = diag(S 1)).

    Uses a LinearOperator `v -> S' W^-1 (S v)` instead of forming `S' W^-1 S` explicitly
    (forming `S' W^-1 S` densifies due to the Level-1 Total row of all 1s = 7.4 GB).
    Returns `(reconciled_all, reconciled_bottom)`.
    """
    from scipy.sparse.linalg import LinearOperator

    n_b = s_matrix.shape[1]
    winv = 1.0 / np.maximum(np.asarray(s_matrix.sum(axis=1)).ravel(), 1.0)
    lhs_op = LinearOperator(
        shape=(n_b, n_b),
        matvec=lambda v: s_matrix.T @ (winv * (s_matrix @ v)),
        dtype=np.float64,
    )
    rhs = s_matrix.T @ (winv[:, None] * yhat_all)
    cols = []
    for j in range(rhs.shape[1]):
        sol, _ = cg(lhs_op, rhs[:, j], rtol=1e-7, maxiter=300)
        cols.append(sol)
    xb = np.column_stack(cols)
    if nonneg:
        xb = np.clip(xb, 0.0, None)
    return s_matrix @ xb, xb


# ---------------------------------------------------------------------------
# Inventory Conservation Trajectory Diagnostic (dI/dt = S(t) - D_hat(t))
# ---------------------------------------------------------------------------
def simulate_inventory_trajectory(
    df_series: pd.DataFrame,
    demand_col: str = "pred",
    feedback_gain: float = 0.30,
) -> pd.DataFrame:
    """Integrate dI(t)/dt = S(t) - D_hat(t) for series-level replenishment visualization."""
    out = df_series.sort_values("d_num").copy()
    d_hat = out[demand_col].to_numpy(dtype=np.float64)
    s_plan = out["same_dow_ewm_5w"].to_numpy(dtype=np.float64)

    mean_d = max(float(np.mean(d_hat)), float(np.mean(s_plan)))
    cap = 5.0 * mean_d + 3.0
    target = 0.5 * cap
    inv_curr = target

    inv_start = np.empty(len(out), dtype=np.float64)
    inv_end = np.empty(len(out), dtype=np.float64)
    s_in = np.empty(len(out), dtype=np.float64)

    for k in range(len(out)):
        inv_start[k] = inv_curr
        s_t = max(0.0, s_plan[k] + feedback_gain * (target - inv_curr))
        # Ensure physical stock availability I(t-1) + S(t) >= D_hat(t)
        if inv_curr + s_t < d_hat[k]:
            s_t = d_hat[k] - inv_curr
        s_in[k] = s_t
        inv_curr = inv_curr + s_t - d_hat[k]
        inv_end[k] = inv_curr

    out["inv_start"] = inv_start
    out["inv_end"] = inv_end
    out["supply_inflow"] = s_in
    out["ode_residual"] = (out["inv_end"] - out["inv_start"]) - (out["supply_inflow"] - out[demand_col])
    return out
