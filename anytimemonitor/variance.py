"""Variance-components estimation (method of moments + Bayes regulariser).

Method-of-moments estimators for σ²_int and σ²_eval (global and
per-system) on a long-format ratings table, plus a Half-Cauchy
posterior on σ²_int that protects the controller's cold-start prior
from the MoM truncation at 0. σ²_lisSys is estimated per pair inside
the controller (``_build_d_items`` + listener-cluster bootstrap), not
here.

Inputs everywhere are pandas DataFrames with columns at minimum:
    listener_id, item, system, rating
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


def sigma2_int_halfcauchy_posterior(
    observed_cell_var: float,
    sigma2_eval: float,
    n_resids: int,
    k_mean: float,
    prior_scale: Optional[float] = None,
    grid_size: int = 600,
) -> dict[str, float]:
    """Posterior summary of σ²_int via a Half-Cauchy prior.

    Model (conditional on the MoM σ²_eval treated as known):

        observed_cell_var · n_resids / (σ²_int + σ²_eval/k_mean)
            ~ χ²_{n_resids - 1}            (scaled-χ² likelihood)
        σ²_int ~ Half-Cauchy(0, prior_scale)  (weakly informative)

    Returns a dict with ``median``, ``mean``, ``q05``, ``q95`` of the
    posterior over σ²_int evaluated on a log-spaced grid.

    Used as a regulariser for the small-sample regime where the MoM
    estimator
        ``σ̂²_int = max(0, observed_cell_var − σ²_eval / k_mean)``
    truncates to 0, breaking any cold-start prior anchored on σ²_int
    (cf. controller.py `_decision_avci`). The Half-Cauchy is bounded
    at 0 and weakly informative — it nudges σ²_int away from the
    truncation point without imposing a strong location.

    Notes:
    - ``prior_scale`` defaults to ``0.5 · sigma2_eval`` (weakly
      informative, corresponds to a ratio σ²_int / σ²_eval prior
      median of ~0.5). Pass an explicit value when calibration to a
      known regime is available.
    - The grid covers ``[1e-4, 10] × sigma2_eval`` log-spaced, which
      is the realistic σ²_int / σ²_eval range we have observed across
      the Blizzard panorama.
    """
    if sigma2_eval <= 0 or n_resids <= 1 or k_mean <= 0:
        return {"median": float("nan"), "mean": float("nan"),
                "q05": float("nan"), "q95": float("nan")}
    if prior_scale is None or prior_scale <= 0:
        prior_scale = 0.5 * sigma2_eval

    grid = np.logspace(-4.0, 1.0, grid_size) * sigma2_eval
    scale_grid = grid + sigma2_eval / k_mean

    # Scaled-χ²_{n_resids - 1} log-likelihood for the observed cell
    # variance treated as the sufficient statistic.
    nu = max(1, n_resids - 1)
    log_lik = (-0.5 * nu * np.log(scale_grid)
               - 0.5 * nu * observed_cell_var / scale_grid)

    # Half-Cauchy(0, prior_scale) log-prior on σ²_int.
    log_prior = -np.log(grid ** 2 + prior_scale ** 2)

    log_post = log_lik + log_prior
    log_post -= float(log_post.max())
    post = np.exp(log_post)
    s = float(post.sum())
    if s <= 0 or not np.isfinite(s):
        return {"median": float("nan"), "mean": float("nan"),
                "q05": float("nan"), "q95": float("nan")}
    post /= s

    cdf = np.cumsum(post)

    def _q(q: float) -> float:
        idx = int(np.searchsorted(cdf, q))
        idx = min(max(0, idx), grid_size - 1)
        return float(grid[idx])

    return {
        "median": _q(0.5),
        "mean": float(np.sum(grid * post)),
        "q05": _q(0.05),
        "q95": _q(0.95),
    }


@dataclass
class VarianceEstimate:
    """Output of `estimate_components`."""

    sigma2_int: float
    sigma2_eval: float
    r: float                  # σ²_int / σ²_eval, or NaN if σ²_eval = 0
    k_cell_mean: float        # mean K per (system, item) cell
    n_items: int
    n_systems: int
    n_cells_with_replicates: int  # cells with K ≥ 2 (contribute to σ²_eval)
    # Per-system variance components (heteroscedastic §4.3):
    # dict[system_name -> sigma²]. NaN if not estimable.
    sigma2_int_per_sys: dict
    sigma2_eval_per_sys: dict
    # Bayesian Half-Cauchy posterior median for σ²_int (regulariser
    # against the MoM truncation at 0). NaN when posterior cannot be
    # computed (n_items < 2, σ²_eval ≤ 0, etc.). Use this for the
    # cold-start prior in `_decision_avci` so the prior remains
    # load-bearing in small-sample regimes.
    sigma2_int_bayes: float = float("nan")
    sigma2_int_bayes_per_sys: dict = field(default_factory=dict)


def _global_two_way_mom(df: pd.DataFrame) -> dict:
    """Imbalance-robust global two-way (system x item) random-effects MoM.

    Independent re-implementation of
    ``paper/experiments/06_panorama/extract_components.py::robust_2way_numpy``
    (the two code-bases stay completely isolated; an equivalence test on an
    imbalanced table lives in ``src/test_am_robust_equiv.py``). Three
    imbalance-correct choices, all exact on balanced data:

      * sigma2_eval = POOLED within-(system x item)-cell residual variance
        (size-weighted), not the mean of per-cell variances;
      * the interaction mean square is the residual MS of an OLS additive fit
        (mu + S_i + I_j) to the FILLED cell means (correct projection under
        empty cells), not the nanmean marginal-means residual;
      * the cell-mean sampling-variance correction is sigma2_eval * mean(1/n_ij)
        (Jensen-exact), not sigma2_eval / mean(n_ij).

    Interaction df = n_filled - (n_sys + n_itm - 1) (matches the live df-fix).
    Returns the pieces the caller plugs into sigma2_int and the Half-Cauchy
    posterior; sigma2_int itself is clamped at 0 by the caller.
    """
    sys_codes = df["system"].astype("category").cat.codes.to_numpy(np.int64)
    itm_codes = df["item"].astype("category").cat.codes.to_numpy(np.int64)
    y = df["rating"].to_numpy(float)
    n_sys = int(sys_codes.max()) + 1
    n_itm = int(itm_codes.max()) + 1
    N = len(y)

    key = sys_codes * n_itm + itm_codes
    n_cells = n_sys * n_itm
    csum = np.bincount(key, weights=y, minlength=n_cells)
    ccnt = np.bincount(key, minlength=n_cells)
    filled = ccnt > 0
    n_filled = int(filled.sum())

    # Pooled within-cell residual -> sigma2_eval (singletons add 0 SS, 1 df).
    ss_within = float((y ** 2).sum() - (csum[filled] ** 2 / ccnt[filled]).sum())
    df_within = max(N - n_filled, 1)
    sigma2_eval = ss_within / df_within

    # OLS additive fit (intercept + sys dummies + item dummies) on filled cell
    # means -> interaction residual MS.
    cmean = csum[filled] / ccnt[filled]
    cnt = ccnt[filled].astype(float)
    cell_idx = np.nonzero(filled)[0]
    si = cell_idx // n_itm
    ij = cell_idx % n_itm
    X = np.zeros((n_filled, 1 + (n_sys - 1) + (n_itm - 1)))
    X[:, 0] = 1.0
    sa = si > 0
    X[np.arange(n_filled)[sa], si[sa]] = 1.0
    ia = ij > 0
    X[np.arange(n_filled)[ia], (n_sys - 1) + ij[ia]] = 1.0
    beta, *_ = np.linalg.lstsq(X, cmean, rcond=None)
    resid = cmean - X @ beta
    df_int = max(n_filled - (n_sys + n_itm - 1), 1)
    ms_resid_cm = float((resid ** 2).sum()) / df_int
    mean_inv_n = float((1.0 / cnt).mean())

    return dict(sigma2_eval=sigma2_eval, ms_resid_cm=ms_resid_cm,
                mean_inv_n=mean_inv_n, df_int=df_int, n_filled=n_filled)


def estimate_components(df: pd.DataFrame) -> VarianceEstimate:
    """Method-of-moments decomposition (heteroscedastic, §4.3).

    Global estimates (imbalance-robust core, unified 2026-06-19 with §6's
    `robust_2way_numpy` — see `_global_two_way_mom`):
        σ²_eval = POOLED within-cell residual variance (size-weighted)
        σ²_int  = max(0, MS_int − σ²_eval · mean(1/n_ij)), where MS_int is the
                  interaction MEAN SQUARE: SS of the residuals of an OLS
                  additive fit (μ + S_i + I_j) to the filled cell means,
                  divided by the interaction df n_filled−(S+I−1) (the df-fix
                  of 2026-06-14; dividing by n_cells−1 recovers only ~45% of a
                  known σ²_int at K=2). On balanced cells this reduces exactly
                  to the previous mean-of-cell-variances / σ²_eval/K_mean form.

    Per-system estimates (heteroscedastic):
        σ²_eval(i) = mean of within-cell variances over cells of system i
        σ²_int(i)  = max(0, Var of residuals (cell_mean − sys_mean −
                            item_mean + grand) for system i,
                            − σ²_eval(i) / K_i)
        NOTE: the per-system estimate carries a residual downward bias
        (~(1−1/S) from removing system i's own share of the item means, plus
        a K/I-dependent term); a proper per-system EMS re-derivation is
        pending. The controller prefers this per-system path for its
        cold-start prior, so the bias is bounded by the conservative max()
        floor in controller._decision_avci but not eliminated.

    Truncation at 0 occurs in small-sample regimes; the Bayesian
    Half-Cauchy fields below regularise it for cold-start consumers.
    """
    if len(df) < 4:
        raise ValueError(f"need ≥4 ratings, have {len(df)}")

    cell_grp = df.groupby(["system", "item"])["rating"]

    # σ²_eval (global): pooled within-cell variance
    within = []
    within_per_sys = {}
    for (sys_name, _item), vals in cell_grp:
        if len(vals) >= 2:
            v = vals.var(ddof=1)
            within.append(v)
            within_per_sys.setdefault(sys_name, []).append(v)
    if not within:
        raise ValueError("no cell with K ≥ 2; cannot estimate σ²_eval")
    sigma2_eval_per_sys = {
        s: float(np.mean(vs)) for s, vs in within_per_sys.items()
    }

    # --- Global core (T1): imbalance-robust two-way MoM, unified with §6's
    #     robust_2way_numpy (independent copy in `_global_two_way_mom`; the two
    #     code-bases stay isolated, equivalence pinned by
    #     src/test_am_robust_equiv.py). Pooled σ²_eval, OLS additive interaction
    #     MS, σ²_eval·mean(1/n) correction. Identical to the previous estimator
    #     on balanced cells; correct (not over-stated) under imbalance.
    g = _global_two_way_mom(df)
    sigma2_eval = g["sigma2_eval"]
    sigma2_int = max(0.0, g["ms_resid_cm"] - sigma2_eval * g["mean_inv_n"])

    # Per-system path (UNCHANGED — pending the T2 per-system EMS re-derivation):
    # the nanmean marginal-means residual + arithmetic k_mean. Carries the
    # documented ~(1−1/S) per-system attenuation; left bit-identical so the
    # global unification does not perturb the cold-start prior on balanced data.
    cell_means = df.pivot_table(index="system", columns="item",
                                values="rating", aggfunc="mean")
    grand_mean = float(np.nanmean(cell_means.values))
    sys_means = np.nanmean(cell_means.values, axis=1, keepdims=True)
    item_means = np.nanmean(cell_means.values, axis=0, keepdims=True)
    resid = cell_means.values - sys_means - item_means + grand_mean
    k_mean = float(cell_grp.size().mean())

    # σ²_int per system: variance of residuals row by row
    sigma2_int_per_sys = {}
    n_items_per_sys: dict[str, int] = {}
    cell_var_per_sys: dict[str, float] = {}
    resid_float = np.asarray(resid, dtype=float)
    for s_idx, sys_name in enumerate(cell_means.index):
        row_resid = resid_float[s_idx, :]
        row_resid = row_resid[~np.isnan(row_resid)]
        n_items_per_sys[sys_name] = int(len(row_resid))
        if len(row_resid) >= 2:
            v = float(np.var(row_resid, ddof=1))
            cell_var_per_sys[sys_name] = v
            ev = sigma2_eval_per_sys.get(sys_name, sigma2_eval)
            sigma2_int_per_sys[sys_name] = max(0.0, v - ev / k_mean)
        else:
            cell_var_per_sys[sys_name] = float("nan")
            sigma2_int_per_sys[sys_name] = float("nan")

    # Bayesian Half-Cauchy posterior median for σ²_int — protects the
    # cold-start prior from MoM truncation at 0. Global posterior uses
    # the robust interaction MS (OLS residual) and its df; per-system
    # posteriors use the per-system residual variance + items count. The χ²
    # likelihood df must match the interaction df (nu = n_resids - 1, so pass
    # df_int + 1). The harmonic k_eff = 1/mean(1/n) makes the posterior's
    # internal σ²_eval/k_eff correction equal the robust σ²_eval·mean(1/n).
    bayes_global = sigma2_int_halfcauchy_posterior(
        observed_cell_var=g["ms_resid_cm"],
        sigma2_eval=sigma2_eval,
        n_resids=g["df_int"] + 1,
        k_mean=1.0 / g["mean_inv_n"],
    )
    sigma2_int_bayes = float(bayes_global["median"])

    sigma2_int_bayes_per_sys: dict[str, float] = {}
    for sys_name in cell_means.index:
        cv = cell_var_per_sys.get(sys_name, float("nan"))
        ni = n_items_per_sys.get(sys_name, 0)
        ev = sigma2_eval_per_sys.get(sys_name, sigma2_eval)
        if np.isnan(cv) or ni < 2 or ev <= 0:
            sigma2_int_bayes_per_sys[sys_name] = float("nan")
        else:
            bayes_sys = sigma2_int_halfcauchy_posterior(
                observed_cell_var=cv, sigma2_eval=ev,
                n_resids=ni, k_mean=k_mean,
            )
            sigma2_int_bayes_per_sys[sys_name] = float(bayes_sys["median"])

    return VarianceEstimate(
        sigma2_int=sigma2_int,
        sigma2_eval=sigma2_eval,
        r=(sigma2_int / sigma2_eval) if sigma2_eval > 0 else float("nan"),
        k_cell_mean=k_mean,
        n_items=int(cell_means.shape[1]),
        n_systems=int(cell_means.shape[0]),
        n_cells_with_replicates=len(within),
        sigma2_int_per_sys=sigma2_int_per_sys,
        sigma2_eval_per_sys=sigma2_eval_per_sys,
        sigma2_int_bayes=sigma2_int_bayes,
        sigma2_int_bayes_per_sys=sigma2_int_bayes_per_sys,
    )
