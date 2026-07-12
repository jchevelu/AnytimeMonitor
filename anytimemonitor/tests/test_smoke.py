"""Smoke tests: the package installs, imports, and runs end to end.

Run (from the repository root)::

    pip install -e ".[test]"
    pytest -q

No external data is needed — a small synthetic MOS stream is built inline, so
the suite is self-contained and safe to run in CI or on a fresh checkout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from anytimemonitor import (
    AnytimeMonitor,
    Decision,
    VarianceEstimate,
    estimate_components,
)

PUBLIC_VERDICTS = {
    "STOP",
    "STOP_EQUIV",
    "CONTINUE",
    "WAIT",
    "CORPUS_LIMIT",
    "LISTENER_LIMIT",
}


def _synthetic_ratings(n_systems=3, n_items=20, n_listeners=12, seed=0):
    """A small fully-crossed MOS stream with a real between-system gap.

    Each listener rates every (system, item) cell once, so the listener-pool
    variance is identifiable and the controller does not sit in WAIT.
    """
    rng = np.random.default_rng(seed)
    sys_means = np.linspace(4.0, 2.5, n_systems)
    lis_bias = rng.normal(0.0, 0.3, (n_listeners, n_systems))
    item_eff = rng.normal(0.0, 0.4, (n_items, n_systems))
    rows = []
    for li in range(n_listeners):
        for it in range(n_items):
            for si in range(n_systems):
                r = (
                    sys_means[si]
                    + item_eff[it, si]
                    + lis_bias[li, si]
                    + rng.normal(0.0, 0.6)
                )
                rows.append(
                    {
                        "listener_id": f"L{li:03d}",
                        "item": f"I{it:02d}",
                        "system": f"S{si}",
                        "rating": float(np.clip(round(r), 1, 5)),
                    }
                )
    return pd.DataFrame(rows)


def test_public_api_imports():
    assert AnytimeMonitor is not None
    assert Decision is not None
    assert VarianceEstimate is not None
    assert callable(estimate_components)


def test_estimate_components_runs():
    ve = estimate_components(_synthetic_ratings())
    assert isinstance(ve, VarianceEstimate)
    assert ve.sigma2_eval > 0.0
    assert np.isfinite(ve.sigma2_int)


def test_decision_end_to_end():
    ctrl = AnytimeMonitor(mde_threshold=0.30)
    ctrl.add_ratings(_synthetic_ratings())
    dec = ctrl.decision("S0", "S2")
    assert isinstance(dec, Decision)
    assert dec.verdict in PUBLIC_VERDICTS
    # a fully-crossed 12-listener design is not structurally starved
    assert dec.verdict != "WAIT"
    # the interval is well-formed
    assert dec.ci_lo <= dec.ci_hi
    assert np.isfinite(dec.diff_mean)


def test_report_returns_text():
    ctrl = AnytimeMonitor(mde_threshold=0.30)
    ctrl.add_ratings(_synthetic_ratings())
    txt = ctrl.report()
    assert isinstance(txt, str) and txt.strip()


def test_wait_when_listener_pool_unidentifiable():
    """One item per listener → the listener×system term is unidentifiable,
    so the controller must abstain with WAIT rather than emit a verdict."""
    rng = np.random.default_rng(1)
    rows = [
        {
            "listener_id": f"L{li}",
            "item": f"I{li}",
            "system": f"S{si}",
            "rating": float(rng.integers(1, 6)),
        }
        for li in range(8)
        for si in range(2)
    ]
    ctrl = AnytimeMonitor(mde_threshold=0.30)
    ctrl.add_ratings(pd.DataFrame(rows))
    assert ctrl.decision("S0", "S1").verdict == "WAIT"
