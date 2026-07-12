#!/usr/bin/env python3
"""Build two demo CSVs for the AnytimeMonitor "Upload CSV" path.

Two snapshots of the *same* incremental MOS study, growing block by block:
each new latin-square block adds `items_per_block` fresh items AND K fresh
listeners together (the realistic "add a wave of raters on new material"
unit, and exactly the K=2 more-items design the paper advocates).

  moment1 — 6 blocks  -> 12 listeners, 24 items
  moment2 — 12 blocks -> 24 listeners, 48 items  (superset of moment1)

The ratings are SIMULATED, not real, because no corpus we have satisfies
both constraints at once: real Blizzard *challenge* data is latin-square
*partial* (K=1 paired -> the monitor can never conclude), and the only
fully-paired corpus (BTTF) is already a built-in preset. So we calibrate a
realistic generator and emit it as an uploadable CSV:

  - system means: the 7 REAL system means of Blizzard Challenge 2025, hub
    BH1, A1 naturalness MOS (A..G, on the 1-5 scale) — an untreated corpus,
    so the signal structure is grounded in real 2025 data.
  - variance regime: BTTF `only_dnn x Naturalness`, the DNN-era block
    (era-matched to a 2025 neural challenge), read from the frozen paper
    package `paper/experiments/05_bttf/data/bttf_variance.csv`. Mapped to
    the generator's Y_ijl = mu_i + (ab)_ij + (ga)_li + eps model via the
    CROSSED 3-way decomposition (memory reference_bttf_sigma2_columns):
        sigma2_int  = sigma2_ab        (item x system interaction)
        sigma2_lisSys = sigma2_ga      (listener x system interaction)
        sigma2_eval = sigma2_eval_3way (residual)
    BTTF's item / listener main effects and the listener x item term are
    dropped: they cancel in a system *difference*, which is all the
    controller reads. r = sigma2_int/sigma2_eval = 0.041 (DNN-era: small,
    so systems separate fast and the items floor is fine even at low N).

No EQUIV verdicts arise here (the closest pairs sit just above the
precision gate at delta_equiv=10%); that is fine — the EH1-like preset
already showcases EQUIV. Here the story is monotone SEP convergence:
moment1 ~10/21 STOP, moment2 ~15/21 STOP, no structural WAIT.

Output schema is the controller's canonical one
(`listener_id, item, system, rating`). Ratings are rounded to integers to
look like a real 1-5 MOS ballot. Row order follows block/listener arrival;
the upload path preserves CSV row order (shuffle_seed=None), so the replay
follows the study's true growth.

Run from the repository root:
  python anytimemonitor/sample_uploads/make_sample_csvs.py
"""
import sys
from pathlib import Path

import pandas as pd

# Allow running as a plain script (python .../make_sample_csvs.py): put the
# project root on the path so `anytimemonitor` imports resolve.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from anytimemonitor.ui.state import generate_synthetic_ga

OUT_DIR = Path("anytimemonitor/sample_uploads")

# Blizzard Challenge 2025 BH1 A1-naturalness real per-system means (1-5).
BC2025_MEANS = {"A": 3.816, "B": 4.271, "C": 2.104, "D": 2.354,
                "E": 1.915, "F": 3.396, "G": 4.146}

# BTTF only_dnn x Naturalness, crossed 3-way decomposition (frozen pack).
SIGMA2_INT = 0.0261     # sigma2_ab
SIGMA2_EVAL = 0.6382    # sigma2_eval_3way
SIGMA2_LISSYS = 0.1018  # sigma2_ga

L_POOL, N_ITEMS, K, SEED = 24, 48, 2, 7
MOMENT1_LISTENERS = 12  # first 6 blocks
MOMENT3_EXTRA_ITEMS = 25  # the +items the predictor says resolves C-D, D-E


def _gen(n_items, L_pool, seed, labels):
    df = generate_synthetic_ga(
        n_items=n_items, L_pool=L_pool, K=K,
        sigma2_int=SIGMA2_INT, sigma2_eval=SIGMA2_EVAL,
        sigma2_ga=SIGMA2_LISSYS, seed=seed,
        system_labels=labels,
        system_means=[BC2025_MEANS[s] for s in labels],
        rating_range=(1.0, 5.0), design="latin_square_partial",
    )
    # generate_synthetic_ga already returns integer 1-5 ratings.
    return df[["listener_id", "item", "system", "rating"]]


def main() -> None:
    labels = list(BC2025_MEANS)
    full = _gen(N_ITEMS, L_POOL, SEED, labels)

    lis = sorted(full["listener_id"].unique())
    moment1 = full[full["listener_id"].isin(lis[:MOMENT1_LISTENERS])]
    moment2 = full

    # moment3 = moment2 + MOMENT3_EXTRA_ITEMS brand-new items, each rated by
    # K fresh listeners (one extra latin-square block). A pure items-axis
    # increment: it is the exact move the in-app "+items" predictor scores,
    # so moment3 lets you check its call (it flags C-D, then D-E, resolving).
    # Fresh seed = independent draws from the same regime; ids are offset
    # past moment2's (items I48.., listeners L024..) so the concat is a clean
    # superset of moment2.
    extra = _gen(MOMENT3_EXTRA_ITEMS, K, SEED + 1, labels)
    extra = extra.assign(
        item=extra["item"].str.slice(1).astype(int).add(N_ITEMS)
                          .map(lambda j: f"I{j:02d}"),
        listener_id=extra["listener_id"].str.slice(1).astype(int).add(L_POOL)
                          .map(lambda e: f"L{e:03d}"),
    )
    moment3 = pd.concat([moment2, extra], ignore_index=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = [("moment1", moment1, OUT_DIR / "demo_dnn_mos_moment1.csv"),
           ("moment2", moment2, OUT_DIR / "demo_dnn_mos_moment2.csv"),
           ("moment3", moment3, OUT_DIR / "demo_dnn_mos_moment3.csv")]
    for name, d, p in out:
        d.to_csv(p, index=False)
        print(f"{name}: {len(d):4d} ratings | {d.listener_id.nunique():2d} listeners"
              f" | {d.system.nunique()} systems | {d.item.nunique():2d} items -> {p}")


if __name__ == "__main__":
    main()
