"""End-to-end example: drive AnytimeMonitor from the command line.

Loads a long-format ratings CSV (columns ``listener_id, item, system,
rating`` — common synonyms ``session_id`` / ``user_id`` / ``paragraph`` /
``audio`` / ``score`` are accepted) and feeds it to the controller
**incrementally**, in a few batches, so you can watch the per-pair verdicts
tighten as data accumulates. Defaults to a bundled synthetic sample; point
``--input`` at your own CSV.

Run:
    python -m anytimemonitor.demo                        # bundled sample
    python -m anytimemonitor.demo --input my_ratings.csv
    python -m anytimemonitor.demo --mde-threshold 0.20 --n-batches 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .controller import AnytimeMonitor


DEFAULT_DATA = (
    Path(__file__).resolve().parent
    / "sample_uploads" / "demo_dnn_mos_moment2.csv"
)

CANONICAL = ["listener_id", "item", "system", "rating"]
SYNONYMS = {
    "session_id": "listener_id",
    "user_id": "listener_id",
    "paragraph": "item",
    "audio": "item",
    "score": "rating",
}


def load_data(path: Path) -> pd.DataFrame:
    """Read a long-format ratings CSV into the canonical schema."""
    df = pd.read_csv(path)
    df = df.rename(columns={k: v for k, v in SYNONYMS.items()
                            if k in df.columns and v not in df.columns})
    missing = [c for c in CANONICAL if c not in df.columns]
    if missing:
        raise SystemExit(
            f"CSV is missing required columns {missing}; got {list(df.columns)}"
        )
    return df[CANONICAL].copy()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Feed a ratings CSV to AnytimeMonitor batch by batch.")
    ap.add_argument("--input", default=str(DEFAULT_DATA),
                    help="long-format ratings CSV "
                         "(listener_id, item, system, rating)")
    ap.add_argument("--mde-threshold", type=float, default=0.30)
    ap.add_argument("--n-batches", type=int, default=3)
    args = ap.parse_args()

    data_path = Path(args.input)
    if not data_path.exists():
        print(f"ERROR: input file not found: {data_path}", file=sys.stderr)
        return 1

    df = load_data(data_path)
    print(f"Loaded {len(df)} ratings "
          f"({df.system.nunique()} systems, {df.item.nunique()} items, "
          f"{df.listener_id.nunique()} listeners) from {data_path.name}")
    print(f"Feeding incrementally in {args.n_batches} batches")

    ctrl = AnytimeMonitor(mde_threshold=args.mde_threshold)

    # split listener-by-listener so each batch contains complete sessions
    listeners = sorted(df["listener_id"].unique())
    chunks = [listeners[i::args.n_batches] for i in range(args.n_batches)]
    for i, listener_set in enumerate(chunks, start=1):
        batch = df[df.listener_id.isin(listener_set)]
        ctrl.add_ratings(batch)
        print(f"\n{'#' * 60}")
        print(f"# Batch {i}/{args.n_batches} fed "
              f"({len(batch)} ratings, cumulative: {ctrl.n_ratings})")
        print(f"{'#' * 60}")
        print(ctrl.report())

    return 0


if __name__ == "__main__":
    sys.exit(main())
