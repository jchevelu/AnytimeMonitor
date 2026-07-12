# Demo CSVs for the AnytimeMonitor "Upload CSV" path

Two snapshots of the *same* incremental MOS study, for exercising the
upload feature end to end and showing the monitor converge.

| file | listeners | items | ratings | verdicts (defaults) |
|------|-----------|-------|---------|---------------------|
| `demo_dnn_mos_moment1.csv` | 12 | 24 | 336 | 10 STOP / 11 CONTINUE / 0 WAIT |
| `demo_dnn_mos_moment2.csv` | 24 | 48 | 672 | 15 STOP / 6 CONTINUE / 0 WAIT |
| `demo_dnn_mos_moment3.csv` | 26 | 73 | 1022 | 18 STOP / 3 CONTINUE / 0 WAIT |

Each file is a superset of the previous. `moment1 → moment2` grows block by
block (fresh items *and* listeners together — the K=2 more-items design the
paper advocates). `moment2 → moment3` is a **pure items-axis** increment: it
adds the 25 brand-new items the in-app **"+items" predictor** flags as what
resolves the next CONTINUE pairs. It works: C-D and D-E (the two the
predictor ranks first) both flip to STOP at moment3 — a live check that the
predictor's call comes true.

## Provenance (the data is simulated, and why)

No corpus we have meets both demo constraints at once — real Blizzard
*challenge* data is latin-square *partial* (K=1 paired → the monitor never
concludes) and the only fully-paired corpus (BTTF) is already a preset. So
these ratings are generated from a calibrated model:

- **system means** = the 7 real per-system means of Blizzard Challenge 2025,
  hub BH1, A1 naturalness (A–G, 1–5).
- **variance regime** = BTTF `only_dnn × Naturalness` (DNN-era, era-matched
  to a 2025 neural challenge), crossed 3-way decomposition:
  σ²_int = σ²_ab = 0.026, σ²_lisSys = σ²_ga = 0.102,
  σ²_eval = σ²_eval_3way = 0.638 (r = 0.041).

Full detail + the mapping rationale are in `make_sample_csvs.py`.
Regenerate with:

```bash
.../envs/claude-tools/bin/python anytimemonitor/sample_uploads/make_sample_csvs.py
```

## Driving the demo

1. Sidebar → source **Upload CSV** → upload `demo_dnn_mos_moment1.csv`.
   Scale auto-detects as 1–5. Leave controller settings at defaults
   (δ_equiv = 10 %, AVCI, K-aware WAIT). → ~10/21 pairs STOP.
2. Re-upload `demo_dnn_mos_moment2.csv` (the later snapshot). → ~15/21 STOP,
   the rest still CONTINUE: the monitor has resolved more pairs as items +
   listeners grew, with no structural WAIT.

No STOP_EQUIV appears here (the closest pairs sit just above the precision
gate); the EH1-like simulated preset is the one to show for EQUIV.
