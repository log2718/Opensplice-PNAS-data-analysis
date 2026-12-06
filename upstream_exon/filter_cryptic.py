#!/usr/bin/env python
"""Drop every sequence carrying a strong cryptic donor motif, then re-export.

The criterion is the one the C1/C3 analysis used:

    cryptic_donor_inslot_max > 0.5        (splice_sites head, in-slot only)

"In-slot" matters: the plasmid contains real donors outside the permuted
window and those are not cryptic, they are the construct. Only motifs inside
the varied slot count.

NOTE ON WHAT THIS COSTS. The committed scans cover 10,000 rows per library;
this filter needs the same column for every row, which comes from running
cryptic_fullctx.py over the full library (it rides in the same forward pass
as the usage head, so it is cheap per sequence but is still a pass).

NOTE ON WHAT IT MEANS. C3 showed that dropping these sequences retains 102%
of target variance, i.e. the filter costs essentially no signal -- but it
costs ~38% of the DATA, and the splits shrink accordingly. The resulting R2
is NOT comparable with the unfiltered runs: different n, different test set,
and a different target variance in the denominator. Compare filtered against
filtered only.

    python upstream_exon/filter_cryptic.py \
        --ag-results outputs/upstream_exon/fullctx_upstream_1m/ag_results.csv \
        --cryptic    outputs/upstream_exon/fullctx_upstream_1m/cryptic_full.csv \
        --out-dir    outputs/upstream_exon/fullctx_upstream_1m_clean
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

CRYPTIC_COL = "cryptic_donor_inslot_max"
JOIN_KEY = "row_id"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ag-results", type=Path, required=True,
                    help="the labelled library (row_id + logit_average + …)")
    ap.add_argument("--cryptic", type=Path, required=True,
                    help="cryptic scan covering EVERY row of --ag-results")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--also-usage", type=float, default=None,
                    help="additionally drop rows whose usage at the cryptic "
                         "argmax exceeds this (not used by default)")
    args = ap.parse_args()

    for f in (args.ag_results, args.cryptic):
        if not f.exists():
            sys.exit(f"FATAL: {f} not found")

    ag = pd.read_csv(args.ag_results)
    cr = pd.read_csv(args.cryptic)
    for name, d in (("ag_results", ag), ("cryptic", cr)):
        if JOIN_KEY not in d.columns:
            sys.exit(f"FATAL: {name} has no {JOIN_KEY!r} column")
    if CRYPTIC_COL not in cr.columns:
        sys.exit(f"FATAL: cryptic scan has no {CRYPTIC_COL!r}; got "
                 f"{[c for c in cr.columns if 'cryptic' in c][:6]}")

    # A PARTIAL scan would silently keep every unscanned row, which is the
    # exact failure this filter exists to prevent. Refuse it.
    missing = len(set(ag[JOIN_KEY]) - set(cr[JOIN_KEY]))
    if missing:
        sys.exit(f"FATAL: {missing:,} of {len(ag):,} rows have no cryptic "
                 f"scan. Run cryptic_fullctx.py over the WHOLE library "
                 f"(-n {len(ag)}) before filtering; a partial scan would "
                 f"pass unscanned rows through as if they were clean.")

    keep_col = cr.set_index(JOIN_KEY)[CRYPTIC_COL]
    strong = ag[JOIN_KEY].map(keep_col) > args.threshold
    reason = f"{CRYPTIC_COL} > {args.threshold}"

    if args.also_usage is not None:
        ucol = "cryptic_donor_inslot_usage_at_argmax"
        if ucol not in cr.columns:
            sys.exit(f"FATAL: --also-usage given but {ucol!r} missing")
        used = ag[JOIN_KEY].map(cr.set_index(JOIN_KEY)[ucol]) > args.also_usage
        strong = strong | used
        reason += f" OR {ucol} > {args.also_usage}"

    clean = ag[~strong].reset_index(drop=True)
    v_all = ag.logit_average.var(ddof=0)
    v_keep = clean.logit_average.var(ddof=0)

    print(f"n in           {len(ag):,}")
    print(f"dropped        {int(strong.sum()):,}  ({100*strong.mean():.2f}%)   [{reason}]")
    print(f"n out          {len(clean):,}")
    print(f"target var     {v_all:.6f} -> {v_keep:.6f}  "
          f"({100*v_keep/v_all:.1f}% retained)")
    print(f"target sd      {ag.logit_average.std(ddof=0):.4f} -> "
          f"{clean.logit_average.std(ddof=0):.4f}")

    if len(clean) < 0.25 * len(ag):
        sys.exit(f"FATAL: filter would keep only {100*len(clean)/len(ag):.1f}% "
                 f"of the library. That is far below the ~62% the 10k scan "
                 f"predicted -- check that --cryptic is the right scan.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dest = args.out_dir / "ag_results.csv"
    clean.to_csv(dest, index=False)
    (args.out_dir / "filter_provenance.json").write_text(json.dumps({
        "source": str(args.ag_results),
        "cryptic_scan": str(args.cryptic),
        "criterion": reason,
        "n_in": int(len(ag)), "n_dropped": int(strong.sum()),
        "n_out": int(len(clean)),
        "var_in": float(v_all), "var_out": float(v_keep),
        "var_retained_pct": float(100 * v_keep / v_all),
    }, indent=2) + "\n")
    print(f"\nwrote {dest}")
    print("next: export_fnbm_csv.py --from-share <that file> --center --standardize")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
