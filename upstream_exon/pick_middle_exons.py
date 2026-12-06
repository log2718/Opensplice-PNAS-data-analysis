#!/usr/bin/env python
"""Score candidate middle exons with the ORIGINAL PNAS model and pick the arms.

Why this exists: the v4 upstream library was built around one middle exon,
``syn_a5.0_00482``, which sits high on the PNAS inclusion scale. To ask how
the B1 effect depends on the exon it is acting on, we need a second exon at
roughly PSI 50 -- and, since Arush's generated sequences are 119 nt against
our 70, a third arm that separates exon LENGTH from exon STRENGTH:

    arm           exon                       length   PSI
    high_70       syn_a5.0_00482 (current)    70      high
    med_70        chosen from our syn set     70      ~0.50
    med_119       chosen from 20261027 csv   119      ~0.50

med_70 vs med_119 is PSI-matched and length-mismatched, so the length effect
is readable; high_70 vs med_70 is length-matched and PSI-mismatched, so the
strength effect is readable.

The 20261027 CSV has NO PSI column -- its ``inclusion_*`` fields are
SR/hnRNP motif scores, not predictions -- so PSI is computed here rather
than read.

PSI is the PNAS model's own output probability: sigmoid(tuner(energy)), with
the model's fixed flanks added by utils.add_flanking. Needs RNAfold on PATH
(ViennaRNA) because the model takes structure and wobble channels.

    python upstream_exon/pick_middle_exons.py \
        --arush-csv "20261027_length=119_generated_seqs_cleaned (1).csv" \
        --out outputs/upstream_exon/middle_exon_candidates.csv
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis_script"))

from PNAS_model.model import PNASModel          # noqa: E402
from PNAS_model.utils import create_input_data  # noqa: E402

WEIGHTS = ROOT / "PNAS_model" / "model_weights.pt"
#: the exon the v4 libraries were built around
CURRENT_EXON_ID = "syn_a5.0_00482"


def pnas_psi(seqs: list[str], batch: int = 64,
             device: str | None = None) -> np.ndarray:
    """Predicted inclusion probability for each UNFLANKED exon sequence."""
    if shutil.which("RNAfold") is None:
        sys.exit("FATAL: RNAfold not on PATH. The PNAS model takes structure "
                 "and wobble channels, so ViennaRNA is required; there is no "
                 "sequence-only shortcut that gives the same number.")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = PNASModel()
    model.load_state_dict(torch.load(WEIGHTS, map_location=dev))
    model.to(dev).eval()

    # The model is hardwired to ONE exon length: position_bias_skip is
    # (20, 85), and with the 10-nt flanks that is exactly a 70-nt exon. A
    # 119-mer gives a conv output of 134 and dies with a shape mismatch.
    # Lengths it cannot take come back NaN rather than crashing the run.
    lens = np.array([len(s) for s in seqs])
    psi = np.full(len(seqs), np.nan)
    for L in sorted(set(lens.tolist())):
        idx = np.flatnonzero(lens == L)
        sub = [seqs[i] for i in idx]
        try:
            seq_oh, struct_oh, wob = create_input_data(sub)
            got = []
            with torch.no_grad():
                for i in range(0, len(sub), batch):
                    sl = slice(i, i + batch)
                    t = [torch.as_tensor(a[sl], dtype=torch.float32, device=dev)
                         for a in (seq_oh, struct_oh, wob)]
                    got.append(model(*t).detach().cpu().numpy().ravel())
            psi[idx] = np.concatenate(got)
            print(f"  length {L:3d}: scored {len(sub):,}")
        except RuntimeError as exc:
            print(f"  length {L:3d}: NOT SUPPORTED by the PNAS model "
                  f"({len(sub):,} sequences left unscored)\n"
                  f"             {type(exc).__name__}: {str(exc)[:110]}",
                  file=sys.stderr)
    ok = ~np.isnan(psi)
    if ok.any() and (psi[ok].min() < 0.0 or psi[ok].max() > 1.0):
        sys.exit(f"FATAL: model returned values outside [0,1] "
                 f"({psi[ok].min():.3f}..{psi[ok].max():.3f}) -- that is a "
                 f"logit, not a probability.")
    return psi


def our_syn_exons(full: bool = False) -> pd.DataFrame:
    """The 70-nt synthetic exons, either the 7 pilot ones or all 10,000."""
    import synthetic_context_lib as L
    lib = L.generate_synthetic_library()
    from upstream_exon.b1_lib import EXON_IDS, EXON_CLASS
    if full:
        out = lib.copy()
        out["exon_class"] = out.sequence_id.map(EXON_CLASS).fillna("library")
        return out.rename(columns={"synthetic_70mer": "exon_seq"})[
            ["sequence_id", "exon_seq", "exon_class"]]
    sub = lib[lib.sequence_id.isin(EXON_IDS)].copy()
    if len(sub) != len(EXON_IDS):
        missing = set(EXON_IDS) - set(sub.sequence_id)
        sys.exit(f"FATAL: synthetic library is missing {missing} -- the "
                 f"generator seed or N_PER_ALPHA has changed, and the exon "
                 f"ids in b1_lib no longer address the same sequences.")
    sub["exon_class"] = sub.sequence_id.map(EXON_CLASS)
    return sub.rename(columns={"synthetic_70mer": "exon_seq"})[
        ["sequence_id", "exon_seq", "exon_class"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arush-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "outputs" / "upstream_exon" /
                            "middle_exon_candidates.csv")
    ap.add_argument("--target-psi", type=float, default=0.50)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--scan-syn-library", action="store_true",
                    help="score the WHOLE 10,000-exon synthetic library, not "
                         "just the 7 pilot exons. Those 7 were picked for a "
                         "plateau study and span only PSI 0.64-0.99, so none "
                         "is near 0.50; the full library does contain "
                         "mid-PSI exons.")
    args = ap.parse_args()

    # ---- our 70-nt set ---------------------------------------------------
    ours = our_syn_exons(full=args.scan_syn_library)
    ours["source"] = "syn70"
    print(f"our synthetic exons: {len(ours):,}"
          f"{' (FULL library)' if args.scan_syn_library else ' (7 pilot exons)'}")

    # ---- Arush's 119-nt set ---------------------------------------------
    if not args.arush_csv.exists():
        sys.exit(f"FATAL: {args.arush_csv} not found")
    a = pd.read_csv(args.arush_csv)
    if "generated_sequence" not in a.columns:
        sys.exit(f"FATAL: no 'generated_sequence' column; got {list(a.columns)[:8]}…")
    a = a.drop_duplicates("generated_sequence").reset_index(drop=True)
    arush = pd.DataFrame({
        "sequence_id": [f"arush_{i:05d}" for i in range(len(a))],
        "exon_seq": a.generated_sequence.str.upper(),
        "exon_class": "generated",
        "source": "arush119",
    })
    bad = arush.exon_seq.str.contains("[^ACGT]")
    if bad.any():
        print(f"  dropping {int(bad.sum())} sequences with non-ACGT characters")
        arush = arush[~bad].reset_index(drop=True)
    print(f"arush generated exons: {len(arush)}  "
          f"(lengths {sorted(arush.exon_seq.str.len().unique())})")

    cand = pd.concat([ours, arush], ignore_index=True)
    cand["length"] = cand.exon_seq.str.len()

    print(f"\nscoring {len(cand):,} exons with the PNAS model…")
    cand["pnas_psi"] = pnas_psi(cand.exon_seq.tolist(), args.batch, args.device)
    cand["psi_dist"] = (cand.pnas_psi - args.target_psi).abs()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cand.sort_values("psi_dist").to_csv(args.out, index=False)
    print(f"wrote {args.out}")

    # ---- the three arms --------------------------------------------------
    cur = cand[cand.sequence_id == CURRENT_EXON_ID]
    if cur.empty:
        sys.exit(f"FATAL: {CURRENT_EXON_ID} not among the candidates")
    cur = cur.iloc[0]

    def nearest(df):
        d = df.dropna(subset=["pnas_psi"])
        return None if d.empty else d.nsmallest(1, "psi_dist").iloc[0]

    med70 = nearest(cand[(cand.source == "syn70") &
                         (cand.sequence_id != CURRENT_EXON_ID)])
    med119 = nearest(cand[cand.source == "arush119"])

    arms = {"high_70": {"id": cur.sequence_id, "psi": float(cur.pnas_psi),
                        "length": int(cur.length), "seq": cur.exon_seq}}
    if med70 is not None:
        arms["med_70"] = {"id": med70.sequence_id, "psi": float(med70.pnas_psi),
                          "length": int(med70.length), "seq": med70.exon_seq}
    if med119 is not None:
        arms["med_119"] = {"id": med119.sequence_id,
                           "psi": float(med119.pnas_psi),
                           "length": int(med119.length), "seq": med119.exon_seq}
    else:
        print("\nNOTE: no med_119 arm -- the PNAS model could not score any "
              "119-nt sequence, so none can be selected on PSI. Selecting one "
              "on a DIFFERENT scale (e.g. AlphaGenome) would not be the "
              "PSI-matched comparison the length contrast needs.",
              file=sys.stderr)

    print("\n=== selected arms ===")
    for k, v in arms.items():
        print(f"  {k:8s}  {v['id']:16s}  len {v['length']:3d}  "
              f"PNAS PSI {v['psi']:.4f}")
    s70 = cand[(cand.source == "syn70")].dropna(subset=["pnas_psi"])
    if len(s70) <= 20:
        print("\n=== all 70-nt candidates, by PSI ===")
        for _, r in s70.sort_values("pnas_psi", ascending=False).iterrows():
            mark = "  <- current" if r.sequence_id == CURRENT_EXON_ID else ""
            print(f"  {r.sequence_id:16s} {r.exon_class:14s} "
                  f"PSI {r.pnas_psi:.4f}{mark}")
    else:
        q = s70.pnas_psi.quantile([0, .05, .25, .5, .75, .95, 1]).round(4)
        print(f"\n=== 70-nt library PSI distribution (n={len(s70):,}) ===")
        print("  " + "  ".join(f"p{int(k*100)}={v}" for k, v in q.items()))
        near = s70[(s70.pnas_psi - args.target_psi).abs() < 0.02]
        print(f"  within 0.02 of {args.target_psi}: {len(near):,} exons")
        print("\n  closest 10:")
        for _, r in s70.nsmallest(10, "psi_dist").iterrows():
            print(f"    {r.sequence_id:18s} PSI {r.pnas_psi:.4f}")

    # The whole design rests on these two contrasts actually being clean.
    dpsi = (abs(arms["med_70"]["psi"] - arms["med_119"]["psi"])
            if "med_70" in arms and "med_119" in arms else 0.0)
    if dpsi > 0.10:
        print(f"\nWARNING: med_70 and med_119 differ by {dpsi:.3f} in PSI. The "
              f"length contrast is only interpretable if they are matched; "
              f"consider widening the arush pool or relaxing --target-psi.",
              file=sys.stderr)
    if "med_70" in arms and \
            abs(arms["high_70"]["psi"] - arms["med_70"]["psi"]) < 0.20:
        print("\nWARNING: high_70 and med_70 are close in PSI -- the strength "
              "contrast will be weak.", file=sys.stderr)

    dest = args.out.with_name("middle_exon_arms.json")
    dest.write_text(json.dumps(arms, indent=2) + "\n")
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
