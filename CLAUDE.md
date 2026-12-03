# Opensplice — upstream-exon sequence effects on AlphaGenome splice predictions

## The question

Does the **body sequence of the upstream exon** change how strongly a *fixed*
downstream exon is spliced?

The upstream exon body (block **B1**, 113 nt) sits ~130 nt upstream of the
middle exon's acceptor and is not part of the exon being measured. If
permuting it moves the readout, that is the interesting result. Permuting the
**middle exon body** (70 nt, between the two sites being read) is the positive
control — sequence there *should* move the readout, and if it does not move it
at least as much as B1 does, the upstream result is an artifact.

Everything is *in silico*: AlphaGenome is the measurement instrument, and a
small interpretable model (Arush's factorized neural bilinear model, FNBM) is
then fit to its outputs to find out which motifs carry the effect.

## The construct

The real plasmid `ExonSkip7_Lib2_text.txt`, **8,612 nt**, centre-padded with
`N` to 16,384 (`left_pad = 3886`) because 8,612 is not an accepted AlphaGenome
input length. The RNA is circular; the cut point in the text file is taken as
given.

Geometry is derived at import by locating the repo's PNAS blocks inside the
context and then **asserted against recorded constants**, so a changed context
file fails immediately instead of silently scoring the wrong positions.

| feature | 0-based span in the 8,612-nt context | padded coord |
|---|---|---|
| B1 — upstream exon body (113 nt) | `[5885, 5998)` | |
| middle exon body (70 nt, the `N` run) | `[6131, 6201)` | |
| middle exon with `GTT`/`CAG` | `[6128, 6204)` | |
| **acceptor** | `6128` | `10014` |
| **donor** | `6203` | `10089` |
| library barcode (20 nt, left as `N`) | `[7195, 7215)` | |

Two quirks: there is **one extra `T` at context position 6408** relative to the
repo's reconstructed 1,309-nt cassette (the context file is ground truth; the
cassette is never rebuilt from blocks here), and the **barcode stays `N`**
because it is a per-clone tag that is unknown for any given library member.

The middle exon is **exon 2**, not exon 3. Some older slides say exon 3; they
are wrong.

## The target — `logit_average`, and nothing else

```python
logit_average = logit((usage_acceptor + usage_donor) / 2)   # eps = 1e-7
```
Defined in `upstream_exon/fullctx_lib.py`. Average on the **probability**
scale, take the logit **once**, at the end.

The retired metric is `AG_mean_logit = (logit(acc) + logit(don)) / 2`. These
are not interchangeable — logit is concave below 0.5 and convex above, so by
Jensen they disagree whenever acceptor and donor differ, most in the tails
(on `(0.9, 0.5)`: 1.0986 vs 0.8473). **Never pool, compare, or share an axis
between the two.**

## Naming: don't say "v3" and "v4"

Those labels hide that **three things** changed at once. Use the descriptive
names:

| | **cassette / motif-strength** (was v3) | **plasmid / usage** (was v4) |
|---|---|---|
| input | 1,309-nt cassette rebuilt from blocks | full 8,612-nt plasmid |
| output head | `OutputType.SPLICE_SITES` | `OutputType.SPLICE_SITE_USAGE` |
| target | `AG_mean_logit` | `logit_average` |

The two heads answer different questions. `SPLICE_SITES` is 5 generic 1-bp
classes (donor+ 0, acceptor+ 1, donor− 2, acceptor− 3, none 4) saying a
position *looks* like a splice site. `SPLICE_SITE_USAGE` is 734 cell-type
tracks saying what fraction of transcripts actually *use* it — which is what
the PNAS assay measures. Current work scores **track 71** = `CL:0002518`,
**plus strand** (its minus twin is 438; the head is laid out as 367 plus then
367 minus). Score the plus track — the construct is read 5′→3′.

Because all three axes moved together, the drop from R² 0.709
(cassette/motif-strength) to 0.393 (plasmid/usage) is **not attributable to any
one of them**. A relabeling run holding context fixed and swapping only the
head would separate them; it has been proposed, not built.

## The two libraries

Both are **exact-composition**: every sequence is a permutation of one fixed
multiset, so composition cannot vary and any response variation is
attributable to nucleotide **order**.

| | `upstream` | `middle` |
|---|---|---|
| varies | B1, 113 nt | middle exon body, 70 nt |
| composition | 29 A, 28 C, 28 G, 28 T | 18 A, 18 T, 17 C, 17 G |
| held fixed | middle exon = `syn_a5.0_00482` | B1 = native PNAS |
| n | 1,000,000 | 500,000 |
| train/val/test | 800,000 / 40,000 / 160,000 | 400,000 / 20,000 / 80,000 |
| seed / split seed | 20261115 / 20261116 | 20261117 / 20261118 |
| output dir | `outputs/upstream_exon/fullctx_upstream_1m/` | `outputs/upstream_exon/fullctx_middle_500k/` |

**All permutation arms use even base composition.** Never
composition-match a library to its native reference — that reintroduces the
confound the design exists to remove.

Why those compositions: 113 is not divisible by 4, so A takes the extra copy,
leaving G = C = 28 so GC content is one number with no G/C asymmetry. 70 leaves
a remainder of 2, given to A and T, so G = C = 17 **and** A = T = 18 — GC and
purine/pyrimidine axes balanced at once.

## Established results

Target scale differs enormously between libraries, which drives everything
else:

| | upstream | middle |
|---|---|---|
| `logit_average` sd | 0.0452 | 2.9313 |
| `usage_acceptor` range | 0.9935–0.9972 | 0.0003–0.9977 |

**R² is not comparable across libraries.** `R² = 1 − MSE/var` is scale-invariant
(it survives standardization) but each library's denominator is its own
variance. Middle's absolute error is 33× larger than upstream's with more than
double the R².

FNBM test results (`logit_average`, standardized units):

| run | conv_l2 | filters | MSE | R² | r | dead |
|---|---|---|---|---|---|---|
| `fnbm_o1_b1_v4` | 1e-4 | 64 | 0.6297 | +0.3647 | 0.6040 | 15/64 |
| `…_c5` | 1e-5 | 64 | — | +0.3770 | 0.6142 | 5/64 |
| `…_f128` | 1e-4 | 128 | — | +0.3881 | 0.6230 | 39/128 |
| **`…_c5f128`** | **1e-5** | **128** | 0.6013 | **+0.3934** | 0.6272 | **6/128** |
| `fnbm_o1_syn70_v4` (middle) | 1e-4 | 64 | 0.1680 | +0.8326 | 0.9125 | 10/64 |

Seed spread is 0.0014 (`_s1` = +0.3633), so the +0.029 sweep gain is ~20× seed
noise — but only ~1/10 of the 0.709 → 0.393 drop. Both models **underfit**
(validation loss below train loss).

Three findings worth not re-deriving:

1. **Motif/usage dissociation.** 38.1% (upstream) and 35.8% (middle) of
   permuted sequences contain a cryptic donor motif scoring > 0.5 on the
   `splice_sites` head, at near-identical rates — but usage > 0.05 follows in
   only 2.2% vs 13.1%. A strong motif does not imply usage. Removing the 38%
   would cut a third of the library to fix something that barely perturbs the
   label (variance retained 102.4% / 114.2% after removal).
2. **Junction PSI is unusable for upstream.** Median 1.0000, p05 0.9986 — no
   dynamic range — and what little it has correlates with the *wrong* sign
   (r = −0.365). For middle it is excellent (r = +0.911).
3. **Upstream `motif_16` = `GUAAGU`**, the canonical 5′ donor consensus: rank
   **1 of 21** by `effect` (11× the next) and rank **21 of 21** by
   `realized_effect`. The model's strongest learned filter contributes least
   to predicted usage on real sequences — the same dissociation, visible
   inside the model's own parameters.

`realized_effect` = `z1_per_cluster.mean(axis=0)`, the cluster's first-order
contribution averaged over real sequences. `realized_effect_abs` is the mean
*magnitude* (deliberately not the magnitude of the mean) and is **not** in
`cluster_effects.csv` — it lives in `dedup_arrays.npz`.

## HPC — NYU Torch

### Accounts and partitions

- **`torch_pr_352_courant` is the default** for everything.
- `torch_pr_36_mren` is a **one-off** (2026-11-25) on exactly two scripts, to
  get the chain scheduled. It is not the new default, and the comment at the
  top of those scripts says so.
- A **queued job keeps its submit-time account and a copy of its script** —
  editing the sbatch after submission changes nothing about what runs.
- Use **generic `--gres=gpu:1`**, never `gpu:l40s:1`. A typed gres is rejected
  outright ("GPU job setup is not valid") on any partition lacking that model,
  which blocks `b200_mren`, `b200_courant` and `l40s_public` from sharing one
  script. Nothing here needs an L40S specifically.
  *(Nine older `upstream_exon/slurm/*.sbatch` still use the typed form; left
  alone deliberately — don't sweep the directory.)*

### Interpreters

Bare `python` has no numpy. Always use a full env path; never `conda activate`:

| purpose | path |
|---|---|
| AlphaGenome scoring | `/scratch/yl12316/envs/alphagenome/bin/python` |
| FNBM training | `/scratch/yl12316/envs/fnbm/bin/python` |

Run long interactive work in **tmux**.

### Paths on Torch

```
/scratch/yl12316/Opensplice-PNAS-data-analysis    this repo
/scratch/yl12316/factorized-model-iterations      Arush's FNBM repo (READ-ONLY)
/scratch/yl12316/results/upstream-exon-fnbm       training run dirs
/scratch/yl12316/data/fnbm_{upstream_1m,middle_500k}   exported CSV splits
/scratch/yl12316/models/alphagenome/model_all_folds.safetensors   (921 MB)
/scratch/yl12316/models/alphagenome/track_metadata_human.parquet
```

### Local AlphaGenome

`alphagenome-pytorch` 0.3.1 with local weights — this removes the API quota as
a design constraint (~20.5 pred/s on a B200 at 131,072 nt, so 1.5M predictions
is about a day rather than the 8.5–11.5 days the API would need).

- API surface differs from the gRPC client:
  `AlphaGenome.from_pretrained(path, device=...)` then
  `model.predict(onehot, organism_index=0, named_outputs=...)`.
- **Always pass `heads=("splice_site_usage",)`.** Without it every call also
  builds `splice_junctions.pred_counts` at (B,512,512,734) float32 =
  **779 MB per sequence**, which is the memory ceiling, for output we discard.
- There is **no `ontology_terms` argument** — the head returns all 734 tracks;
  index into it.
- The env has **no `dotenv`**, so nothing on the local path may import
  `analysis_script/alphagenome_local_prediction_pipeline_minigene.py`.
  `fullctx_lib` carries its own `clean_seq` / `center_pad` for this reason.
- `TrackMetadataCatalog.load_builtin()` raises — the wheel omits the data
  files. Use `from_file()` with the committed parquet.
- **Unverified:** whether local predictions match the official API on our
  constructs. A concordance check (~300 sequences) is still outstanding.

The gRPC client in `alphagenome/src` is **client code only**; its credentials
live in a dotenv file that is not committed.

### sbatch conventions in this repo

Scripts are written to be **resumable and idempotent** — a completion marker
(`test_metrics.csv`, `export_meta.json`, an existing output CSV) makes a
rerun exit in seconds. They `set -euo pipefail`, preflight every input path,
and fail in seconds rather than after hours. Arush's training loop has **no
SIGUSR1 handler** and is SIGKILLed at the wall, so set `CKPT_EVERY=1` on short
`--time` allocations.

Serialize arrays with `%1` where they contend for the same GPU.

### Unit conventions when exporting for FNBM

`export_fnbm_csv.py --center --standardize` stores
`y_std = (y_logit − center_shift) / target_scale`. Both constants are in that
export's `export_meta.json`. The older `make_fnbm_predictions_csv.py` handles
**only** the shift (the cassette-era export used `--center` alone) — using it
on a centred *and* standardized export silently leaves axes in units of
training-set SD. Use `make_fnbm_predictions_csv_v4.py`, which reads both
constants from `export_meta.json`.

Neither `train.py` nor `score_fnbm_run.py` writes per-sequence predictions —
only aggregate `test_metrics.csv`. Use
`upstream_exon/slurm/infer_fnbm_v4.sbatch`. `infer.py` one-hots the whole
split in one allocation and gets **OOM-killed on a login node**; it needs a
real memory allocation.

## Working rules

These are standing instructions from the user, not suggestions:

- **Never submit SLURM jobs, make AlphaGenome API calls, commit, or push
  automatically.** Give commands in execution order; the user runs them.
- **Keep Arush's repository unchanged.** Don't retrain anything in it.
- **Keep existing artifacts unchanged.** New work gets new, independently
  resumable scripts.
- **Scope discipline:** don't sweep a change across a directory unasked, even
  when the other files have the same flaw.
- Verify before asserting. Diagnostics here are cheap and the failure modes
  are silent — an unrecognized env var produces three identical runs with no
  error, and a missing plotting dep makes `hooks.py` skip interpretation
  silently while still reporting a valid R².

## Figures

`upstream_exon/make_report_figs_v4.py` builds the whole report deck offline
from committed files — no cluster access, no API calls. Palette: blue
`#2a78d6` = upstream, orange `#eb6834` = middle, consistently across every
panel. Density panels use a single-hue blue sequential ramp with log counts.

## Open items

- Concordance check: local AlphaGenome vs the official API (~300 sequences).
- The head-vs-context relabeling run that would decompose the 0.709 → 0.393
  drop.
- Tomtom / CISBP-RNA check before naming any non-`GUAAGU` motif in print.
- `PNAS_EXON3` boundary constant is 1 nt off its AG motif (7053 vs 7054).
- B6 intronic mirror control.
