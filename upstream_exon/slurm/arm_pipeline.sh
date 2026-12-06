#!/bin/bash
# Print (or submit) the full SLURM chain for one middle-exon arm.
#
# An "arm" is the upstream B1 library rebuilt around a different fixed middle
# exon. Because every AlphaGenome label depends on the middle exon, a new arm
# is a complete relabelling run -- the training at the end is the cheap part.
#
#   build -> score (AlphaGenome) -> cryptic scan -> filter -> export -> train
#
# Usage:
#     bash upstream_exon/slurm/arm_pipeline.sh <arm_name> <exon_id> [--go]
#
#     bash upstream_exon/slurm/arm_pipeline.sh med70 syn_a5.0_01804
#     bash upstream_exon/slurm/arm_pipeline.sh med70 syn_a5.0_01804 --go
#
# For an arm whose library already exists under another name, pass DSDIR:
#
#     DSDIR=outputs/upstream_exon/fullctx_upstream_1m \
#         bash upstream_exon/slurm/arm_pipeline.sh high70 syn_a5.0_00482 \
#         --from=cryptic
#
# Without --go it PRINTS the commands and submits nothing. With --go it
# submits them, wiring each step's --dependency to the previous job id.
#
# For the arm that already exists (high_70 = syn_a5.0_00482, 1M rows already
# labelled), skip straight to the cryptic step: pass --from=cryptic.

set -euo pipefail

ARM=${1:?usage: arm_pipeline.sh <arm_name> <exon_id> [--go] [--from=STEP]}
EXON=${2:?missing exon id}
shift 2

GO=0
FROM=build
for a in "$@"; do
    case "$a" in
        --go) GO=1 ;;
        --from=*) FROM="${a#--from=}" ;;
        *) echo "unknown option $a" >&2; exit 1 ;;
    esac
done

REPO=${REPO:-/scratch/yl12316/Opensplice-PNAS-data-analysis}
AGPY=${AGPY:-/scratch/yl12316/envs/alphagenome/bin/python}
N=${N:-1000000}
# An arm's library directory defaults to its own name, but an EXISTING arm
# keeps whatever directory it was built in. high70 is already labelled as
# outputs/upstream_exon/fullctx_upstream_1m, so pass that in rather than
# symlinking a second name onto it -- the provenance then says plainly which
# directory the scan read.
DSDIR=${DSDIR:-outputs/upstream_exon/fullctx_${ARM}}
CLEANDIR="${DSDIR}_clean"
RUN_NAME="fnbm_o1_b1_${ARM}_c5f128"

# The winning config from the v4 sweep. Same knobs for every arm, so a
# difference between arms is the exon and not the hyperparameters.
SWEEP_ENV="CONV_L2=1e-5 FILTERS=128"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
run() {
    local desc="$1"; shift
    echo "  $*"
    if [[ "$GO" == "1" ]]; then
        local out; out=$("$@")
        echo "    -> $out"
        JOBID=$(grep -oE '[0-9]+' <<<"$out" | tail -1)
        DEP=(--dependency=afterok:"$JOBID")
    fi
}

DEP=()
cd "$REPO"

say "ARM $ARM   middle exon $EXON   n=$N"
echo "library dir : $DSDIR"
if [[ "$FROM" != "build" && ! -d "$DSDIR" ]]; then
    echo
    echo "FATAL: $DSDIR does not exist, and --from=$FROM skips the build." >&2
    echo "       An already-labelled arm lives in its own directory; pass it:" >&2
    echo "         DSDIR=outputs/upstream_exon/fullctx_upstream_1m \\" >&2
    echo "             bash \$0 $ARM $EXON --from=$FROM" >&2
    exit 1
fi
echo "clean dir   : $CLEANDIR"
echo "run name    : $RUN_NAME   ($SWEEP_ENV)"
[[ "$GO" == "1" ]] || echo $'\n(dry run -- nothing is submitted; add --go to submit)'

order="build score cryptic filter train"
started=0
for step in $order; do
    [[ "$step" == "$FROM" ]] && started=1
    [[ "$started" == "1" ]] || continue
    case "$step" in

    build)
        say "1. build the library  (login node, minutes, no GPU)"
        echo "  $AGPY upstream_exon/build_fullctx_library.py \\"
        echo "      --library upstream --middle-exon $EXON --out-dir $DSDIR"
        if [[ "$GO" == "1" ]]; then
            "$AGPY" upstream_exon/build_fullctx_library.py \
                --library upstream --middle-exon "$EXON" --out-dir "$DSDIR"
        fi ;;

    score)
        say "2. AlphaGenome labelling  (~14 h GPU; resumable, chained %1)"
        run score sbatch "${DEP[@]+"${DEP[@]}"}" --array=0-11%1 \
            --export=ALL,LIBRARY=upstream,DSDIR="$DSDIR",N_TOTAL="$N" \
            upstream_exon/slurm/score_fullctx.sbatch ;;

    cryptic)
        say "3. cryptic scan over EVERY row  (filter needs all rows, not 10k)"
        # cryptic_fullctx.sbatch is capped at --time=02:00:00 and has no
        # self-chaining of its own, but it IS resumable: it reads the output
        # CSV for row_ids already scanned and flushes on SIGUSR1 before the
        # wall. A %1 array therefore chains it exactly the way
        # score_fullctx.sbatch chains itself -- each task resumes where the
        # wall stopped the last. 1M rows needs ~14 h, so 8 x 2 h with one
        # spare; tasks after the scan completes exit in seconds.
        run cryptic sbatch "${DEP[@]+"${DEP[@]}"}" --array=0-7%1 \
            --export=ALL,LIBRARY=upstream,N="$N" \
            upstream_exon/slurm/cryptic_fullctx.sbatch \
            --data-dir "$DSDIR" --out "$DSDIR/cryptic_full.csv" ;;

    filter)
        say "4. drop cryptic-donor sequences, then export FNBM splits"
        echo "  $AGPY upstream_exon/filter_cryptic.py \\"
        echo "      --ag-results $DSDIR/ag_results.csv \\"
        echo "      --cryptic    $DSDIR/cryptic_full.csv \\"
        echo "      --out-dir    $CLEANDIR"
        echo "  $AGPY upstream_exon/export_fnbm_csv.py \\"
        echo "      --from-share $CLEANDIR/ag_results.csv \\"
        echo "      --out-dir /scratch/yl12316/data/fnbm_${ARM}_clean \\"
        echo "      --sequence-column b1 --target-column logit_average \\"
        echo "      --center --standardize"
        if [[ "$GO" == "1" ]]; then
            echo "    (run these two by hand once step 3 finishes -- they are"
            echo "     fast, and the filter should be eyeballed before export)"
        fi ;;

    train)
        say "5. train at the v4 winning config"
        echo "  $SWEEP_ENV LIBRARY=upstream RUN_NAME=$RUN_NAME \\"
        echo "      DATA_DIR=/scratch/yl12316/data/fnbm_${ARM}_clean \\"
        echo "      sbatch upstream_exon/slurm/train_fnbm_v4.sbatch" ;;
    esac
done

say "reminder"
cat <<'TXT'
  * R2 from these runs is NOT comparable with the 0.3934 already in the
    report: different n, different test split, different target variance in
    the denominator. Compare filtered arms against each other only.
  * Run every arm through the SAME filter and the SAME config, or the arm
    difference is confounded with the preprocessing.
TXT
