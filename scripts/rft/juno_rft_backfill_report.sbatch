#!/bin/bash
#SBATCH --job-name=rft_inkling_report
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=jobs/rft_inkling_report_%j.out
#
# Backfill activation, propagation, difficulty-bin, decisive-input, and call
# reports (scripts/rft/report_eval.py) for every completed round of an RFT run
# and mirror all round metrics, tables, and figures to Weights & Biases
# (scripts/rft/wandb_log.py). CPU only. Idempotent on reruns.
#
# Usage from repo root:
#   sbatch --dependency=afterany:<rft_job_id> scripts/rft/juno_rft_backfill_report.sbatch \
#       runs/rft_tml_d24_varloop_v5_retry atpg-inkling-v5-retry
set -euo pipefail

RUN_DIR="${1:?give the RFT run_dir}"
WANDB_PROJECT="${2:-atpg-inkling-v5-retry}"
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$REPO"

source /work/cxv200006/myenv-inkling/bin/activate
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export DATA_PREPROCESSING_ROOT="$(cd "$REPO/../data_preprocessing" && pwd)"
export FAULT_SIM_BACKEND=fast
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-$(basename "$RUN_DIR")}"

mkdir -p jobs

echo "job $SLURM_JOB_ID on $(hostname) at $(date -Iseconds)"
echo "run_dir=$RUN_DIR wandb_project=$WANDB_PROJECT wandb_group=$WANDB_RUN_GROUP"

REF="$RUN_DIR/eval/fixed_eval_manifest.json.reference.json"

# 1. Fixed-eval reports for every completed round in numeric order, populating
#    reports/<tag>/metrics.json and reports/figures/*.png so wandb_log.py logs
#    eval/<bin>/{pass_at_1,activation,propagation,...}.
if [ -f "$REF" ]; then
    mapfile -t ROUNDS < <(python - "$RUN_DIR" <<'PY'
import json, sys
from pathlib import Path
run_dir = Path(sys.argv[1])
state = json.loads((run_dir / "state.json").read_text()) if (run_dir / "state.json").exists() else {}
done = state.get("done", {})
results = state.get("results", {})
for n in sorted(map(int, results)):
    if (n == 0 or f"round_{n}/evaluate" in done) and (run_dir / f"round_{n}" / "eval_fixed" / "metrics.json").exists():
        print(n)
PY
)
    echo "fixed-eval rounds to report: ${ROUNDS[*]:-(none)}"
    for n in "${ROUNDS[@]}"; do
        tag="round_${n}"
        if [ -f "$RUN_DIR/reports/$tag/metrics.json" ]; then
            echo "[skip] reports/$tag/metrics.json already exists"
            continue
        fi
        echo "[report] $tag (eval_fixed)"
        python scripts/rft/report_eval.py \
            --run_dir "$RUN_DIR" \
            --tag "$tag" \
            --eval_dir "$RUN_DIR/$tag/eval_fixed" \
            --reference "$REF" \
            --no_history
    done
else
    echo "WARNING: $REF not found; skipping fixed-eval reports/"
fi

# 2. Validation (eval_val) and unhinted generation history reports into
#    reports_history/ (activation, propagation, difficulty bins, calls).
echo "[report] history_only (eval_val + gen)"
python scripts/rft/report_eval.py \
    --run_dir "$RUN_DIR" \
    --history_only

# 3. Mirror all round metrics, fixed-eval reports, history reports, completions,
#    and SFT curves to Weights & Biases (one-shot sync).
echo "[wandb] mirroring to project $WANDB_PROJECT"
python scripts/rft/wandb_log.py \
    --run_dir "$RUN_DIR" \
    --project "$WANDB_PROJECT" \
    --every 0

# 4. Print round-by-round detection summary and best checkpoint for GDPO handoff.
python - "$RUN_DIR" <<'PY'
import json, sys
from pathlib import Path
run_dir = Path(sys.argv[1])
state = json.loads((run_dir / "state.json").read_text())
results = state.get("results", {})
print("\n=== RFT ROUND SUMMARY ===")
print(f"{'round':>5}  {'val':>7}  {'comb':>7}  {'seq':>7}  {'fixed':>7}  adapter")
for k in sorted(results, key=int):
    r = results[k]
    by_k = r.get("val_by_kind") or {}
    fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "   n/a"
    print(f"{k:>5}  {fmt(r.get('val')):>7}  {fmt(by_k.get('combinational')):>7}  {fmt(by_k.get('sequential')):>7}  {fmt(r.get('fixed')):>7}  {r.get('adapter')}")
best_all = max(results, key=lambda k: (results[k].get("val", -1), results[k].get("fixed") or 0.0))
rft_only = {k: v for k, v in results.items() if int(k) > 0}
best_rft = max(rft_only, key=lambda k: (rft_only[k].get("val", -1), rft_only[k].get("fixed") or 0.0)) if rft_only else None
print(f"\nBest overall (incl. round 0): round {best_all} val={results[best_all].get('val')} adapter={results[best_all].get('adapter')}")
if best_rft is not None:
    print(f"Best RFT round (1..N):        round {best_rft} val={results[best_rft].get('val')} adapter={results[best_rft].get('adapter')}")
print(f"state.json finished={state.get('finished')} best={state.get('best', {}).get('round')}")
PY

echo "done at $(date -Iseconds)"
