#SBATCH --job-name=astra_cpp_cubic_sub
#SBATCH --account=desi
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=02:00:00
#SBATCH --mem=0
#SBATCH --array=1-3
#SBATCH --output=/pscratch/sd/v/vtorresg/astra-cpp-runs/slurm/%x_%A_%a.out
#SBATCH --chdir=/global/homes/v/vtorresg/astra-cpp

set -euo pipefail

source ${VENV:-/pscratch/sd/v/vtorresg/venvs/triang}/bin/activate
export PYTHONPATH=$PWD/python${PYTHONPATH:+:$PYTHONPATH}

SAMPLE=${SAMPLE:-${SLURM_ARRAY_TASK_ID:?set SAMPLE=1, 2 or 3 outside a job array}}
N_ITER=${N_ITER:-20}
FIRST_ITER=${FIRST_ITER:-0}
THREADS=${THREADS:-128}
SUBSAMPLE_DIR=${SUBSAMPLE_DIR:-/global/cfs/cdirs/desi/users/vtorresg/astra-mocks-kp/data/cubicbox/subsamples}
OUT=${OUT:-/pscratch/sd/v/vtorresg/astra-cpp-runs}
BOX=$SUBSAMPLE_DIR/BGS_box_ph000_${SAMPLE}.fits
# srun inside an allocation; plain python when testing outside slurm
RUN=(); [[ -n ${SLURM_JOB_ID:-} ]] && RUN=(srun --cpu-bind=none)

[[ -f $BOX ]] || { echo "missing $BOX" >&2; exit 1; }
say() { echo "$(date +%H:%M:%S) [sample $SAMPLE] $*"; }

python -m astra_cpp info
say "$BOX | iterations $FIRST_ITER..$(( FIRST_ITER + N_ITER - 1 )) | $THREADS threads | output $OUT"
status=0
for it in $(seq "$FIRST_ITER" $(( FIRST_ITER + N_ITER - 1 ))); do
  t0=$SECONDS
  if "${RUN[@]}" python -m astra_cpp cubic \
      --box-file "$BOX" \
      --iteration "$it" \
      --threads "$THREADS" \
      --output-dir "$OUT" \
      --no-aggregate \
      "$@"; then
    say "ok   iter $it ($(( SECONDS - t0 )) s)"
  else
    say "FAIL iter $it ($(( SECONDS - t0 )) s)"
    status=1
  fi
done

RUN_DIR=$(python - "$BOX" "$OUT" "$@" <<'EOF'
import sys
from pathlib import Path
from astra_cpp.config import CubicConfig
box, out, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
side = float(extra[extra.index('--subbox') + 1]) if '--subbox' in extra else None
print(CubicConfig(box_file=Path(box), output_dir=Path(out), subbox=side).run_dir)
EOF
)
say "aggregate $RUN_DIR"
python -m astra_cpp aggregate "$RUN_DIR" --threads "$THREADS"
say "done (status $status)"
exit $status
