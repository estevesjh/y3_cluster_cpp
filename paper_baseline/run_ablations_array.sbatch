#!/bin/bash -l
#SBATCH --account=des
#SBATCH --qos=shared
#SBATCH --constraint=cpu
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --time=12:00:00
#SBATCH --job-name=paper_base_abl
#SBATCH --output=/pscratch/sd/j/jesteves/y3_cluster_cpp/paper_baseline/logs/ablation_%A_%a.log
#SBATCH --error=/pscratch/sd/j/jesteves/y3_cluster_cpp/paper_baseline/logs/ablation_%A_%a.err

set -euo pipefail
set +u
source /pscratch/sd/j/jesteves/desy1_nc_cosmology/nersc/env_perlmutter.sh
set -u

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUBACORES=0

RUN_NAMES=(
  "paper_baseline_noRedShear"
  "paper_baseline_noPhotozDelta"
  "paper_baseline_noBoostCov"
  "paper_baseline_noCosmoRescale"
  "paper_baseline_legacyY1"
)

RUN_NAME="${RUN_NAMES[$SLURM_ARRAY_TASK_ID]}"
NR="${SLURM_NTASKS:-64}"
LOG_DIR="${Y3_CLUSTER_CPP_DIR}/paper_baseline/logs"
CHAIN_DIR="${Y3_CLUSTER_CPP_DIR}/chains/${RUN_NAME}"
mkdir -p "${LOG_DIR}" "${CHAIN_DIR}/clusters"

CHK="${LOG_DIR}/mpi_check_${SLURM_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID}.txt"
srun --mpi=pmi2 -n "${NR}" python -c "from mpi4py import MPI; c=MPI.COMM_WORLD; print(c.Get_rank(), c.Get_size())" > "${CHK}"
NSIZE=$(awk '{print $2}' "${CHK}" | sort -u)
NRANK=$(awk '{print $1}' "${CHK}" | sort -u | wc -l)
echo "MPI check [${RUN_NAME}]: distinct ranks=${NRANK}, reported sizes=${NSIZE}"
rm -f "${CHK}"
if [ "${NSIZE}" != "${NR}" ] || [ "${NRANK}" != "${NR}" ]; then
  echo "MPI BROKEN: aborting"
  exit 1
fi

RESUME_ARGS=()
if [ "${RESUME:-0}" = "1" ]; then
  RESUME_ARGS=(-p polychord.resume=T runtime.resume=T)
fi

cd "${CHAIN_DIR}"
echo "=== [Task ${SLURM_ARRAY_TASK_ID}] ${RUN_NAME} on $(hostname) at $(date) ==="
srun --mpi=pmi2 -n "${NR}" cosmosis --mpi "${Y3_CLUSTER_CPP_DIR}/paper_baseline/ablations/${RUN_NAME}.ini" "${RESUME_ARGS[@]}"
echo "=== [Task ${SLURM_ARRAY_TASK_ID}] DONE ${RUN_NAME} at $(date) ==="
