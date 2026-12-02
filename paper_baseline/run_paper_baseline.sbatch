#!/bin/bash -l
#SBATCH --account=des
#SBATCH --qos=shared
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --time=12:00:00
#SBATCH --job-name=paper_baseline
#SBATCH --output=/pscratch/sd/j/jesteves/y3_cluster_cpp/paper_baseline/logs/paper_baseline_%j.log
#SBATCH --error=/pscratch/sd/j/jesteves/y3_cluster_cpp/paper_baseline/logs/paper_baseline_%j.err

set -euo pipefail
set +u
source /pscratch/sd/j/jesteves/desy1_nc_cosmology/nersc/env_perlmutter.sh
set -u

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUBACORES=0

NR="${SLURM_NTASKS:-64}"
LOG_DIR="${Y3_CLUSTER_CPP_DIR}/paper_baseline/logs"
CHAIN_DIR="${Y3_CLUSTER_CPP_DIR}/chains/paper_baseline"
mkdir -p "${LOG_DIR}" "${CHAIN_DIR}/clusters"

CHK="${LOG_DIR}/mpi_check_${SLURM_JOB_ID:-manual}.txt"
srun --mpi=pmi2 -n "${NR}" python -c "from mpi4py import MPI; c=MPI.COMM_WORLD; print(c.Get_rank(), c.Get_size())" > "${CHK}"
NSIZE=$(awk '{print $2}' "${CHK}" | sort -u)
NRANK=$(awk '{print $1}' "${CHK}" | sort -u | wc -l)
echo "MPI check: distinct ranks=${NRANK}, reported sizes=${NSIZE}"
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
echo "Node: $(hostname)   Started: $(date)"
srun --mpi=pmi2 -n "${NR}" cosmosis --mpi "${Y3_CLUSTER_CPP_DIR}/paper_baseline/paper_baseline.ini" "${RESUME_ARGS[@]}"
echo "Finished: $(date)"
