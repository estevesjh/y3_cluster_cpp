#!/bin/bash -l
#SBATCH --job-name=Y1_real_abbottPriors_rmin0p5
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=96
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1000M
#SBATCH --time=08:00:00
#SBATCH --mail-user=aa3044@sussex.ac.uk
#SBATCH --mail-type=ALL
#SBATCH --output=logs/Y1_real_abbottPriors_rmin0p5_%j.out
#SBATCH --error=logs/Y1_real_abbottPriors_rmin0p5_%j.err

# PolyChord fit of DES Y1 real, scale cut rmin0p5 (see cosmosis-models/Y1_real_abbottPriors_rmin0p5.ini header).

# ---- 1. Modules (first) ----
module restore y3_cpp

# ---- 2. Environment (after modules) ----
cd /its/home/aa3044/DES_cluster2
source y3_cpp_env_john.sh

# ---- 3. Paths ----
export Y3_CLUSTER_CPP_DIR=/its/home/aa3044/DES_cluster2/y3_cluster_cpp_estevesjh
export DES_CLUSTER_NERSC_DIR=/its/home/aa3044/DES_cluster2/y3_cluster_cpp/des-nersc-cluster-scripts
export CAMB_EMULATOR_DIR=$Y3_CLUSTER_CPP_DIR/camb-emulator-s8/camb-for-cp

# ---- 4. One core per MPI copy ----
export OMP_NUM_THREADS=1
# Needed: without it the likelihood setup can hang in np.linalg.inv (dense covariance).
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUBACORES=0

# ---- 5. MPI: use memory, not the network card (fixes the UCX crash) ----
export OMPI_MCA_pml=ob1
export OMPI_MCA_btl=self,vader
export UCX_TLS=self,sm

# ---- 6. Run ----
cd $Y3_CLUSTER_CPP_DIR/paper_selfcheck_runs/step2_Rsplit
mkdir -p logs $Y3_CLUSTER_CPP_DIR/chains/Y1_real_abbottPriors_rmin0p5/clusters

echo "Node: $(hostname)   Started: $(date)"
srun -n $SLURM_NTASKS cosmosis --mpi Y1_real_abbottPriors_rmin0p5.ini
echo "Finished: $(date)"
