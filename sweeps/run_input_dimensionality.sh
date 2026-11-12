#!/usr/bin/env bash
# Input dimensionality (spec 5.6): multi-feature inputs with k = 5 features of
# nominal dimensionality d = 1..5, input ids 0-29. Spikes are kept; the measured
# participation ratios of the input and of the evoked rates are saved with them.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
source "$(dirname "$0")/sweep_lib.sh"

echo "#########################################################################################"
echo "# PHASE 1 - MAIN FIGURE 4"
echo "#======================================================================================="

# --- Evoked activity and participation ratios
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(1)
I0S=(1.8)
INPUTS=()
for d in 1 2 3 4 5; do
    for id in $(seq 0 29); do
        INPUTS+=("multifeature:F=4:4:52,A=0.1,k=5,d=$d,id=$id")
    done
done

# --- Steady state spikes
NUM_PARALLEL=20
sweep_transients
# --- Evoked spikes
sweep_evoked --save_pr


# --- Encoding and Transformation
#==============================================================
# --- Encoding (target = input)
NUM_PARALLEL=16
TARGETS=(same)
sweep_decode
# --- Transformation (target = one independent feature, output id 0)
TARGETS=("multifeature:F=4:4:52,A=0.1,k=1,d=1,id=0")
sweep_decode


echo "#########################################################################################"
echo "# PHASE 2 - SUPPLEMENTARY FIGURE 5"
echo "#======================================================================================="



echo "#======================================================================================="
echo "#======================================================================================="
echo ""
echo "ALL INPUT DIMENSIONALITY SWEEPS COMPLETED! ($(grep -c '^FAILED' "logs/$(basename "$0" .sh).log") failed jobs in the log)"
echo ""
echo "#======================================================================================="
echo "#======================================================================================="
