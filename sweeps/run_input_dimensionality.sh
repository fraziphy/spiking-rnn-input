#!/usr/bin/env bash
# Input dimensionality (spec 5.6): multi-feature inputs with k features of
# nominal dimensionality d; spikes are kept, and the measured participation
# ratios of the input and of the evoked rates are saved with them.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
source "$(dirname "$0")/sweep_lib.sh"

# inputs k features of dimensionality d, ids 0..N_IDS-1: multifeature_inputs F k "d values" N_IDS
multifeature_inputs() {
    local F=$1 k=$2 ds=$3 n=$4 d id
    INPUTS=()
    for d in $ds; do
        for id in $(seq 0 $((n - 1))); do
            INPUTS+=("multifeature:F=$F,A=0.1,k=$k,d=$d,id=$id")
        done
    done
}

# transients, evoked spikes with participation ratios, encoding and transformation
# (target: one feature with the same frequencies, output id 0)
run_dimensionality() {
    local F=$1
    NUM_PARALLEL=20
    sweep_transients
    sweep_evoked --save_pr
    NUM_PARALLEL=16
    TARGETS=(same)
    sweep_decode
    TARGETS=("multifeature:F=$F,A=0.1,k=1,d=1,id=0")
    sweep_decode
}

echo "#########################################################################################"
echo "# PHASE 1 - MAIN FIGURE 4"
echo "#======================================================================================="

NETS=(0)
CONNS=(p0.1)
GS=(1)
I0S=(1.8)
multifeature_inputs 4:4:52 5 "1 2 3 4 5" 200
run_dimensionality 4:4:52


echo "#########################################################################################"
echo "# PHASE 2 - SUPPLEMENTARY FIGURE 5"
echo "#======================================================================================="

# --- Different numbers of features
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(1)
I0S=(1.8)
for k in 3 7; do
    multifeature_inputs 4:4:52 $k "1 2 $k" 50
    run_dimensionality 4:4:52
done

# --- Different coupling strengths
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(0 0.1 5)
I0S=(1.8)
multifeature_inputs 4:4:52 5 "1 2 3 4 5" 50
run_dimensionality 4:4:52

# --- Different frequency content: broadband sets 2-4, slow input 10, fast input 50
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(1)
I0S=(1.8)
for number in 2 3 4 10 50; do
    multifeature_inputs "${SET_F[$number]}" 5 "1 2 3 4 5" 50
    run_dimensionality "${SET_F[$number]}"
done

# --- Different connectivity ranks and sparsity
#==============================================================
NETS=(0)
CONNS=(p0.4 p1.0 rank1 rank2 rank10)
GS=(1)
I0S=(1.8)
multifeature_inputs 4:4:52 5 "1 2 3 4 5" 50
run_dimensionality 4:4:52

# --- Different constant currents
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(1)
I0S=(1.6 2)
multifeature_inputs 4:4:52 5 "1 2 3 4 5" 50
run_dimensionality 4:4:52


echo "#======================================================================================="
echo "#======================================================================================="
echo ""
echo "ALL INPUT DIMENSIONALITY SWEEPS COMPLETED! ($(grep -c '^FAILED' "logs/$(basename "$0" .sh).log") failed jobs in the log)"
echo ""
echo "#======================================================================================="
echo "#======================================================================================="
