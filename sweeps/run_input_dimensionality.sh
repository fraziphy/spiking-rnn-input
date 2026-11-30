#!/usr/bin/env bash
# Input dimensionality (spec 5.6): multi-feature inputs with k features; spikes
# are kept, and the measured participation ratios of the input and of the
# evoked rates are saved with them. The inputs (pairs d:id) are those of
# dimensionality_inputs.sh, chosen by sweeps/design_dimensionality.py so that
# the input dimensionality is sampled uniformly.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
source "$(dirname "$0")/dimensionality_inputs.sh"
source "$(dirname "$0")/sweep_lib.sh"

# inputs of k features: multifeature_inputs F k "d:id d:id ..."
multifeature_inputs() {
    local F=$1 k=$2 pair
    INPUTS=()
    for pair in $3; do
        INPUTS+=("multifeature:F=$F,A=0.1,k=$k,d=${pair%%:*},id=${pair##*:}")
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

# --- Main sweep (main Figure 4)
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(1)
I0S=(1.8)
multifeature_inputs 4:4:52 5 "$DIM_MAIN"
run_dimensionality 4:4:52

echo "#########################################################################################"
echo "# PHASE 2 - SUPPLEMENTARY FIGURE 5"
echo "#======================================================================================="

# --- A second target (output id 1): decoded from the spikes of the main sweep
#==============================================================
multifeature_inputs 4:4:52 5 "$DIM_BASE"
NUM_PARALLEL=16
TARGETS=("multifeature:F=4:4:52,A=0.1,k=1,d=1,id=1")
sweep_decode

# --- Different numbers of features
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(1)
I0S=(1.8)
multifeature_inputs 4:4:52 3 "$DIM_K3"
run_dimensionality 4:4:52
multifeature_inputs 4:4:52 7 "$DIM_K7"
run_dimensionality 4:4:52

# --- Different coupling strengths
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(0 0.1 5)
I0S=(1.8)
multifeature_inputs 4:4:52 5 "$DIM_BASE"
run_dimensionality 4:4:52

# --- Different frequency content: broadband sets 2-4, slow input 10, fast input 50
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(1)
I0S=(1.8)
for number in 2 3 4 10 50; do
    list="DIM_SET$number"
    multifeature_inputs "${SET_F[$number]}" 5 "${!list}"
    run_dimensionality "${SET_F[$number]}"
done

# --- Different connectivity ranks and sparsity
#==============================================================
NETS=(0)
CONNS=(p0.4 p1.0 rank1 rank2 rank10)
GS=(1)
I0S=(1.8)
multifeature_inputs 4:4:52 5 "$DIM_BASE"
run_dimensionality 4:4:52

# --- Different constant currents
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(1)
I0S=(1.6 2)
multifeature_inputs 4:4:52 5 "$DIM_BASE"
run_dimensionality 4:4:52


echo "#======================================================================================="
echo "#======================================================================================="
echo ""
echo "ALL INPUT DIMENSIONALITY SWEEPS COMPLETED! ($(grep -c '^FAILED' "logs/$(basename "$0" .sh).log") failed jobs in the log)"
echo ""
echo "#======================================================================================="
echo "#======================================================================================="

