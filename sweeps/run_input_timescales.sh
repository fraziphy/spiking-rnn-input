#!/usr/bin/env bash
# Input timescales: encoding and transformation of one-feature multicomponent
# inputs versus coupling. Spikes are kept.
# Sets are referred to by number (sweep_lib.sh): broadband 1-4, slow inputs
# 10-29, fast inputs 30-49, slow targets 50-59, fast targets 70-79.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
NUM_PARALLEL=60
source "$(dirname "$0")/sweep_lib.sh"

NETS=(0 1 2 3 4)
I0S=(1.6)

echo "#########################################################################################"
echo "# PHASE 1 - MAIN FIGURE 3"
echo "#======================================================================================="

# --- Unstructured connectivity
#==============================================================
CONNS=(p0.1)
GS=("${G18[@]}")


# --- Steady state spikes
sweep_transients

# --- Broadband inputs (each set with its amplitude, nA): evoked spikes, encoding
mapfile -t INPUTS < <(set_specs 0.1 1; set_specs 0.2 2 3; set_specs 0.1 4; set_specs 0.3 4)
TARGETS=(same)
sweep_evoked
sweep_decode

# --- Slow and fast inputs: evoked spikes, encoding
mapfile -t INPUTS < <(set_specs 0.5 {10..49})
TARGETS=(same)
sweep_evoked
sweep_decode

# --- Transformation: one slow (16) and one fast (48) input, each to the slow
#     and to the fast targets; uses the evoked spikes of the block above
mapfile -t INPUTS < <(set_specs 0.5 19 36)
mapfile -t TARGETS < <(set_specs 0.5 {50..59} {70..79})
sweep_decode

# --- Structured connectivity
#==============================================================
CONNS=(rank1 rank2 rank3 rank5 rank7 rank10)
GS=("${G18[@]:1}")

# --- Steady state spikes
sweep_transients

# --- Slow and fast inputs: evoked spikes, encoding
mapfile -t INPUTS < <(set_specs 0.5 13 16 19 22 26 31 36 37 43 48)
TARGETS=(same)
sweep_evoked
sweep_decode

# --- Transformation: inputs 16 and 48 to five slow and five fast targets
mapfile -t INPUTS < <(set_specs 0.5 19 36)
mapfile -t TARGETS < <(set_specs 0.5 {50..54} {70..74})
sweep_decode




echo "#########################################################################################"
echo "# PHASE 2 - SUPPLEMENTARY FIGURE 3"
echo "#======================================================================================="



echo "#======================================================================================="
echo "#======================================================================================="
echo ""
echo "ALL INPUT TIMESCALES SWEEPS COMPLETED! ($(grep -c '^FAILED' "logs/$(basename "$0" .sh).log") failed jobs in the log)"
echo ""
echo "#======================================================================================="
echo "#======================================================================================="
