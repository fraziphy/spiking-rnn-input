#!/usr/bin/env bash
# Input timescales: encoding and transformation of one-feature multicomponent
# inputs versus coupling. Spikes are kept.
# Sets (sweeps/signals.sh): broadband 1-4, slow inputs 10-49 (10 is the
# transformation input), fast inputs 50-89 (50 is the transformation input),
# slow targets 90-109, fast targets 110-129.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
source "$(dirname "$0")/sweep_lib.sh"

NETS=(0 1 2 3 4)
I0S=(1.6)
A=0.5                   # nA, amplitude of the slow and fast sets

echo "#########################################################################################"
echo "# PHASE 1 - MAIN FIGURE 3"
echo "#======================================================================================="

# --- Unstructured connectivity
#==============================================================
CONNS=(p0.1)
GS=("${G18[@]}")

NUM_PARALLEL=60
sweep_transients        # --- Steady state spikes

# --- Broadband inputs at equal power (0.025 nA^2): set 2 (slow), 3 (middle),
#     4 (fast) at 0.1 nA and set 1 (4-52 Hz) at 0.062 nA; the power controls
#     are set 2 at 0.3 nA and set 1 at 0.186 nA (0.225 nA^2)
mapfile -t INPUTS < <(set_specs 0.1 2 3 4; set_specs 0.062 1; set_specs 0.3 2; set_specs 0.186 1)
TARGETS=(same)
NUM_PARALLEL=60
sweep_evoked
NUM_PARALLEL=15
sweep_decode

# --- Slow and fast inputs: evoked spikes, encoding
mapfile -t INPUTS < <(set_specs $A {10..49} {50..89})
TARGETS=(same)
NUM_PARALLEL=60
sweep_evoked
NUM_PARALLEL=15
sweep_decode

# --- Transformation: the slow (10) and the fast (50) input, each to the slow
#     and to the fast targets; uses the evoked spikes of the block above
mapfile -t INPUTS < <(set_specs $A 10 50)
mapfile -t TARGETS < <(set_specs $A {90..109} {110..129})
sweep_decode

# --- Structured connectivity
#==============================================================
CONNS=(rank1 rank2 rank3 rank5 rank7 rank10)
GS=("${G18[@]:1}")

NUM_PARALLEL=60
sweep_transients

# --- Five slow and five fast inputs: evoked spikes, encoding
mapfile -t INPUTS < <(set_specs $A {10..14} {50..54})
TARGETS=(same)
NUM_PARALLEL=60
sweep_evoked
NUM_PARALLEL=15
sweep_decode

# --- Transformation: inputs 10 and 50 to five slow and five fast targets
mapfile -t INPUTS < <(set_specs $A 10 50)
mapfile -t TARGETS < <(set_specs $A {90..94} {110..114})
sweep_decode


echo "#======================================================================================="
echo "#======================================================================================="
echo ""
echo "ALL INPUT TIMESCALES SWEEPS COMPLETED! ($(grep -c '^FAILED' "logs/$(basename "$0" .sh).log") failed jobs in the log)"
echo ""
echo "#======================================================================================="
echo "#======================================================================================="
