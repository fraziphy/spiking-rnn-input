#!/usr/bin/env bash
# Frequency response (spec 5.3): encoding of single sinusoids, 4 to 160 Hz.
# Each job simulates, decodes and deletes its spikes.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
NUM_PARALLEL=70
source "$(dirname "$0")/sweep_lib.sh"

echo "#########################################################################################"
echo "# PHASE 1 - MAIN FIGURE 2"
echo "#======================================================================================="

# --- Unstructured and structured connectivity, A = 0.3 nA
#==============================================================
NETS=(0 1 2 3 4)
CONNS=(p0.1 rank1 rank2 rank3 rank4 rank5 rank6 rank7 rank8 rank9 rank10)
GS=("${G16[@]}")
I0S=(1.6)
INPUTS=(); for f in $(seq 4 2 160); do INPUTS+=("sinusoid:f=$f,A=0.3"); done
TARGETS=(same)
sweep_transients        # --- Steady state spikes
sweep_evoked_decode     # --- Decoding frequency from evoked spikes to single-frequency inputs

CONNS=(p0.1)            # --- g = 0 exists only for the unstructured network
GS=(0)
sweep_transients
sweep_evoked_decode


echo "#########################################################################################"
echo "# PHASE 2 - SUPPLEMENTARY FIGURE 2"
echo "#======================================================================================="

# --- Control: the single sinusoids decoded from unstimulated activity
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(0 "${G16[@]}")
I0S=(1.6 1.8 2)
INPUTS=(none)
TARGETS=(); for f in $(seq 4 2 160); do TARGETS+=("sinusoid:f=$f,A=0.3"); done
sweep_transients
sweep_evoked_decode

# --- Fine phase sweep at a few frequencies (phase in units of pi)
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(0 0.1 1.2 5)
I0S=(1.6)
INPUTS=()
for f in 4 12 20 40 80; do
    for phase in 0 0.25 0.5 0.75 1 1.25 1.5 1.75; do
        INPUTS+=("sinusoid:f=$f,A=0.3,phase=$phase")
    done
done
TARGETS=(same)
sweep_transients
sweep_evoked_decode

# --- Phase sweep over all frequencies (phase 0 is the main sweep)
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(0 0.1 1.2 5)
I0S=(1.6)
INPUTS=()
for phase in 0.25 0.5 1; do
    for f in $(seq 4 2 160); do INPUTS+=("sinusoid:f=$f,A=0.3,phase=$phase"); done
done
TARGETS=(same)
sweep_transients
sweep_evoked_decode

# --- Amplitude sweep (nA); A = 0.3 is the main sweep, A = 1 the rank block below
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(0 0.1 1.2 5)
I0S=(1.6)
INPUTS=()
for A in 0.05 0.1 0.5; do
    for f in $(seq 4 2 160); do INPUTS+=("sinusoid:f=$f,A=$A"); done
done
TARGETS=(same)
sweep_transients
sweep_evoked_decode

# --- Background current sweep (nA); I0 = 1.6 is the main sweep
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(0 0.1 1.2 5)
I0S=(1.8 2)
INPUTS=(); for f in $(seq 4 2 160); do INPUTS+=("sinusoid:f=$f,A=0.3"); done
TARGETS=(same)
sweep_transients
sweep_evoked_decode

# --- Role of sparsity
#==============================================================
NETS=(0 1 2 3 4)
CONNS=(p0.4 p0.7 p1.0)
GS=(0.1 1.2 5)
I0S=(1.6)
INPUTS=(); for f in $(seq 4 2 160); do INPUTS+=("sinusoid:f=$f,A=0.3"); done
TARGETS=(same)
sweep_transients
sweep_evoked_decode

# --- Role of the amplitude in the transition, unstructured and structured, A = 1 nA
#==============================================================
NETS=(0 1 2 3 4)
CONNS=(p0.1 rank1 rank2 rank3 rank4 rank5 rank6 rank7 rank8 rank9 rank10)
GS=("${G16[@]}")
I0S=(1.6)
INPUTS=(); for f in $(seq 4 2 160); do INPUTS+=("sinusoid:f=$f,A=1"); done
TARGETS=(same)
sweep_transients
sweep_evoked_decode

CONNS=(p0.1)
GS=(0)
sweep_transients
sweep_evoked_decode

# --- Component analysis: each combination of sinusoids (COMBO_2, COMBO_3,
#     COMBO_5 in sweep_lib.sh) is encoded once as their sum and once per
#     component alone, with the same phase and amplitude
#==============================================================
NETS=(0)
CONNS=(p0.1)
GS=(0 0.1 1.2 5)
I0S=(1.6)
mapfile -t INPUTS < <(for combo in "${COMBO_2[@]}" "${COMBO_3[@]}" "${COMBO_5[@]}"; do
                          component_specs "$combo"
                      done | sort -u)
TARGETS=(same)
sweep_transients
sweep_evoked_decode


echo "#======================================================================================="
echo "#======================================================================================="
echo ""
echo "ALL FREQUENCY RESPONSE SWEEPS COMPLETED! ($(grep -c '^FAILED' "logs/$(basename "$0" .sh).log") failed jobs in the log)"
echo ""
echo "#======================================================================================="
echo "#======================================================================================="
