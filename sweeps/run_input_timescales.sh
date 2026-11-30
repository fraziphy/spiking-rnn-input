#!/usr/bin/env bash
# Input timescales: encoding and transformation of one-feature multicomponent inputs versus
# coupling. Spikes are kept.
# Sets (sweeps/signals.sh): broadband 1-4, slow inputs 10-49, fast inputs 50-89.
# Outputs of the transformation (sweeps/outputs.tsv): matched and ordinary outputs of the inputs
# 10-14 and 50-54; both files are written by sweeps/design_signals.py.
#
# PHASE 1 simulates what main Figure 3 reads; PHASE 2 adds what supplementary Figures 3 and 4
# read. Each block names its panels (M: main, S3, S4: supplementary). Every block sets all of
# its own variables and runs all of its own steps, so any block can be commented out or run
# alone; steps whose files exist do nothing. "uses block X": the block finds the spikes of
# block X if it ran on the same machine, and otherwise simulates the few it needs.
# Decoding: one job reads the spikes of an input once and decodes all of its outputs
# (decode_outputs.py), so the number of outputs does not change the number of jobs.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
source "$(dirname "$0")/sweep_lib.sh"

N_SIMULATE=60           # jobs in parallel when simulating
N_DECODE=15             # jobs in parallel when decoding (about 1 GB each)
NETS=(0 1 2 3 4)
A_MAIN=0.4              # nA, amplitude of the slow and fast inputs in the main figure
A_SECOND=0.7            # nA, their second amplitude (S3)
R_MAIN=0.7              # correlation of the matched outputs with their input in the main figure

echo "#########################################################################################"
echo "# PHASE 1 - MAIN FIGURE 3"
echo "#======================================================================================="

# --- BLOCK 1.1 - M b (and M a(i): set 2 at 0.1, g = 0.8)
#     Broadband inputs at two amplitudes: set 1 at 0.06 and 0.18, sets 2 and 4 at 0.1 and 0.3
#==============================================================
CONNS=(p0.1)
GS=("${G18[@]}")
I0S=(1.6)
NUM_PARALLEL=$N_SIMULATE
sweep_transients
mapfile -t INPUTS < <(set_specs 0.06 1; set_specs 0.18 1; set_specs 0.1 2 4; set_specs 0.3 2 4)
TARGETS=(same)
NUM_PARALLEL=$N_SIMULATE
sweep_evoked
NUM_PARALLEL=$N_DECODE
sweep_decode

# --- BLOCK 1.2 - M c, M d, M a(ii); S3 c, d(i); S4 c
#     40 slow + 40 fast inputs: encoding. In the same jobs, matched outputs at R_MAIN:
#     20 slow + 20 fast for the inputs 10 and 50 (M d), 10 + 10 for 11-14 and 51-54 (S4 c)
#==============================================================
CONNS=(p0.1)
GS=("${G18[@]}")
I0S=(1.6)
NUM_PARALLEL=$N_SIMULATE
sweep_transients        # the transients of block 1.1: only needed if 1.1 did not run here
INPUT_SETS=({10..49} {50..89})
mapfile -t INPUTS < <(set_specs $A_MAIN "${INPUT_SETS[@]}")
NUM_PARALLEL=$N_SIMULATE
sweep_evoked
NUM_PARALLEL=$N_DECODE
sweep_decode_outputs $A_MAIN --encoding --matched $R_MAIN:20:10,50 --matched $R_MAIN:10:11,12,13,14,51,52,53,54

# --- BLOCK 1.3 - M e; S4 d(ii),(iii),(iv),(v)
#     Structured connectivity (g = 0 is the unstructured network of block 1.2): 5 slow + 5 fast
#     inputs, encoding and, in the same jobs, the inputs 10 and 50 transformed into 5 slow +
#     5 fast matched outputs at R_MAIN
#==============================================================
CONNS=(rank1 rank2 rank3 rank5 rank7 rank10)
GS=("${G18[@]:1}")
I0S=(1.6)
NUM_PARALLEL=$N_SIMULATE
sweep_transients
INPUT_SETS=({10..14} {50..54})
mapfile -t INPUTS < <(set_specs $A_MAIN "${INPUT_SETS[@]}")
NUM_PARALLEL=$N_SIMULATE
sweep_evoked
NUM_PARALLEL=$N_DECODE
sweep_decode_outputs $A_MAIN --encoding --matched $R_MAIN:5:10,50

# --- BLOCK 1.4 - M e; S4 d(i),(iii),(iv),(v)
#     Sparsity, p = 0.4, 0.7, 1.0 (p = 0.1 is block 1.2): the same inputs and outputs as block 1.3
#==============================================================
CONNS=(p0.4 p0.7 p1.0)
GS=("${G18[@]}")
I0S=(1.6)
NUM_PARALLEL=$N_SIMULATE
sweep_transients
INPUT_SETS=({10..14} {50..54})
mapfile -t INPUTS < <(set_specs $A_MAIN "${INPUT_SETS[@]}")
NUM_PARALLEL=$N_SIMULATE
sweep_evoked
NUM_PARALLEL=$N_DECODE
sweep_decode_outputs $A_MAIN --encoding --matched $R_MAIN:5:10,50


echo "#########################################################################################"
echo "# PHASE 2 - SUPPLEMENTARY FIGURES 3 AND 4"
echo "#======================================================================================="
# S3 a is the component analysis of run_frequency_response_profile.sh.
# S3 c, d(i) and S4 c, d(i)-(v) read phase 1 only.

# --- BLOCK 2.1 - S3 b(i)
#     Broadband amplitude series: sets 2 and 4 at 0.2 and 0.4 (0.1 and 0.3 are in block 1.1)
#==============================================================
CONNS=(p0.1)
GS=("${G18[@]}")
I0S=(1.6)
NUM_PARALLEL=$N_SIMULATE
sweep_transients        # the transients of block 1.1: only needed if 1.1 did not run here
mapfile -t INPUTS < <(set_specs 0.2 2 4; set_specs 0.4 2 4)
TARGETS=(same)
NUM_PARALLEL=$N_SIMULATE
sweep_evoked
NUM_PARALLEL=$N_DECODE
sweep_decode

# --- BLOCK 2.2 - S3 b(ii)
#     Background current: set 2 at 0.1 and 0.3, I0 = 1.8 and 2.0 (I0 = 1.6 is in block 1.1)
#==============================================================
CONNS=(p0.1)
GS=("${G18[@]}")
I0S=(1.8 2)
NUM_PARALLEL=$N_SIMULATE
sweep_transients
mapfile -t INPUTS < <(set_specs 0.1 2; set_specs 0.3 2)
TARGETS=(same)
NUM_PARALLEL=$N_SIMULATE
sweep_evoked
NUM_PARALLEL=$N_DECODE
sweep_decode

# --- BLOCK 2.3 - S3 d(ii)
#     The second amplitude: encoding of 20 slow + 20 fast inputs
#==============================================================
CONNS=(p0.1)
GS=("${G18[@]}")
I0S=(1.6)
NUM_PARALLEL=$N_SIMULATE
sweep_transients        # the transients of block 1.1: only needed if 1.1 did not run here
INPUT_SETS=({10..29} {50..69})
mapfile -t INPUTS < <(set_specs $A_SECOND "${INPUT_SETS[@]}")
NUM_PARALLEL=$N_SIMULATE
sweep_evoked
NUM_PARALLEL=$N_DECODE
sweep_decode_outputs $A_SECOND --encoding

# --- BLOCK 2.4 - S4 a(ii),(iii),(iv), S4 b                                uses block 1.2
#     Inputs 10 and 50: the ordinary outputs picked by correlation. Input 10: 10 slow + 10 fast
#     matched outputs at the correlations 0.5 and 0.9 (R_MAIN is in block 1.2)
#==============================================================
CONNS=(p0.1)
GS=("${G18[@]}")
I0S=(1.6)
NUM_PARALLEL=$N_SIMULATE
sweep_transients        # nothing is simulated again where block 1.2 ran: existing files are skipped
INPUT_SETS=(10 50)
mapfile -t INPUTS < <(set_specs $A_MAIN "${INPUT_SETS[@]}")
NUM_PARALLEL=$N_SIMULATE
sweep_evoked
NUM_PARALLEL=$N_DECODE
sweep_decode_outputs $A_MAIN --ordinary --matched 0.5:10:10 --matched 0.9:10:10

echo "#======================================================================================="
echo "#======================================================================================="
echo ""
echo "ALL INPUT TIMESCALES SWEEPS COMPLETED! ($(grep -c '^FAILED' "logs/$(basename "$0" .sh).log") failed jobs in the log)"
echo ""
echo "#======================================================================================="
echo "#======================================================================================="
