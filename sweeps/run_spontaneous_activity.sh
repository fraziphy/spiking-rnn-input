#!/usr/bin/env bash
# Spontaneous activity (spec 5.1): rates, ISI CVs and dimensionality.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
NUM_PARALLEL=5
source "$(dirname "$0")/sweep_lib.sh"

echo "#########################################################################################"
echo "# PHASE 1 - MAIN FIGURE 1"
echo "#======================================================================================="

# --- BLOCK 1.1 - M c, d, e (and the ISI CV written in M b)
#     Unstructured connectivity, all constant currents; one 10-s window
#     Also read by the supplement: p = 0.1 at 1.8 nA (S c) and at 1.6 nA (S d)
#==============================================================
NETS=(0 1 2 3 4)
CONNS=(p0.1)
GS=("${G18[@]}")
I0S=(1.6 1.7 1.8 1.9 2)
sweep_spontaneous --pr_windows 10000

# --- BLOCK 1.2 - M f
#     Structured connectivity at 2 nA (g = 0 is the unstructured network of block 1.1)
#==============================================================
NETS=(0 1 2 3 4)
CONNS=(rank1 rank2 rank3 rank5 rank10 rank20 rank50)
GS=("${G18[@]:1}")
I0S=(2)
sweep_spontaneous --pr_windows 10000


echo "#########################################################################################"
echo "# PHASE 2 - SUPPLEMENTARY FIGURE 1"
echo "#======================================================================================="
# S a is simulated by the plot script. S c and S d also read block 1.1.

# --- BLOCK 2.1 - S b
#     Time-resolved dimensionality: window lengths and spike-count bins
#==============================================================
NETS=(0 1 2 3 4)
CONNS=(p0.1)
GS=("${G18[@]}")
I0S=(1.8)
sweep_spontaneous --pr_windows 500 1000 2000 3000 5000 7000 10000 --pr_bins 2 10 20 50

# --- BLOCK 2.2 - S c
#     Denser unstructured connectivity (p = 0.1 and g = 0 are in block 1.1)
#==============================================================
NETS=(0 1 2 3 4)
CONNS=(p0.4 p0.7 p1.0)
GS=("${G18[@]:1}")
I0S=(1.8)
sweep_spontaneous --pr_windows 10000

# --- BLOCK 2.3 - S d
#     Structured connectivity at 1.6 nA, at the two couplings of the panel only
#     (keep in step with G_RANKS in plots/plot_spontaneous_supp.py)
#==============================================================
NETS=(0 1 2 3 4)
CONNS=(rank1 rank2 rank3 rank5 rank10 rank20 rank50)
GS=(0.1 6)
I0S=(1.6)
sweep_spontaneous --pr_windows 10000

echo "#======================================================================================="
echo "#======================================================================================="
echo ""
echo "ALL SPONTANEOUS ACTIVITY SWEEPS COMPLETED! ($(grep -c '^FAILED' "logs/$(basename "$0" .sh).log") failed jobs in the log)"
echo ""
echo "#======================================================================================="
echo "#======================================================================================="
