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

# --- Unstructured connectivity, all constant currents; one 10-s window
NETS=(0 1 2 3 4)
CONNS=(p0.1)
GS=("${G18[@]}")
I0S=(1.6 1.7 1.8 1.9 2)


sweep_spontaneous --pr_windows 10000

# --- Structured connectivity
CONNS=(rank1 rank2 rank3 rank5 rank10 rank20 rank50)
GS=("${G18[@]:1}")
I0S=(2)
sweep_spontaneous --pr_windows 10000



echo "#########################################################################################"
echo "# PHASE 2 - SUPPLEMENTARY FIGURE 3"
echo "#======================================================================================="

# --- Denser unstructured connectivity
CONNS=(p0.4 p0.7 p1.0)
GS=("${G18[@]:1}")
I0S=(1.8)
sweep_spontaneous --pr_windows 10000

# --- Time-resolved dimensionality: window lengths and spike-count bins
CONNS=(p0.1)
GS=("${G18[@]}")
I0S=(1.6 1.7 1.8 1.9 2)
sweep_spontaneous --pr_windows 500 1000 2000 3000 5000 7000 10000 --pr_bins 2 10 20 50

# --- Rank 1 for the other constant currents
CONNS=(rank1)
GS=("${G18[@]:1}")
I0S=(1.6 1.7 1.8 1.9)
sweep_spontaneous --pr_windows 10000

echo "#======================================================================================="
echo "#======================================================================================="
echo ""
echo "ALL SPONTANEOUS ACTIVITY SWEEPS COMPLETED! ($(grep -c '^FAILED' "logs/$(basename "$0" .sh).log") failed jobs in the log)"
echo ""
echo "#======================================================================================="
echo "#======================================================================================="
