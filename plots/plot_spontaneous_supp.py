"""Supplementary Figure 3: spontaneous activity (run_spontaneous_activity.sh).

a          spikes of one neuron of an unstructured network for increasing coupling
b          ISI CV versus coupling, one line per constant current
c(i), (ii) dimensionality versus coupling for different recording times:
           absolute value, and each curve divided by its maximum
d          normalized dimensionality versus coupling for different bins of the
           spike counts (and the rate filter)
e(i)-(iii) firing rate, dimensionality and ISI CV versus coupling, one line per
           connection probability
f, g       firing rate and ISI CV versus coupling, one line per connectivity rank
h          firing rate versus coupling of the rank-1 network, one line per
           constant current

Lines are means over networks with the band of common.band. Every data file
that was not found is printed at the end.

Without coupling (g = 0) the connectivity plays no role, so the sweep ran g = 0
only for the unstructured network p = 0.1; that file is the g = 0 point of every
other connectivity (same network id, same constant current).

The sweep does not keep spikes, so the spikes of panel a are simulated here the
first time the script runs (one network, 1 s of transient and T_TRAIN ms for
each coupling of G_TRAINS) and kept in data/raster/.

The script is written panel by panel. Every axes is created by one line,
    ax = axes_mm(fig, left, top, width, height)
with the position of its top left corner and its size in mm. Rows 2 to 4 have
three panels with the same left edges and widths; panel b has those of the
third one.
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt

from common import (G_LISTS, FONT_SMALL, FONT_TINY, figure, axes_mm, label_mm,
                    load, network, band, save, report_missing)
from snn import store
from snn.model import build_network, initial_state, simulate
from snn.params import n_min

# --- values of the sweep (keep in step with run_spontaneous_activity.sh)
NETS = range(5)
GS = G_LISTS["G18"]
CONN = "p0.1"
I0S = [1.6, 1.7, 1.8, 1.9, 2.0]                 # nA
PS = [0.1, 0.4, 0.7, 1.0]                       # connection probabilities
I0_PS = 1.8                                     # nA, constant current of the sweep of p
RANKS = [1, 2, 3, 5, 10, 20, 50]
I0_RANKS = 2.0                                  # nA, constant current of the rank sweep
RANK_I0S = 1                                    # the rank shown for every constant current
OPTIONS = {"transient": 1000.0, "duration": 10000.0, "kernel": 5.0,
           "pr_windows": [10000.0], "pr_bins": []}      # the script's other arguments

# --- time-resolved dimensionality: the sweep with several windows and bins
WINDOWS = [500.0, 1000.0, 2000.0, 3000.0, 5000.0, 7000.0, 10000.0]     # ms, recording times
BINS = [2.0, 10.0, 20.0, 50.0]                  # ms, bins of the spike counts
OPTIONS_TIME = {**OPTIONS, "pr_windows": WINDOWS, "pr_bins": BINS}
I0_TIME = 1.8                                   # nA, constant current shown in c and d

# --- the example spike trains of panel a
TRAIN = {"net": 0, "conn": CONN, "I0": 1.6}
G_TRAINS = [0.0, 0.5, 1.0, 5.0, 10.0]           # nA, one row each
NEURON = 0                                      # the neuron shown
T_TRAIN = 1000.0                                # ms

UNSTRUCTURED = f"unstructured network ($p$ = {CONN[1:]})"

# --- colors: one family per quantity that distinguishes the lines
COLORS_I0 = plt.cm.Blues(np.linspace(0.35, 0.95, len(I0S)))
COLORS_TIME = plt.cm.viridis(np.linspace(0.0, 0.9, len(WINDOWS)))
COLORS_BIN = plt.cm.RdPu(np.linspace(0.3, 0.9, len(BINS)))
COLORS_P = plt.cm.YlOrBr(np.linspace(0.3, 0.9, len(PS)))
COLORS_RANK = plt.cm.Greys(np.linspace(0.3, 1.0, len(RANKS)))

# --- the three columns of rows 2 to 4 (mm): left edge of the axes, their width, panel letters
COLUMNS = [13.0, 73.0, 133.0]
WIDTH = 43.0
LETTERS = [4.0, 62.0, 122.0]
HEIGHT = 27.0


# =============================================================================
# DATA
# =============================================================================

def spontaneous(net, conn, g, I0, key, options=OPTIONS):
    """One array of a file of simulate_spontaneous.py, or NaN if the file is missing."""
    if g == 0:                                  # no coupling: the file of the unstructured network
        conn = CONN
    value = load("spontaneous", {**network(net, conn, g, I0), **options}, key)
    return np.nan if np.isscalar(value) and np.isnan(value) else value


def measures(nets, conn, gs, I0):
    """Mean firing rate (Hz), dimensionality and mean ISI CV, arrays (nets, gs).
    The means are over neurons; neurons without a CV (too few spikes) are left out."""
    rate, pr, cv = (np.full((len(nets), len(gs)), np.nan) for _ in range(3))
    for i, net in enumerate(nets):
        for j, g in enumerate(gs):
            rate[i, j] = np.mean(spontaneous(net, conn, g, I0, "rates"))
            pr[i, j] = np.ravel(spontaneous(net, conn, g, I0, "pr"))[0]
            values = spontaneous(net, conn, g, I0, "cv")
            if np.ndim(values) > 0 and np.isfinite(values).any():
                cv[i, j] = np.nanmean(values)
    return rate, pr, cv


def time_resolved(nets, conn, gs, I0):
    """Dimensionality of the rates for each recording time, array (nets, gs,
    windows), and of the spike counts for each bin and recording time, array
    (nets, gs, bins, windows)."""
    pr = np.full((len(nets), len(gs), len(WINDOWS)), np.nan)
    pr_counts = np.full((len(nets), len(gs), len(BINS), len(WINDOWS)), np.nan)
    for i, net in enumerate(nets):
        for j, g in enumerate(gs):
            value = spontaneous(net, conn, g, I0, "pr", OPTIONS_TIME)
            if np.ndim(value) > 0:
                pr[i, j] = value
                pr_counts[i, j] = spontaneous(net, conn, g, I0, "pr_counts", OPTIONS_TIME)
    return pr, pr_counts


def normalized(per_net):
    """Each network's curve divided by its maximum over g; per_net: (nets, gs)."""
    with np.errstate(invalid="ignore"):
        return per_net / np.nanmax(per_net, axis=1, keepdims=True)


def example_spikes(net, conn, g, I0, duration):
    """(times, neurons) of the first `duration` ms after the transient of one
    network, the start of the recording of simulate_spontaneous.py; simulated on
    every run, nothing is saved."""
    print(f"simulating spikes for g = {g:g} nA (nothing is saved)", flush=True)
    net_ = build_network(argparse.Namespace(net=net, conn=conn, g=g, I0=I0))
    _, state = simulate(net_, initial_state(net, 0, I0), None, OPTIONS["transient"])
    (times, neurons), _ = simulate(net_, state, None, duration)
    return times, neurons


# =============================================================================
# FIGURE: 180 mm wide, 176 mm high; all positions below in mm from the top left
# =============================================================================
fig = figure("double", 176, layout="none")

# =============================================================================
# PANEL a: spikes of one neuron, one row per coupling
# =============================================================================
label_mm(fig, 4, 2, "a")

A_LEFT, A_WIDTH = 24.0, 80.0                    # mm, the rows share the time axis
A_TOP, A_ROW, A_GAP = 9.0, 5.0, 1.2             # mm, top of the first row, row height, gap
axes_a = [axes_mm(fig, A_LEFT, A_TOP + k * (A_ROW + A_GAP), A_WIDTH, A_ROW)
          for k in range(len(G_TRAINS))]

for ax, g in zip(axes_a, G_TRAINS):
    times, neurons = example_spikes(TRAIN["net"], TRAIN["conn"], g, TRAIN["I0"], T_TRAIN)
    train = np.sort(times[neurons == NEURON])
    ax.vlines(train, 0, 1, color="k", lw=0.5)
    ax.set_xlim(0, T_TRAIN+2)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.text(-0.02, 0.5, f"$g$ = {g:g} nA", transform=ax.transAxes, ha="right", va="center",
            fontsize=FONT_SMALL)
    # CV of the interspike intervals of the spikes shown
    isi = np.diff(train)
    cv_text = f"CV = {isi.std() / isi.mean():.2f}" if train.size >= n_min else "CV: n/a"
    ax.text(1.02, 0.5, cv_text, transform=ax.transAxes, ha="left", va="center", fontsize=FONT_TINY)
    print(f"panel a: g = {g:g} nA, neuron {NEURON}: {train.size} spikes in {T_TRAIN:g} ms, {cv_text}")
    if ax is not axes_a[-1]:
        ax.tick_params(axis="x", labelbottom=False, length=0)
        ax.spines["bottom"].set_visible(False)
axes_a[-1].set_xlabel("Time (ms)")
axes_a[0].text(0.5, 1.25, f"one neuron, {UNSTRUCTURED}, $I_0$ = {TRAIN['I0']:g} nA",
               transform=axes_a[0].transAxes, ha="center", va="bottom", fontsize=FONT_TINY)

# =============================================================================
# PANEL b: ISI CV versus coupling, one line per constant current
# =============================================================================
label_mm(fig, LETTERS[2], 2, "b")
ax_b = axes_mm(fig, COLUMNS[2], 9, WIDTH, 29)

for I0, color in zip(I0S, COLORS_I0):
    _, _, cv = measures(NETS, CONN, GS, I0)
    band(ax_b, GS, cv, color, label=f"$I_0$ = {I0:g} nA")

ax_b.set_xlabel("Coupling strength $g$ (nA)")
ax_b.set_ylabel("ISI CV")
ax_b.set_ylim(0, None)
ax_b.legend(title="Background input", loc="lower right", title_fontsize=FONT_TINY, fontsize=FONT_TINY, borderaxespad=0.2)
ax_b.text(0.5, 1.02, UNSTRUCTURED, transform=ax_b.transAxes, ha="center", va="bottom",
          fontsize=FONT_TINY)

# =============================================================================
# PANEL c: dimensionality for different recording times; PANEL c(iii): for different bins
# =============================================================================
ROW2 = 55.0                                     # mm, top of the axes of this row
label_mm(fig, LETTERS[0], ROW2 - 6, r"$\mathbf{c}$(i)", fontweight="normal")
label_mm(fig, LETTERS[1], ROW2 - 6, "(ii)", fontweight="normal")
label_mm(fig, LETTERS[2], ROW2 - 6, "(iii)", fontweight="normal")
ax_c1 = axes_mm(fig, COLUMNS[0], ROW2, WIDTH, HEIGHT)       # recording times, absolute
ax_c2 = axes_mm(fig, COLUMNS[1], ROW2, WIDTH, HEIGHT)       # recording times, normalized
ax_c3 = axes_mm(fig, COLUMNS[2], ROW2, WIDTH, HEIGHT)        # bins, normalized

pr_time, pr_counts = time_resolved(NETS, CONN, GS, I0_TIME)

# --- recording times (dimensionality of the filtered rates)
for k, (window, color) in enumerate(zip(WINDOWS, COLORS_TIME)):
    band(ax_c1, GS, pr_time[:, :, k], color, label=f"{window / 1000:g} s")
    band(ax_c2, GS, normalized(pr_time[:, :, k]), color, label=f"{window / 1000:g} s")

ax_c1.set_xlabel("Coupling strength $g$ (nA)")
ax_c1.set_ylabel("Dimensionality of activity")
ax_c1.set_ylim(0, None)
ax_c1.legend(title="Recording time", ncol=4,bbox_to_anchor=(0.45, 0.3), fontsize=FONT_TINY,
             title_fontsize=FONT_TINY, columnspacing=1.0, borderaxespad=0.2, handlelength=1.2)
ax_c1.text(0.5, 1.02, f"{UNSTRUCTURED}, $I_0$ = {I0_TIME:g} nA", transform=ax_c1.transAxes,
           ha="center", va="bottom", fontsize=FONT_TINY)

ax_c2.set_xlabel("Coupling strength $g$ (nA)")
ax_c2.set_ylabel("Normalized dimensionality")
ax_c2.set_ylim(0, 1.05)
ax_c2.legend(title="Recording time", ncol=4, loc="lower right", fontsize=FONT_TINY,
             title_fontsize=FONT_TINY, columnspacing=1.0, borderaxespad=0.2, handlelength=1.2)
ax_c2.text(0.6, 1.02, f"{UNSTRUCTURED}, $I_0$ = {I0_TIME:g} nA", transform=ax_c2.transAxes,
           ha="center", va="bottom", fontsize=FONT_TINY)

# --- bins of the spike counts, whole recording; dashed: the filtered rates
for k, (width, color) in enumerate(zip(BINS, COLORS_BIN)):
    band(ax_c3, GS, normalized(pr_counts[:, :, k, -1]), color, label=f"{width:g} ms")
band(ax_c3, GS, normalized(pr_time[:, :, -1]), "k", ls="--",
     label=f"rate filter, {OPTIONS['kernel']:g} ms")

ax_c3.set_xlabel("Coupling strength $g$ (nA)")
ax_c3.set_ylabel("Normalized dimensionality")
ax_c3.set_ylim(0, 1.05)
ax_c3.legend(title="Bin of the spike counts", ncol=2, loc="lower right", fontsize=FONT_TINY,
            title_fontsize=FONT_TINY, borderaxespad=0.2, handlelength=1.8)
ax_c3.text(0.5, 1.02, f"{UNSTRUCTURED}, $I_0$ = {I0_TIME:g} nA", transform=ax_c3.transAxes,
          ha="center", va="bottom", fontsize=FONT_TINY)

# =============================================================================
# PANEL d: connection probability
# =============================================================================
ROW3 = 98.0
label_mm(fig, LETTERS[0], ROW3 - 6, r"$\mathbf{d}$(i)", fontweight="normal")
label_mm(fig, LETTERS[1], ROW3 - 6, "(ii)", fontweight="normal")
label_mm(fig, LETTERS[2], ROW3 - 6, "(iii)", fontweight="normal")
ax_d1 = axes_mm(fig, COLUMNS[0], ROW3, WIDTH, HEIGHT)       # firing rate
ax_d2 = axes_mm(fig, COLUMNS[1], ROW3, WIDTH, HEIGHT)       # dimensionality
ax_d3 = axes_mm(fig, COLUMNS[2], ROW3, WIDTH, HEIGHT)       # ISI CV

for p, color in zip(PS, COLORS_P):
    rate, pr, cv = measures(NETS, f"p{p:g}", GS, I0_PS)
    band(ax_d1, GS, rate, color, label=f"$p$ = {p:g}")
    band(ax_d2, GS, pr, color, label=f"$p$ = {p:g}")
    band(ax_d3, GS, cv, color, label=f"$p$ = {p:g}")

ax_d1.set_xlabel("Coupling strength $g$ (nA)")
ax_d1.set_ylabel("Firing rate (Hz)")
ax_d1.legend(title="Connection probability", title_fontsize=FONT_TINY, loc="upper left", bbox_to_anchor=(0.05, 0.80), fontsize=FONT_TINY, borderaxespad=0.2)
ax_d1.text(0.5, 1.02, f"unstructured network, $I_0$ = {I0_PS:g} nA", transform=ax_d1.transAxes,
           ha="center", va="bottom", fontsize=FONT_TINY)

ax_d2.set_xlabel("Coupling strength $g$ (nA)")
ax_d2.set_ylabel("Dimensionality of activity")
ax_d2.set_ylim(0, None)
ax_d2.legend(title="Connection probability", title_fontsize=FONT_TINY, loc="lower right", fontsize=FONT_TINY, borderaxespad=0.2)
ax_d2.text(0.5, 1.02, f"unstructured network, $I_0$ = {I0_PS:g} nA", transform=ax_d2.transAxes,
           ha="center", va="bottom", fontsize=FONT_TINY)

ax_d3.set_xlabel("Coupling strength $g$ (nA)")
ax_d3.text(0.5, 1.02, f"unstructured network, $I_0$ = {I0_PS:g} nA", transform=ax_d3.transAxes,
           ha="center", va="bottom", fontsize=FONT_TINY)
ax_d3.set_ylabel("ISI CV")
ax_d3.set_ylim(0, None)
ax_d3.legend(title="Connection probability", title_fontsize=FONT_TINY, loc="lower right", fontsize=FONT_TINY, borderaxespad=0.2)

# =============================================================================
# PANEL e(i): rank 1 for every constant current; PANELS (ii), (iii): connectivity rank
# =============================================================================
ROW4 = 141.0
label_mm(fig, LETTERS[0], ROW4 - 6, r"$\mathbf{e}$(i)", fontweight="normal")
label_mm(fig, LETTERS[1], ROW4 - 6, "(ii)", fontweight="normal")
label_mm(fig, LETTERS[2], ROW4 - 6, "(iii)", fontweight="normal")

ax_e1 = axes_mm(fig, COLUMNS[0], ROW4, WIDTH, HEIGHT)        # firing rate, rank 1, currents
ax_e2 = axes_mm(fig, COLUMNS[1], ROW4, WIDTH, HEIGHT)        # firing rate, ranks
ax_e3 = axes_mm(fig, COLUMNS[2], ROW4, WIDTH, HEIGHT)        # ISI CV, ranks

# --- rank RANK_I0S, one line per constant current
for I0, color in zip(I0S, COLORS_I0):
    rate, _, _ = measures(NETS, f"rank{RANK_I0S}", GS, I0)
    band(ax_e1, GS, rate, color, label=f"$I_0$ = {I0:g} nA")

ax_e1.set_xlabel("Coupling strength $g$ (nA)")
ax_e1.set_ylabel("Firing rate (Hz)")
ax_e1.legend(title="Background input", ncol=2, loc="upper left", title_fontsize=FONT_TINY, fontsize=FONT_TINY, columnspacing=1.0, borderaxespad=0.2)
ax_e1.text(0.5, 1.02, f"structured network ($R$ = {RANK_I0S})", transform=ax_e1.transAxes,
          ha="center", va="bottom", fontsize=FONT_TINY)

# --- one line per rank, dashed: the unstructured network
for rank, color in zip(RANKS, COLORS_RANK):
    rate, _, cv = measures(NETS, f"rank{rank}", GS, I0_RANKS)
    band(ax_e2, GS, rate, color, label=f"$R$ = {rank}")
    band(ax_e3, GS, cv, color, label=f"$R$ = {rank}")
rate, _, cv = measures(NETS, CONN, GS, I0_RANKS)
band(ax_e2, GS, rate, COLORS_I0[-1], ls="--", label=f"unstr.\n($p$ = {CONN[1:]})")
band(ax_e3, GS, cv, COLORS_I0[-1], ls="--", label=f"unstr.\n($p$ = {CONN[1:]})")

ax_e2.set_xlabel("Coupling strength $g$ (nA)")
ax_e2.set_ylabel("Firing rate (Hz)")
ax_e2.legend(title="Connectivity rank", ncol=3, bbox_to_anchor=(0.15, 0.450), loc="upper left", fontsize=FONT_TINY,
            title_fontsize=FONT_TINY, columnspacing=1.0, borderaxespad=0.2, handlelength=1.8)
ax_e2.text(0.5, 1.02, f"structured network, $I_0$ = {I0_RANKS:g} nA", transform=ax_e2.transAxes,
          ha="center", va="bottom", fontsize=FONT_TINY)

ax_e3.set_xlabel("Coupling strength $g$ (nA)")
ax_e3.set_ylabel("ISI CV")
ax_e3.set_ylim(0, None)
ax_e3.legend(title="Connectivity rank", loc="upper right", bbox_to_anchor=(0.55, 1.02),
            title_fontsize=FONT_TINY, fontsize=FONT_TINY, ncol=2, borderaxespad=0.2, handlelength=1.50)
ax_e3.text(0.5, 1.02, f"structured network, $I_0$ = {I0_RANKS:g} nA", transform=ax_e3.transAxes,
          ha="center", va="bottom", fontsize=FONT_TINY)

# --- f and g share the firing-rate axis
rate_low = min(ax_e1.get_ylim()[0], ax_e2.get_ylim()[0])
rate_high = max(ax_e1.get_ylim()[1], ax_e2.get_ylim()[1])
ax_e1.set_ylim(rate_low, rate_high)
ax_e2.set_ylim(rate_low, rate_high)
# =============================================================================
# SAVE
# =============================================================================
save(fig, "supp_figure_1")
report_missing()
