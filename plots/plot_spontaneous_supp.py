"""Supplementary Figure 1: spontaneous activity (run_spontaneous_activity.sh).

a          spikes of one neuron of an unstructured network for increasing coupling
b(i)-(iii) dimensionality versus coupling: for different recording times, the same
           curves divided by their maximum, and for different bins of the spike counts
           (and the rate filter), divided by their maximum; one plot in each row, in the
           fourth column
c(i)-(iii) firing rate, dimensionality and ISI CV versus coupling, one line per
           connection probability
d(i)-(iii) ISI CV, firing rate and dimensionality versus coupling, one line per
           connectivity rank; dotted: the unstructured network

Lines are means over networks with the band of common.band. Every data file
that was not found is printed at the end.

Without coupling (g = 0) the connectivity plays no role, so the sweep ran g = 0
only for the unstructured network p = 0.1; that file is the g = 0 point of every
other connectivity (same network id, same constant current).

The sweep does not keep spikes, so the spikes of panel a are simulated on every
run (one network, 1 s of transient and T_TRAIN ms for each coupling of G_TRAINS);
nothing is saved.

The script is written panel by panel. Every axes is created by one line,
    ax = axes_mm(fig, left, top, width, height)
with the position of its top left corner and its size in mm. The figure has three
rows and four columns: panel a spans the first three columns of row 1, panels c and
d the first three columns of rows 2 and 3, and panel b the fourth column.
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
I0_RANKS = 1.6                                  # nA, constant current of the rank sweep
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

# --- the four columns (mm): left edge of the axes, their width, panel letters; the three rows
COLUMNS = [13.0, 58.0, 102.5, 146.5]
WIDTH = 30.5
LETTERS = [4.0, 48.5, 93.5, 137.5]
HEIGHT = 27.0
ROWS = [9.0, 55.0, 101.0]                        # mm, top of the axes of each row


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
# FIGURE: 180 mm wide, 132 mm high; all positions below in mm from the top left
# =============================================================================
fig = figure("double", 138, layout="none")

# =============================================================================
# PANEL a: spikes of one neuron, one row per coupling
# =============================================================================
label_mm(fig, 4, 2, "a")

A_LEFT, A_WIDTH = 21.0, 92.0                    # mm, the rows share the time axis
A_TOP, A_ROW, A_GAP = ROWS[0], 4.5, 1.1         # mm, top of the first row, row height, gap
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
    cv_text = f"ISI CV = {isi.std() / isi.mean():.2f}" if train.size >= n_min else "ISI CV: n/a"
    ax.text(1.02, 0.5, cv_text, transform=ax.transAxes, ha="left", va="center", fontsize=FONT_TINY)
    print(f"panel a: g = {g:g} nA, neuron {NEURON}: {train.size} spikes in {T_TRAIN:g} ms, {cv_text}")
    if ax is not axes_a[-1]:
        ax.tick_params(axis="x", labelbottom=False, length=0)
        ax.spines["bottom"].set_visible(False)
axes_a[-1].set_xlabel("Time (ms)")
axes_a[0].text(0.5, 1.25, f"one neuron, {UNSTRUCTURED}, $I_0$ = {TRAIN['I0']:g} nA",
               transform=axes_a[0].transAxes, ha="center", va="bottom", fontsize=FONT_SMALL)

# =============================================================================
# PANEL b: dimensionality for different recording times, (i) absolute and (ii) normalized,
# and (iii) for different bins of the spike counts; one plot per row, in the fourth column
# =============================================================================
for top, name in zip(ROWS, ("(i)", "(ii)", "(iii)")):
    label_mm(fig, LETTERS[3], top - 6 if top > ROWS[0] else 2, rf"$\mathbf{{b}}${name}", fontweight="normal")
ax_b1 = axes_mm(fig, COLUMNS[3], ROWS[0], WIDTH, HEIGHT)    # recording times, absolute
ax_b2 = axes_mm(fig, COLUMNS[3], ROWS[1], WIDTH, HEIGHT)    # recording times, normalized
ax_b3 = axes_mm(fig, COLUMNS[3], ROWS[2], WIDTH, HEIGHT)    # bins, normalized

pr_time, pr_counts = time_resolved(NETS, CONN, GS, I0_TIME)

# --- recording times (dimensionality of the filtered rates)
for k, (window, color) in enumerate(zip(WINDOWS, COLORS_TIME)):
    band(ax_b1, GS, pr_time[:, :, k], color, label=f"{window / 1000:g} s")
    band(ax_b2, GS, normalized(pr_time[:, :, k]), color, label=f"{window / 1000:g} s")

ax_b1.set_ylabel("Dimensionality of activity")
ax_b1.set_ylim(0, None)
ax_b1.set_ylim(0, 1.3 * ax_b1.get_ylim()[1])    # room above the curves for the legend
ax_b1.legend(title="Recording time", ncol=4, loc="upper center", fontsize=FONT_TINY,
             title_fontsize=FONT_TINY, columnspacing=0.6, borderaxespad=0.2, handlelength=1.0,
             handletextpad=0.4, labelspacing=0.2)

ax_b2.set_ylabel("Normalized dimensionality")
ax_b2.set_ylim(0, 1.05)
ax_b2.legend(title="Recording time", ncol=3, loc="lower right", fontsize=FONT_TINY,       # also of b(i)
             title_fontsize=FONT_TINY, columnspacing=0.8, borderaxespad=0.2, handlelength=1.2,
             labelspacing=0.2)

# --- bins of the spike counts, whole recording; dashed: the filtered rates
for k, (width, color) in enumerate(zip(BINS, COLORS_BIN)):
    band(ax_b3, GS, normalized(pr_counts[:, :, k, -1]), color, label=f"{width:g} ms")
band(ax_b3, GS, normalized(pr_time[:, :, -1]), "k", ls="--",
     label=f"rate filter,\n{OPTIONS['kernel']:g} ms")

ax_b3.set_ylabel("Normalized dimensionality")
ax_b3.set_ylim(0, 1.05)
ax_b3.legend(title="Bin of the spike counts", ncol=2, loc="lower right", fontsize=FONT_TINY,
             title_fontsize=FONT_TINY, columnspacing=0.8, borderaxespad=0.2, handlelength=1.5,
             labelspacing=0.2)

for ax in (ax_b1, ax_b2, ax_b3):
    ax.set_xlabel("Coupling strength $g$ (nA)")
    ax.text(0.5, 1.02, f"{UNSTRUCTURED},\n$I_0$ = {I0_TIME:g} nA", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=FONT_SMALL, linespacing=1.1)

# =============================================================================
# PANEL c: connection probability. (i) ISI CV, (ii) firing rate, (iii) dimensionality
# =============================================================================
ROW2 = ROWS[1]
label_mm(fig, LETTERS[0], ROW2 - 6, r"$\mathbf{c}$(i)", fontweight="normal")
label_mm(fig, LETTERS[1], ROW2 - 6, "(ii)", fontweight="normal")
label_mm(fig, LETTERS[2], ROW2 - 6, "(iii)", fontweight="normal")
ax_c1 = axes_mm(fig, COLUMNS[0], ROW2, WIDTH, HEIGHT)       # ISI CV
ax_c2 = axes_mm(fig, COLUMNS[1], ROW2, WIDTH, HEIGHT)       # firing rate
ax_c3 = axes_mm(fig, COLUMNS[2], ROW2, WIDTH, HEIGHT)       # dimensionality

for p, color in zip(PS, COLORS_P):
    rate, pr, cv = measures(NETS, f"p{p:g}", GS, I0_PS)
    band(ax_c1, GS, cv, color, label=f"$p$ = {p:g}")
    band(ax_c2, GS, rate, color, label=f"$p$ = {p:g}")
    band(ax_c3, GS, pr, color, label=f"$p$ = {p:g}")

ax_c1.set_xlabel("Coupling strength $g$ (nA)")
ax_c1.set_ylabel("Inter-spike interval CV")
ax_c1.set_ylim(0, None)
ax_c1.legend(title="Connection probability", title_fontsize=FONT_TINY, loc="lower right", fontsize=FONT_TINY, borderaxespad=0.2)
ax_c1.text(0.5, 1.02, f"unstructured network, $I_0$ = {I0_PS:g} nA", transform=ax_c1.transAxes,
           ha="center", va="bottom", fontsize=FONT_SMALL)

ax_c2.set_xlabel("Coupling strength $g$ (nA)")
ax_c2.set_ylabel("Firing rate (Hz)")
ax_c2.legend(title="Connection probability", title_fontsize=FONT_TINY, loc="upper left", bbox_to_anchor=(0.05, 0.80), fontsize=FONT_TINY, borderaxespad=0.2)
ax_c2.text(0.5, 1.02, f"unstructured network, $I_0$ = {I0_PS:g} nA", transform=ax_c2.transAxes,
           ha="center", va="bottom", fontsize=FONT_SMALL)

ax_c3.set_xlabel("Coupling strength $g$ (nA)")
ax_c3.set_ylabel("Dimensionality of activity")
ax_c3.set_ylim(0, None)
ax_c3.legend(title="Connection probability", title_fontsize=FONT_TINY, loc="lower right", fontsize=FONT_TINY, borderaxespad=0.2)
ax_c3.text(0.5, 1.02, f"unstructured network, $I_0$ = {I0_PS:g} nA", transform=ax_c3.transAxes,
           ha="center", va="bottom", fontsize=FONT_SMALL)

# =============================================================================
# PANEL d: connectivity rank at a weak and at a strong coupling. One dot per network; line:
# median over the networks; on the right, the unstructured network (dotted: its median).
# (i) ISI CV, (ii) firing rate, (iii) dimensionality
# =============================================================================
ROW3 = ROWS[2]
label_mm(fig, LETTERS[0], ROW3 - 6, r"$\mathbf{d}$(i)", fontweight="normal")
label_mm(fig, LETTERS[1], ROW3 - 6, "(ii)", fontweight="normal")
label_mm(fig, LETTERS[2], ROW3 - 6, "(iii)", fontweight="normal")

ax_d1 = axes_mm(fig, COLUMNS[0], ROW3, WIDTH, HEIGHT)        # ISI CV
ax_d2 = axes_mm(fig, COLUMNS[1], ROW3, WIDTH, HEIGHT)        # firing rate
ax_d3 = axes_mm(fig, COLUMNS[2], ROW3, WIDTH, HEIGHT)        # dimensionality

G_RANKS = [0.1, 6.0]                            # nA, the weak and the strong coupling (taken from GS)
COLORS_G = ["#74c476", "#00441b"]               # light and dark green: weak and strong coupling
D_SHIFT = 0.17                                  # the two couplings stand side by side in each column
D_CONNS = [f"rank{rank}" for rank in RANKS] + [CONN]
x_ranks, x_unstructured = np.arange(len(RANKS)), len(RANKS) + 0.9

for g_wanted, color, shift in zip(G_RANKS, COLORS_G, (-D_SHIFT, D_SHIFT)):
    g = min(GS, key=lambda value: abs(value - g_wanted))
    # arrays (connectivities, networks) of the three quantities at this coupling
    rate, pr, cv = (np.array(values) for values in zip(*[[quantity[:, 0] for quantity in measures(NETS, conn, [g], I0_RANKS)]
                                                         for conn in D_CONNS]))
    for ax, values, name in ((ax_d1, cv, "ISI CV"), (ax_d2, rate, "firing rate"), (ax_d3, pr, "dimensionality")):
        median = np.array([np.nanmedian(v) if np.isfinite(v).any() else np.nan for v in values])
        for x, v in zip([*x_ranks, x_unstructured], values):
            ax.plot(np.full(v.size, x + shift), v, "o", ms=2.0, color=color, alpha=0.45, mew=0, zorder=2)
        ax.plot(x_ranks + shift, median[:-1], color=color, lw=1.1, zorder=3)
        ax.plot([x_unstructured + shift - 0.3, x_unstructured + shift + 0.3], [median[-1]] * 2, color=color, lw=1.6,
                zorder=3, solid_capstyle="butt")
        ax.axhline(median[-1], color=color, lw=0.5, ls=":", zorder=1)
        print(f"panel d, {name}, g = {g:g} nA, median over networks: "
              + ", ".join(f"R={rank}: {m:.3g}" for rank, m in zip(RANKS, median[:-1])) + f", unstructured: {median[-1]:.3g}")

for ax, ylabel in ((ax_d1, "Inter-spike interval CV"), (ax_d2, "Firing rate (Hz)"), (ax_d3, "Dimensionality of activity")):
    ax.set_xticks([*x_ranks, x_unstructured], [str(rank) for rank in RANKS] + ["unstr."])
    ax.tick_params(axis="x", labelsize=FONT_SMALL)
    ax.set_xlim(-0.6, x_unstructured + 0.7)
    ax.set_xlabel("Connectivity rank $R$", x=0.42)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, None)
    ax.text(0.5, 1.02, f"structured network, $I_0$ = {I0_RANKS:g} nA", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=FONT_SMALL)

# --- the legends, once, in a strip above the data of (i): the couplings at the left, the marks at the right
D_HEADROOM = 0.40                               # share of the y range of (i) added on top for the legends
top = ax_d1.get_ylim()[1]
ticks = [tick for tick in ax_d1.get_yticks() if 0 <= tick <= top]
ax_d1.set_ylim(0, (1 + D_HEADROOM) * top)
ax_d1.set_yticks(ticks)
legend_g = ax_d1.legend(handles=[plt.Line2D([], [], color=color, lw=1.1, marker="o", ms=2.5, mew=0, label=f"{g:g} nA")
                                 for g, color in zip(G_RANKS, COLORS_G)],
                        title="Coupling $g$", loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=FONT_TINY,
                        title_fontsize=FONT_TINY, borderaxespad=0.2, handlelength=1.4, handletextpad=0.4,
                        labelspacing=0.25)
ax_d1.add_artist(legend_g)
ax_d1.legend(handles=[plt.Line2D([], [], color="0.4", ls="none", marker="o", ms=2.5, mew=0, alpha=0.6, label="one network"),
                      plt.Line2D([], [], color="0.4", lw=1.1, label=f"median ({len(NETS)} networks)"),
                      plt.Line2D([], [], color="0.4", lw=0.5, ls=":", label="unstructured median")],
             loc="upper left", bbox_to_anchor=(0.42, 1.0), fontsize=FONT_TINY, borderaxespad=0.2, handlelength=1.4,
             handletextpad=0.4, labelspacing=0.25)
# =============================================================================
# SAVE
# =============================================================================
save(fig, "supp_figure_1")
report_missing()
