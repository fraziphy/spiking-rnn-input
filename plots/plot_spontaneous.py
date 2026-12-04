"""Main Figure 1: the network and its spontaneous activity (run_spontaneous_activity.sh).

a(i)   the network with its background input and its legend (drawn by common.py)
a(ii)  example connectivity matrices M, unstructured and structured
b      constant current, raster and population rate of one unstructured network
c-e    ISI CV, firing rate and dimensionality versus coupling, one line per constant current
f      dimensionality versus coupling, one line per connectivity rank

Lines are means over networks with the band of common.band. Every data file
that was not found is printed at the end.

The sweep does not keep spikes, so the spikes of panel b are simulated here the
first time the script runs (1 s of transient and 250 ms, one network) and kept
in data/raster/. They are the start of the sweep's 10-s recording of that
network (same initial state and transient). The ISI CV written in panel b is
the one of the sweep's file, from the full recording.

The script is written panel by panel. Every axes is created by one line,
    ax = axes_mm(fig, left, top, width, height)
with the position of its top left corner and its size in mm, so a panel is
moved, resized or restyled without touching the others.
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt

from common import (G_LISTS, FONT, FONT_SMALL, FONT_TINY, figure, axes_mm, label_mm, text_mm,
                    load, network, band, save, report_missing, drawing_mm, draw_network, draw_projections, draw_neuron)
from snn import store
from snn.model import build_network, initial_state, simulate
from snn.params import N

from matplotlib.patches import FancyArrowPatch

# --- values of the sweep (keep in step with run_spontaneous_activity.sh)
NETS = range(5)
GS = G_LISTS["G18"]
CONN = "p0.1"
I0S = [1.6, 1.7, 1.8, 1.9, 2.0]                 # nA
RANKS = [1, 2, 3, 5, 10, 20, 50]
I0_RANKS = 2.0                                  # nA, constant current of the rank sweep
OPTIONS = {"transient": 1000.0, "duration": 10000.0, "kernel": 5.0,
           "pr_windows": [10000.0], "pr_bins": []}      # the script's other arguments

# --- the example network of the raster
RASTER = {"net": 0, "conn": CONN, "g": 1.0, "I0": 1.8}
T_RASTER = 50.0                                # ms
T_PRE = 10.0                                    # ms drawn before the step of the input
BIN = 2.0                                       # ms, bins of the population rate

# --- the example matrices
N_SHOW = 25                                     # neurons
EXAMPLES = {"p": (0.1, 0.9), "rank": (1, 2)}    # the two examples of each kind

UNSTRUCTURED = f"unstructured network ($p$ = {CONN[1:]})"
BLUE = "#0059b3"


# =============================================================================
# DATA
# =============================================================================

def spontaneous(net, conn, g, I0, key):
    """One array of a file of simulate_spontaneous.py, or NaN if the file is missing."""
    if g == 0:                                  # no coupling: the file of the unstructured network
        conn = CONN
    value = load("spontaneous", {**network(net, conn, g, I0), **OPTIONS}, key)
    return np.nan if np.isscalar(value) and np.isnan(value) else value


def measures(nets, conn, gs, I0):
    """Mean firing rate (Hz), dimensionality and mean ISI CV, arrays (nets, gs).
    The means are over neurons; neurons without a CV (too few spikes) are left out."""
    rate = np.array([[np.mean(spontaneous(net, conn, g, I0, "rates")) for g in gs] for net in nets])
    pr = np.array([[np.ravel(spontaneous(net, conn, g, I0, "pr"))[0] for g in gs] for net in nets])
    cv = np.full((len(nets), len(gs)), np.nan)
    for i, net in enumerate(nets):
        for j, g in enumerate(gs):
            values = spontaneous(net, conn, g, I0, "cv")
            if np.ndim(values) > 0 and np.isfinite(values).any():
                cv[i, j] = np.nanmean(values)
    return rate, pr, cv


def raster_spikes():
    """(times, neurons) of the first T_RASTER ms after the transient of the example
    network, the start of the recording of simulate_spontaneous.py; simulated on
    every run, nothing is saved."""
    print("simulating the spikes of panel b (nothing is saved)", flush=True)
    args = argparse.Namespace(**RASTER)
    net = build_network(args)
    _, state = simulate(net, initial_state(args.net, 0, args.I0), None, OPTIONS["transient"])
    (times, neurons), _ = simulate(net, state, None, T_RASTER)
    return times, neurons


def example_matrix(rng, kind, value, n=N_SHOW):
    """M of snn.model.build_connectivity for a network of n neurons."""
    off_diagonal = ~np.eye(n, dtype=bool)
    M = np.zeros((n, n))
    if kind == "p":
        mask = off_diagonal & (rng.random((n, n)) < value)
        M[mask] = rng.normal(0.0, 1.0 / np.sqrt(n * value), mask.sum())
    else:
        w = (rng.standard_normal((n, value)) @ rng.standard_normal((n, value)).T)[off_diagonal]
        M[off_diagonal] = w / (w.std() * np.sqrt(n))
    return M


# =============================================================================
# FIGURE: 180 mm wide, 113 mm high; all positions below in mm from the top left
# =============================================================================
fig = figure("double", 111, layout="none")

# =============================================================================
# PANEL a(i): the network with its background input and its legend (drawn by common.py)
# =============================================================================
label_mm(fig, 4, 2, r"$\mathbf{a}$(i)", fontweight="normal")
NET_CENTRE, NET_DIAMETER = (36.5, 24.0), 23.5   # mm: the network
STEP_LEFT, STEP_WIDTH, STEP_HEIGHT = 7.0, 6.5, 4.0          # mm: the step of the background input
STEP_COLOR = "#1f4e9c"
DOTS = dict(lw=0.5, dashes=(1, 1.6), head=1.2)  # style of the dotted arrows
Y_LEGEND = [39.5, 42.7, 45.9, 49.1, 52.3]       # mm: tops of the five lines of the legend
X_SYMBOL, X_TEXT = 15.0, 18.0                   # mm: centre of the two symbols, left of their text

ax_draw = drawing_mm(fig)
neurons, r_neuron = draw_network(ax_draw, NET_CENTRE, NET_DIAMETER)

# --- the background input: a step of height I0, fanning out to the network
y_mid = NET_CENTRE[1]
low, high = y_mid + STEP_HEIGHT / 2, y_mid - STEP_HEIGHT / 2
ax_draw.plot([STEP_LEFT, STEP_LEFT + 1.2, STEP_LEFT + 1.2, STEP_LEFT + STEP_WIDTH], [low, low, high, high],
             color=STEP_COLOR, lw=1.0, solid_joinstyle="miter")
ax_draw.add_patch(FancyArrowPatch((STEP_LEFT + 2.4, low), (STEP_LEFT + 2.4, high), arrowstyle="<->",
                                  mutation_scale=4, lw=0.4, color="k", shrinkA=0, shrinkB=0))
ax_draw.text(STEP_LEFT + 2.9, y_mid, "$I_0$", ha="left", va="center", fontsize=FONT_SMALL)
ax_draw.text(STEP_LEFT + STEP_WIDTH / 2, high - 1.5, "Background\ninput", ha="center", va="bottom",
             fontsize=FONT, linespacing=1.0)
fan_start, fan_x = (STEP_LEFT + STEP_WIDTH + 1.0, y_mid), NET_CENTRE[0] - NET_DIAMETER / 2 - 1.0
draw_projections(ax_draw, [(fan_start, (fan_x, y_mid + dy), "k")
                           for dy in np.array([-0.36, -0.14, 0.04, 0.2, 0.36]) * NET_DIAMETER], **DOTS)

# --- the connectivity: a dotted arrow from one connection up to its formula
draw_projections(ax_draw, [(NET_CENTRE + np.array([0.30, -0.27]) * NET_DIAMETER,
                            NET_CENTRE + np.array([0.34, -0.55]) * NET_DIAMETER, "k")], **DOTS)
ax_draw.text(NET_CENTRE[0] + 0.34 * NET_DIAMETER, NET_CENTRE[1] - 0.59 * NET_DIAMETER,
             r"$J_{ij} = g\,M_{ij}$", ha="center", va="bottom", fontsize=FONT_SMALL)

# --- the legend: two drawn symbols and three variables
draw_neuron(ax_draw, (X_SYMBOL, Y_LEGEND[0] + 0.9), 1.1)
ax_draw.add_patch(FancyArrowPatch((X_SYMBOL - 4.5, Y_LEGEND[1] + 0.9), (X_SYMBOL + 1.5, Y_LEGEND[1] + 0.9),
                                  arrowstyle="-|>", mutation_scale=5, lw=0.6, color="k", shrinkA=0,
                                  shrinkB=0))
text_mm(fig, X_TEXT, Y_LEGEND[0], "LIF neuron", fontsize=FONT_TINY)
text_mm(fig, X_TEXT, Y_LEGEND[1], "synaptic connection", fontsize=FONT_TINY)
text_mm(fig, X_SYMBOL, Y_LEGEND[2], "$J$:   connectivity matrix", fontsize=FONT_TINY)
text_mm(fig, X_SYMBOL, Y_LEGEND[3], "$g$:   coupling strength", fontsize=FONT_TINY)
text_mm(fig, X_SYMBOL, Y_LEGEND[4], "$I_0$:   constant input current", fontsize=FONT_TINY)

# =============================================================================
# PANEL a(ii): example connectivity matrices
# =============================================================================
S = -4.0        # mm, shift of the whole a(ii) block; negative moves it left
label_mm(fig, 59 + S, 2, "(ii)", fontweight="normal")

rng = np.random.default_rng(13)
M_p_top, M_p_bottom = (example_matrix(rng, "p", value) for value in EXAMPLES["p"])
M_r_top, M_r_bottom = (example_matrix(rng, "rank", value) for value in EXAMPLES["rank"])
vmax = np.percentile(np.abs(np.concatenate([M_p_top, M_p_bottom, M_r_top, M_r_bottom], axis=None)), 99)

M_SIZE = 16.0                                   # mm, side of a matrix
M_TOPS = [19.5, 38.0]                           # mm, tops of the two rows of matrices
ax_a2_p_top = axes_mm(fig, 73.5 + S, M_TOPS[0], M_SIZE, M_SIZE)         # unstructured, first p
ax_a2_p_bottom = axes_mm(fig, 73.5 + S, M_TOPS[1], M_SIZE, M_SIZE)      # unstructured, second p
ax_a2_r_top = axes_mm(fig, 106.5 + S, M_TOPS[0], M_SIZE, M_SIZE)        # structured, first rank
ax_a2_r_bottom = axes_mm(fig, 106.5 + S, M_TOPS[1], M_SIZE, M_SIZE)     # structured, second rank
ax_a2_bar = axes_mm(fig, 125 + S, 24.75, 1.5, 24.0)     # colorbar

matrices = [(ax_a2_p_top, M_p_top, f"p = {EXAMPLES['p'][0]:g}"),
            (ax_a2_p_bottom, M_p_bottom, f"p = {EXAMPLES['p'][1]:g}"),
            (ax_a2_r_top, M_r_top, f"R = {EXAMPLES['rank'][0]:g}"),
            (ax_a2_r_bottom, M_r_bottom, f"R = {EXAMPLES['rank'][1]:g}")]
for ax, M, name in matrices:
    image = ax.imshow(M, cmap="PiYG", vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(visible=True, linewidth=0.5, color="0.4")
    ax.text(-0.07, 0.62, rf"$\mathbf{{{name}}}$", transform=ax.transAxes, ha="right",
            va="center", fontsize=FONT_SMALL)
    ax.text(-0.07, 0.38, "$J = g$ ×", transform=ax.transAxes, ha="right", va="center",
            fontsize=FONT_SMALL)
    ax.plot([-0.52, -0.07], [0.53, 0.53], transform=ax.transAxes, color="k", lw=0.5,
        clip_on=False)

bar_M = fig.colorbar(image, cax=ax_a2_bar)
bar_M.set_label("$M_{ij}$", fontsize=FONT_SMALL, labelpad=1)
bar_M.ax.tick_params(labelsize=FONT_TINY, length=1.5)
bar_M.outline.set_linewidth(0.5)

# headers: title, definition and symbols of each kind of connectivity
text_mm(fig, 78.5 + S, 3, "Unstructured network ($R$=$N$)", ha="center", fontsize=FONT_SMALL)
text_mm(fig, 78.5 + S, 8.7, r"$M_{ij}$ ~ $\mathcal{N}(0,\ 1/Np)$", ha="center", va="center",
        fontsize=FONT_SMALL)
text_mm(fig, 78.5 + S, 12.3, "$R$: connectivity rank\n" "$p$: connection probability\n$N$: number of neurons", ha="center",
        fontsize=FONT_TINY, linespacing=1.3)
text_mm(fig, 111.5 + S, 3, "Structured network ($p$=1)", ha="center", fontsize=FONT_SMALL)
text_mm(fig, 111.5 + S, 8.7, r"$M_{ij} = (RN)^{-1/2} \sum_{r=1}^{R} m_i^{(r)} n_j^{(r)}$", ha="center",
        va="center", fontsize=FONT_SMALL)
text_mm(fig, 111.5 + S, 12.4, r"$m_i^{(r)}, n_j^{(r)}$ ~ $\mathcal{N}(0, 1)$",
        ha="center", fontsize=FONT_TINY, linespacing=1.3)
text_mm(fig, 98 + S, 55.5, r"Var$(J_{ij}) = g^2/N$ for all $p$ and $R$", ha="center", fontsize=FONT_TINY)

# =============================================================================
# PANEL b: step of the input, raster and population rate
# =============================================================================
label_mm(fig, 133, 2, "b")

# the three axes share the time axis: 31 mm for the T_RASTER ms after the step;
# the input axes also shows T_PRE ms before it, so it starts further left
B_LEFT, B_WIDTH = 146.0, 31.0
pre_mm = B_WIDTH * T_PRE / T_RASTER
ax_b_input = axes_mm(fig, B_LEFT - pre_mm, 6, B_WIDTH + pre_mm, 4.5)
ax_b_raster = axes_mm(fig, B_LEFT, 12.5, B_WIDTH, 26)
ax_b_hist = axes_mm(fig, B_LEFT, 40.5, B_WIDTH, 8)

times, neurons = raster_spikes()
cv = spontaneous(RASTER["net"], RASTER["conn"], RASTER["g"], RASTER["I0"], "cv")   # 10-s recording
have_cv = np.ndim(cv) > 0
cv_text = f"{np.nanmean(cv):.2f} ± {np.nanstd(cv):.2f}" if have_cv else "n/a"

# --- input: zero before t = 0, then the constant current
t_input = np.array([-T_PRE, 0, 0, T_RASTER])
y_input = np.array([0, 0, 1, 1])
ax_b_input.plot(t_input, y_input, color=BLUE, lw=0.8)
x_arrow = 2                                    # ms, position of the double arrow
ax_b_input.annotate("", xy=(x_arrow, 1.0), xytext=(x_arrow, -0.05),
                    arrowprops=dict(arrowstyle="<->", color="k", lw=0.4, shrinkA=0, shrinkB=0,
                                    mutation_scale=4))
ax_b_input.text(x_arrow + 1.25, 0.45, f"$I_0$ = {RASTER['I0']:g} nA", va="center", fontsize=FONT_TINY)
# ax_b_input.text(T_RASTER, -0.05, f"ISI CV = {cv_text}", ha="right", va="center", fontsize=FONT_TINY)
ax_b_input.text(T_RASTER / 2, 1.5, f"{UNSTRUCTURED}, $g$ = {RASTER['g']:g} nA", ha="center",
                va="bottom", fontsize=FONT_TINY)
ax_b_input.set_xlim(-T_PRE, T_RASTER)
ax_b_input.set_ylim(-0.1, 1.3)
ax_b_input.axis("off")

# --- raster
ax_b_raster.plot(times, neurons, ".", color="k", ms=1.2, mew=0, alpha=0.6)
ax_b_raster.set_xlim(0, T_RASTER)
ax_b_raster.set_ylim(0, N)
ax_b_raster.set_yticks([250, 500, 750, 1000])
ax_b_raster.set_ylabel("Neuron")
ax_b_raster.tick_params(axis="x", labelbottom=False, length=0)
ax_b_raster.spines["bottom"].set_visible(False)

# --- population rate
bin_edges = np.arange(0, T_RASTER + BIN, BIN)
rate_hz = np.histogram(times, bin_edges)[0] / (BIN / 1000.0) / N
ax_b_hist.bar(bin_edges[:-1], rate_hz, width=BIN * 0.9, align="edge", color="0.55", lw=0)
ax_b_hist.set_xlim(0, T_RASTER)
ax_b_hist.set_xlabel("Time (ms)")
ax_b_hist.set_ylabel("Firing\nRate (Hz)")
fig.align_ylabels([ax_b_raster, ax_b_hist])
for ax in (ax_b_raster, ax_b_hist):
    ax.yaxis.label.set_verticalalignment("top")
    ax.yaxis.set_label_coords(-0.32, 0.5)

if have_cv:
    print(f"panel b (net {RASTER['net']}, g = {RASTER['g']:g} nA, I0 = {RASTER['I0']:g} nA): "
          f"ISI CV = {np.nanmean(cv):.3f} +- {np.nanstd(cv):.3f} (mean +- s.d. over the "
          f"{np.isfinite(cv).sum()} neurons with a CV)")

# =============================================================================
# PANELS c, d, e: ISI CV, firing rate and dimensionality versus coupling, one line per
# constant current;  PANEL f: dimensionality versus coupling, one line per connectivity rank
# =============================================================================
ROW2, ROW2_HEIGHT = 70.0, 31.0                  # mm, top and height of the four axes
COLUMNS, WIDTH = [13.0, 58.0, 102.5, 146.5], 30.5           # mm, left edges and width of the axes
LETTERS = [4.0, 48.5, 93.5, 137.5]              # mm, left of the panel letters
for left, letter in zip(LETTERS, "cdef"):
    label_mm(fig, left, ROW2 - 6, letter)
ax_c = axes_mm(fig, COLUMNS[0], ROW2, WIDTH, ROW2_HEIGHT)   # ISI CV
ax_d = axes_mm(fig, COLUMNS[1], ROW2, WIDTH, ROW2_HEIGHT)   # firing rate
ax_e = axes_mm(fig, COLUMNS[2], ROW2, WIDTH, ROW2_HEIGHT)   # dimensionality
ax_f = axes_mm(fig, COLUMNS[3], ROW2, WIDTH, ROW2_HEIGHT)   # dimensionality, ranks

blues = plt.cm.Blues(np.linspace(0.35, 0.95, len(I0S)))
for I0, color in zip(I0S, blues):
    rate, pr, cv = measures(NETS, CONN, GS, I0)
    band(ax_c, GS, cv, color, label=f"$I_0$ = {I0:g} nA")
    band(ax_d, GS, rate, color, label=f"$I_0$ = {I0:g} nA")
    band(ax_e, GS, pr, color, label=f"$I_0$ = {I0:g} nA")

ax_c.set_xlabel("Coupling strength $g$ (nA)")
ax_c.set_ylabel("Inter-spike interval CV")
ax_c.set_ylim(0, None)
ax_c.legend(title="Background input", title_fontsize=FONT_TINY, loc="lower right", fontsize=FONT_TINY,
            borderaxespad=0.2)


ax_d.set_xlabel("Coupling strength $g$ (nA)")
ax_d.set_ylabel("Firing rate (Hz)")
low, high = ax_d.get_ylim()
ax_d.set_ylim(low, high + 0.15 * (high - low))    # 15% more room above the curves
ax_d.legend(title="Background input", title_fontsize=FONT_TINY, ncol=2, loc="upper left", fontsize=FONT_TINY, columnspacing=1.0, borderaxespad=0.2)

ax_e.set_xlabel("Coupling strength $g$ (nA)")
ax_e.set_ylabel("Dimensionality of activity")
ax_e.legend(title="Background input", title_fontsize=FONT_TINY, loc="lower center", fontsize=FONT_TINY, bbox_to_anchor=(0.5, -0.02))

# the three panels show the same network: its name once above each
for ax in (ax_c, ax_d, ax_e):
    ax.text(0.5, 1.02, UNSTRUCTURED, transform=ax.transAxes, ha="center", va="bottom", fontsize=FONT_SMALL)

greys = plt.cm.Greys(np.linspace(0.3, 1.0, len(RANKS)))
for rank, color in zip(RANKS, greys):
    _, pr, _ = measures(NETS, f"rank{rank}", GS, I0_RANKS)
    band(ax_f, GS, pr, color, label=f"$R$ = {rank}")
_, pr, _ = measures(NETS, CONN, GS, I0_RANKS)
band(ax_f, GS, pr, blues[-1], ls=":", label=f"unstr.\n($p$ = {CONN[1:]})")

ax_f.set_xlabel("Coupling strength $g$ (nA)")
ax_f.set_ylabel("Dimensionality of activity")
ax_f.legend(title="Connectivity rank", bbox_to_anchor=(1, 1.01), loc="upper right", title_fontsize=FONT_TINY, fontsize=FONT_TINY,
            ncol=3, borderaxespad=0.2, handlelength=1.04, handletextpad=0.3, columnspacing=1.3,
            labelspacing=0.3)
ax_f.text(0.5, 1.02, f"structured network, $I_0$ = {I0_RANKS:g} nA", transform=ax_f.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)

# --- e and f share the dimensionality axis, with room above the curves for the legend of f
PR_HEADROOM = 1.35
top_pr = PR_HEADROOM * max(ax_e.get_ylim()[1], ax_f.get_ylim()[1])
ax_e.set_ylim(0, top_pr)
ax_f.set_ylim(0, top_pr)

# =============================================================================
# SAVE
# =============================================================================
save(fig, "main_figure_1")
report_missing()
