"""Main Figure 2: frequency response (run_frequency_response_profile.sh), the
encoding R^2 of single sinusoids, 4-160 Hz.

a   input -> SRNN -> evoked spikes -> decoder -> reconstruction. The drawings
    are added by hand; printed here are the 12-Hz input, the input with its
    reconstruction on one held-out trial, and the text of the stages
b   frequency-response profiles of the unstructured network stacked by coupling,
    coloured by their resonance index (the colour scale of e); dashed: the
    stretched-exponential fit of the mean profile
c   profiles for different input amplitudes, (i) at a low and (ii) at a high coupling
d   under c(i): profiles at one coupling for different connectivity ranks
e   under c(ii), the size of d: heatmap of the resonance index over coupling and
    connectivity rank

Resonance index: for every network realization the profile R^2(f) is fitted
with a stretched exponential F(f) = a exp(-(f/f0)^beta) + c, and
P = sqrt(mean_f (R^2(f) - F(f))^2); P is then averaged over the realizations.

Colour scale of P: piecewise linear, with two breaks at the P of the
unstructured network at the couplings G_BREAKS, so that each of the three
ranges of P takes one third of the colormap. The breaks are printed.

Without coupling (g = 0) the connectivity plays no role: the files of the
unstructured network at g = 0 are the g = 0 point of every connectivity.

The sweep deletes the spikes, so the example of panel a is simulated here on
every run, starting from the transient states saved by the sweep for that
network (data/transient/); the readout is trained on all outer folds but the
first and applied to the first. Nothing is saved in data/. While adjusting the
layout, SIMULATE_EXAMPLE = False skips it (only the input is then drawn).

The three slow steps are shared among N_WORKERS processes: reading the
accuracies, fitting the profiles (resonance index) and simulating the trials
of the example. The results do not depend on N_WORKERS.

The script is written panel by panel. Every axes is created by one line,
    ax = axes_mm(fig, left, top, width, height)
with the position of its top left corner and its size in mm. Every data file
that was not found is printed at the end.
"""
import argparse
import multiprocessing
import os

N_WORKERS = 32                                  # processes; 1: no parallel work
if N_WORKERS > 1:                               # one numerical thread per process, as in the sweep
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):    # scripts;
        os.environ[variable] = "1"              # must be set before numpy is imported

import numpy as np                              # noqa: E402
import matplotlib.pyplot as plt                 # noqa: E402
from matplotlib.colors import FuncNorm, ListedColormap      # noqa: E402
from scipy.optimize import least_squares        # noqa: E402

from common import (G_LISTS, MISSING, FONT, FONT_SMALL, FONT_TINY, figure, axes_mm, label_mm,
                    text_mm, network, decoded, save, report_missing, drawing_mm, draw_network,
                    draw_spikes, draw_projections, draw_neuron)

from matplotlib.patches import FancyArrowPatch

from snn import store
from snn.inputs import parse_spec, make_signal
from snn.model import build_network, simulate, make_rng
from snn.params import dt, t_stim, n_inner, n_outer
from snn.readout import rates_from_spikes, split_fold, choose_lambda

# --- values of the sweep (keep in step with run_frequency_response_profile.sh)
NETS = range(5)
GS = [0.0] + G_LISTS["G16"]                     # nA; g = 0 is shared by all connectivities
RANKS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
UNSTRUCTURED = "p0.1"
I0 = 1.6                                        # nA
A = 0.3                                         # nA, amplitude of the main sweep
FREQS = np.arange(4, 161, 2)                    # Hz

# --- panel a: the example
SIMULATE_EXAMPLE = True                         # False: skip the simulation of the example
EXAMPLE = {"net": 0, "conn": UNSTRUCTURED, "g": 1.2, "I0": I0}
EXAMPLE_INPUT = "sinusoid:f=12,A=0.3"

# --- panel b: the couplings of the stacked profiles
GS_STACKED = [0, 0.1, 0.15, 0.2, 0.6, 1.2, 2.4, 3.4, 7, 10]

# --- panel c: input amplitudes at two couplings, (i) and (ii) (nA: networks of the sweep)
G_AMPLITUDES = [0.1, 7]                         # nA
AMPLITUDES = {0.05: NETS, 0.1: NETS, 0.3: NETS, 1: NETS}

# --- panel d: connectivity ranks at one coupling
G_RANKS = 1.2                                   # nA
RANKS_SHOWN = [1, 2, 3]

# --- panel e: the heatmap
G_TICKS = [0.1, 0.3, 1.2, 5, 20]                # nA, the couplings that get a tick

# --- the resonance index and its colours, shared by the profiles of b and the heatmap of e
INDEX_NAME = "Resonance index $P$"
CMAP_P = ListedColormap(plt.cm.magma_r(np.linspace(0.08, 0.8, 256)))
G_BREAKS = [2.4, 0.3]                           # nA: low | middle and middle | high range of P

UNSTRUCTURED_LABEL = f"unstructured network ($p$ = {UNSTRUCTURED[1:]})"
RECONSTRUCTION = "grey"                      # color of the reconstructed input
BLUE = "#0059b3"                                # color of the unstructured network among ranks


# =============================================================================
# DATA
# =============================================================================

PROFILES = {}                                   # profiles already read
INDEX = {}                                      # their resonance index, per network


def parallel(function, jobs):
    """function(job) of every job, in their order, shared among N_WORKERS processes. The
    processes are forked here, so they see everything defined before this call."""
    if N_WORKERS > 1 and len(jobs) > 1:
        with multiprocessing.get_context("fork").Pool(min(N_WORKERS, len(jobs))) as pool:
            return pool.map(function, jobs, chunksize=1)
    return [function(job) for job in jobs]


def profile_key(conn, g, amplitude=A, nets=NETS):
    if g == 0:                                  # no coupling: the files of the unstructured network
        conn = UNSTRUCTURED
    return (conn, g, amplitude, tuple(nets))


def read_profiles(job):
    """One job of the parallel reading. job: (key, whether the resonance index is wanted).
    Returns the key, the profiles (nets, freqs), the index of each network (or None) and the
    files that were not found (a process has its own MISSING list)."""
    key, with_index = job
    conn, g, amplitude, nets = key
    before = len(MISSING)
    per_net = np.array([[decoded(net, conn, g, I0, f"sinusoid:f={f},A={amplitude:g}")
                         for f in FREQS] for net in nets])
    return key, per_net, resonance_index(per_net) if with_index else None, MISSING[before:]


def load_profiles(jobs):
    """Reads the profiles of the jobs (see read_profiles) that are not yet read, in parallel."""
    jobs = [job for job in dict.fromkeys(jobs) if job[0] not in PROFILES]
    in_parallel = N_WORKERS > 1 and len(jobs) > 1
    for key, per_net, index, missing in parallel(read_profiles, jobs):
        PROFILES[key] = per_net
        if index is not None:
            INDEX[key] = index
        if in_parallel:                         # found in another process: note them here
            MISSING.extend(name for name in missing if name not in MISSING)


def profiles(conn, g, amplitude=A, nets=NETS):
    """R^2 versus frequency of each network, array (nets, freqs)."""
    key = profile_key(conn, g, amplitude, nets)
    if key not in PROFILES:
        load_profiles([(key, False)])
    return PROFILES[key]


def stretched_exponential(f, a, f0, beta, c):
    return a * np.exp(-(f / f0) ** beta) + c


def fit_baseline(f, r2):
    """Least-squares fit of the stretched exponential from several starts;
    returns F(f) on the same frequencies."""
    ok = np.isfinite(r2)
    lower, upper = [0, 1, 0.1, -0.5], [2, 500, 5, 1]
    starts = [[max(r2[ok][0] - r2[ok][-1], 0.01), f0, beta, r2[ok][-1]]
              for f0 in (10, 30, 100) for beta in (0.5, 1, 2)]
    best = min((least_squares(lambda p: stretched_exponential(f[ok], *p) - r2[ok],
                              x0=np.clip(s, lower, upper), bounds=(lower, upper))
                for s in starts), key=lambda result: result.cost)
    return stretched_exponential(f, *best.x)


def resonance_index(per_net):
    """P of each realization: RMS of the residuals of its profile from its own
    fit; NaN for a realization with fewer than 10 frequencies."""
    P = np.full(len(per_net), np.nan)
    for i, row in enumerate(per_net):
        if np.isfinite(row).sum() >= 10:
            P[i] = np.sqrt(np.nanmean((row - fit_baseline(FREQS, row)) ** 2))
    return P


EXAMPLE_CONTEXT = {}                            # what example_trial needs; set before the processes fork


def example_trial(trial):
    """One trial of the example: X'X and X'Y of its rates, and X if the trial is held out."""
    c = EXAMPLE_CONTEXT
    state = {key: value[trial] for key, value in c["states"].items()}
    (times, neurons), _ = simulate(c["net"], state, c["signal"], t_stim)
    rates = rates_from_spikes(times, neurons, t_stim)
    X = np.column_stack([rates, np.ones(len(rates))])
    return X.T @ X, X.T @ c["signal"], X if trial in c["test"] else None


def example_reconstruction():
    """Simulates the trials of the example from the saved transient states, trains
    the readout as decode.py does (same rates, same folds, lambda by the same
    inner cross-validation) on all outer folds but the first, and reconstructs
    the input on the trials of the first fold. Nothing is saved.
    Returns None if the transient file is missing, else a dict with the signal
    (T,), the reconstructions (held-out trials, T), their R^2 per trial, the R^2
    of the fold and lambda."""
    params = network(**EXAMPLE)
    if not store.path("transient", params).exists():
        MISSING.append(store.path("transient", params).name)
        return None
    states = store.load("transient", params)
    n_trials = len(states["t"])
    signal = make_signal(parse_spec(EXAMPLE_INPUT), "input", t_stim)        # (T, 1)
    net = build_network(argparse.Namespace(**EXAMPLE), signal.shape[1])

    rng = make_rng("cv", EXAMPLE["net"])                        # the folds of fit_readout_cv
    inner, outer = (np.array_split(rng.permutation(n_trials), k) for k in (n_inner, n_outer))
    test = outer[0]

    print(f"panel a: simulating {n_trials} trials of {t_stim:g} ms with {N_WORKERS} process(es) "
          "(nothing is saved)", flush=True)
    EXAMPLE_CONTEXT.update(net=net, states=states, signal=signal, test=set(test.tolist()))
    G, b, X_test = [], [], {}
    for trial, (gram, moment, X) in enumerate(parallel(example_trial, list(range(n_trials)))):
        G.append(gram)
        b.append(moment)
        if X is not None:
            X_test[trial] = X
    G_all, b_all = sum(G), sum(b)

    folds = [split_fold(G, b, G_all, b_all, fold, signal) for fold in inner]
    lam = choose_lambda(folds, np.array([0]))
    G_train = G_all - sum(G[i] for i in test)
    b_train = b_all - sum(b[i] for i in test)
    W = np.linalg.solve(G_train + lam * np.eye(len(G_train)), b_train)

    y = signal[:, 0]
    reconstructions = np.array([(X_test[trial] @ W)[:, 0] for trial in test])
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2_trials = 1 - ((reconstructions - y) ** 2).sum(axis=1) / ss_tot
    return {"signal": y, "reconstructions": reconstructions, "r2_trials": r2_trials,
            "r2_fold": r2_trials.mean(), "lam": lam, "trials": test}


# --- resonance index of every coupling and connectivity: (g, connectivity, net)
conns = [f"rank{r}" for r in RANKS] + [UNSTRUCTURED]
conn_labels = [str(r) for r in RANKS] + ["unstr."]
P = np.full((len(GS), len(conns), len(NETS)), np.nan)
# everything the figure shows is read first, in parallel: the profiles of the heatmap with
# their resonance index, and the profiles of the other amplitudes of panel c
grid_keys = [profile_key(conn, g) for g in GS for conn in conns]
amplitude_keys = [profile_key(UNSTRUCTURED, g, amplitude, nets)
                  for g in G_AMPLITUDES for amplitude, nets in AMPLITUDES.items()]
print(f"reading and fitting {len(set(grid_keys))} + {len(set(amplitude_keys) - set(grid_keys))} profiles "
      f"with {N_WORKERS} process(es)", flush=True)
load_profiles([(key, True) for key in grid_keys] + [(key, False) for key in amplitude_keys])
for i, g in enumerate(GS):
    for j, conn in enumerate(conns):
        P[i, j] = INDEX[profile_key(conn, g)]
P_mean = np.nanmean(P, axis=2)
P_sem = np.nanstd(P, axis=2, ddof=1) / np.sqrt(np.isfinite(P).sum(axis=2))

# --- colour scale of P: three ranges, each on one third of the colormap
P_unstructured = P_mean[:, conns.index(UNSTRUCTURED)]
P_low, P_high = (P_unstructured[GS.index(g)] for g in G_BREAKS)
P_max = np.nanmax(P_mean) if np.isfinite(P_mean).any() else 1.0
if not 0 < P_low < P_high < P_max:              # e.g. missing data: an ordinary linear scale
    print("the breaks of the colour scale are not ordered: linear scale instead")
    P_low, P_high = P_max / 3, 2 * P_max / 3
knots_P, knots_color = [0, P_low, P_high, P_max], [0, 1 / 3, 2 / 3, 1]
norm_P = FuncNorm((lambda x: np.interp(x, knots_P, knots_color),
                   lambda c: np.interp(c, knots_color, knots_P)), vmin=0, vmax=P_max)
print(f"colour scale of P: breaks at P = {P_low:.4f} and {P_high:.4f}, maximum {P_max:.4f}")

example = example_reconstruction() if SIMULATE_EXAMPLE else None


# =============================================================================
# FIGURE: 180 mm wide, 118 mm high; all positions below in mm from the top left
# =============================================================================
fig = figure("double", 118, layout="none")
t = np.arange(round(t_stim / dt)) * dt          # ms

# =============================================================================
# PANEL a: input -> SRNN -> evoked spikes -> decoder -> reconstruction
# (the two signals are plotted; the network, the spikes and the arrows are drawn by common.py)
# =============================================================================
label_mm(fig, 4, 2, "a")
A_TOP, A_WIDTH, A_HEIGHT = 16.0, 10.0, 9.0      # mm; the two signal axes have the same size
ax_a_input = axes_mm(fig, 6, A_TOP, A_WIDTH, A_HEIGHT)
ax_a_output = axes_mm(fig, 80, A_TOP, A_WIDTH, A_HEIGHT)

input_signal = make_signal(parse_spec(EXAMPLE_INPUT), "input", t_stim)[:, 0]
ax_a_input.plot(t, input_signal, color="k", lw=0.8)
# --- the input amplitude A: zero line, and a double arrow from zero to the peak
amplitude = np.abs(input_signal).max()
# ax_a_input.plot([-18, t_stim], [0, 0], color="0.6", lw=0.4, ls=(0, (2, 2)), clip_on=False, zorder=0)
ax_a_input.annotate("", xy=(-20, amplitude), xytext=(-20, 0), annotation_clip=False,
                    arrowprops=dict(arrowstyle="<->", color="k", lw=0.4, shrinkA=0, shrinkB=0,
                                    mutation_scale=4))
ax_a_input.text(-27, amplitude / 2, "$h$", ha="right", va="center", fontsize=FONT_SMALL)
# --- the input frequency f: a double arrow over one period, from the first peak to the second
period = 1000 / parse_spec(EXAMPLE_INPUT)["f"][0]           # ms
ax_a_input.annotate("", xy=(1.25 * period, 1.25 * amplitude), xytext=(0.25 * period, 1.25 * amplitude),
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="<->", color="k", lw=0.4, shrinkA=0, shrinkB=0,
                                    mutation_scale=4))
ax_a_input.text(0.75 * period, 1.35 * amplitude, "$1/f$", ha="center", va="bottom", fontsize=FONT_SMALL)
# --- the duration of the stimulus: a double arrow under the whole trace
ax_a_input.annotate("", xy=(t_stim, -1.3 * amplitude), xytext=(0, -1.3 * amplitude),
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="<->", color="k", lw=0.4, shrinkA=0, shrinkB=0,
                                    mutation_scale=4))
ax_a_input.text(t_stim / 2, -1.4 * amplitude, f"{t_stim:g} ms", ha="center", va="top", fontsize=FONT_SMALL)
ax_a_output.plot(t, input_signal, color="k", lw=0.8, label="input")
if example is not None:
    shown = 0                                   # which of the held-out trials is drawn
    ax_a_output.plot(t, example["reconstructions"][shown], color=RECONSTRUCTION, lw=0.6,
                     label="reconstructed input")
    ax_a_output.text(0.5, -0.05, f"$R^2$ = {example['r2_trials'][shown]:.2f}",
                     transform=ax_a_output.transAxes, ha="center", va="top", fontsize=FONT_TINY)
    print(f"panel a: {EXAMPLE_INPUT}, net {EXAMPLE['net']}, {EXAMPLE['conn']}, "
          f"g = {EXAMPLE['g']:g} nA, I0 = {EXAMPLE['I0']:g} nA, lambda = {example['lam']:.3g}")
    print(f"  trial drawn: {example['trials'][shown]}, R2 = {example['r2_trials'][shown]:.3f}")
    print(f"  R2 of each held-out trial: {np.round(example['r2_trials'], 3)}; "
          f"of the fold: {example['r2_fold']:.3f}")
    print(f"  R2 of the sweep (mean over its {n_outer} folds): "
          f"{decoded(EXAMPLE['net'], EXAMPLE['conn'], EXAMPLE['g'], EXAMPLE['I0'], EXAMPLE_INPUT):.3f}")

y_limit = 1.6 * np.abs(input_signal).max()      # the same scale in both axes
for ax in (ax_a_input, ax_a_output):
    ax.set_xlim(0, t_stim)
    ax.set_ylim(-y_limit, y_limit)
    ax.axis("off")
ax_a_output.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=FONT_TINY,
                   borderaxespad=0, labelspacing=0.2, handlelength=1.5)

# --- the drawing: input -> SRNN -> evoked spikes -> decoder (all in mm; drawn by common.py)
A_MID = A_TOP + A_HEIGHT / 2                    # the height of the row: the middle of the signals
NET_CENTRE, NET_DIAMETER = (37.0, A_MID), 20.0  # the network
SHEET_LEFT, SHEET_WIDTH, SHEET_HEIGHT = 53.5, 14.0, 13.0    # front sheet of the evoked spikes
N_SHEETS, SHEET_SHIFT = 3, 0.9                  # trials drawn, and the shift of each sheet behind
X_DECODER, R_DECODER = 76.0, 1.6                # the readout neuron
DOTS = dict(lw=0.5, dashes=(1, 1.6), head=1.2)  # style of the dotted arrows
LABEL_ARROW = dict(arrowstyle="<|-|>", mutation_scale=5, lw=0.8, color="k", shrinkA=0, shrinkB=0)

ax_draw = drawing_mm(fig)
draw_network(ax_draw, NET_CENTRE, NET_DIAMETER)

# the input fans out to the network: dotted arrows from one point to the left of the circle
fan_start, fan_x = (17.5, A_MID), NET_CENTRE[0] - NET_DIAMETER / 2 - 1.0
draw_projections(ax_draw, [(fan_start, (fan_x, A_MID + dy), "k")
                           for dy in np.array([-0.36, -0.14, 0.04, 0.2, 0.36]) * NET_DIAMETER], **DOTS)

# the evoked spikes across trials
sheet_right = SHEET_LEFT + SHEET_WIDTH + SHEET_SHIFT * (N_SHEETS - 1)
left, top = draw_spikes(ax_draw, sheet_right, A_MID, SHEET_WIDTH, SHEET_HEIGHT, sheets=N_SHEETS,
                        rows=8, shift=SHEET_SHIFT)
bottom = top + SHEET_HEIGHT
# their three axes: neurons (down the sheet), time (along it), trials (into the stack)
for start, end, word, rotation in (
        ((left - 2.0, top), (left - 2.0, bottom), "Neuron", 90),
        ((left, bottom + 2.0), (left + SHEET_WIDTH, bottom + 2.0), "Time", 0)):
    ax_draw.add_patch(FancyArrowPatch(start, end, **LABEL_ARROW))
    ax_draw.text(np.mean([start[0], end[0]]), np.mean([start[1], end[1]]), word, rotation=rotation,
                 ha="center", va="center", fontsize=FONT_SMALL,
                 bbox=dict(fc="w", ec="none", pad=1.0))            # the word interrupts its arrow
ax_draw.add_patch(FancyArrowPatch((left - 1.2, top - 0.6), (left + 2.0, top - 3.8), **LABEL_ARROW))
ax_draw.text(left - 0.6, top - 2.9, "Trials", rotation=45, rotation_mode="anchor", ha="center",
             va="bottom", fontsize=FONT_SMALL)

# the spikes converge on the readout neuron of the decoder
arrows = []
for dy in (-6.0, 0.0, 6.0):
    start = np.array([sheet_right + 1.0, A_MID + dy])
    direction = (np.array([X_DECODER, A_MID]) - start) / np.hypot(X_DECODER - start[0], dy)
    arrows.append((start, np.array([X_DECODER, A_MID]) - (R_DECODER + 0.3) * direction, "k"))
draw_projections(ax_draw, arrows, **DOTS)
draw_neuron(ax_draw, (X_DECODER, A_MID), R_DECODER)

# --- headings of the stages (left, top in mm)
text_mm(fig, 11, 6, "Input", ha="center", fontsize=FONT)
text_mm(fig, NET_CENTRE[0], 6, "SRNN", ha="center", fontsize=FONT)
text_mm(fig, SHEET_LEFT + SHEET_WIDTH / 2 + 1, 6, "Evoked spikes", ha="center", fontsize=FONT)
text_mm(fig, 82, 6, "Decoder", ha="center", fontsize=FONT)

# =============================================================================
# PANEL b: profiles of the unstructured network stacked by coupling
# =============================================================================
label_mm(fig, 102, 2, "b")
ax_b = axes_mm(fig, 114, 9, 52, 99)

step = 1.15                                     # vertical distance of the profiles, in units of R^2
for k, g in enumerate(GS_STACKED):
    mean = np.nanmean(profiles(UNSTRUCTURED, g), axis=0)
    color = CMAP_P(norm_P(P_mean[GS.index(g), conns.index(UNSTRUCTURED)]))
    base = k * step
    ax_b.fill_between(FREQS, base, base + mean, color=color, lw=0)
    ax_b.plot(FREQS, base + mean, color="k", lw=0.5)
    # if np.isfinite(mean).sum() >= 10:           # dashed: the fit of the mean profile
    #     ax_b.plot(FREQS, base + fit_baseline(FREQS, mean), color="k", lw=0.5, ls=(0, (3, 2)))
    ax_b.annotate(f"$g$ = {g:g} nA", xy=(FREQS[-1], base + 0.6), xytext=(-33, 0),
                  textcoords="offset points", ha="left", va="baseline", fontsize=FONT_SMALL)

# --- scale bars of R^2 (0 to 1, with caps) on the lowest, a middle and the highest profile
for k in (0, len(GS_STACKED) // 2, len(GS_STACKED) - 1):
    base = k * step
    ax_b.plot([-3, -3], [base, base + 1], color="k", lw=0.8, marker="_", ms=4, mew=0.8, clip_on=False)
    ax_b.text(-7, base, "0", ha="right", va="center", fontsize=FONT_SMALL)
    ax_b.text(-7, base + 1, "1", ha="right", va="center", fontsize=FONT_SMALL)

# --- arrow of increasing coupling with the three regimes (positions in fractions of the axes)
x_arrow = 1.04
ax_b.annotate("", xy=(x_arrow, 1.0), xytext=(x_arrow, 0.0), xycoords="axes fraction",
              arrowprops=dict(arrowstyle="->", color="k", lw=0.8, shrinkA=0, shrinkB=0,
                              mutation_scale=7), annotation_clip=False)
ax_b.text(x_arrow + 0.03, 0.20, "Weak coupling strength $g$\nSingle-neuron regime", transform=ax_b.transAxes, rotation=90,
          ha="left", va="center", multialignment="center", linespacing=2.2, fontsize=FONT_SMALL)
ax_b.text(x_arrow + 0.03, 0.55, "\nTransition", transform=ax_b.transAxes, rotation=90,
          ha="left", va="center", multialignment="center", linespacing=2.2, fontsize=FONT_SMALL)
ax_b.text(x_arrow + 0.03, 0.85, "Strong coupling strength $g$\nCollective regime", transform=ax_b.transAxes, rotation=90,
          ha="left", va="center", multialignment="center", linespacing=2.2, fontsize=FONT_SMALL)

ax_b.set_xlim(0, FREQS[-1])
ax_b.set_ylim(0, len(GS_STACKED) * step)
ax_b.set_yticks([])
ax_b.spines["left"].set_visible(False)
ax_b.set_xlabel("Input frequency $f$ (Hz)")
ax_b.set_ylabel("Input reconstruction accuracy $R^2$")
ax_b.yaxis.set_label_coords(-0.12, 0.5)
ax_b.text(0.5, 1.0, f"{UNSTRUCTURED_LABEL}\n$I_0$ = {I0:g} nA, $h$ = {A:g} nA",
          transform=ax_b.transAxes, ha="center", va="bottom", fontsize=FONT_SMALL, linespacing=1.3)

# =============================================================================
# PANEL c: input amplitude, (i) at a low and (ii) at a high coupling
# =============================================================================
label_mm(fig, 4, 37, r"$\mathbf{c}$(i)", fontweight="normal")
label_mm(fig, 52, 37, "(ii)", fontweight="normal")
ax_c1 = axes_mm(fig, 13, 43, 33, 23)
ax_c2 = axes_mm(fig, 61, 43, 33, 23)

# one line per input amplitude (mean over the networks of that amplitude)
colors_A = plt.cm.Greens(np.linspace(0.4, 0.95, len(AMPLITUDES)))
for ax, g in zip((ax_c1, ax_c2), G_AMPLITUDES):
    for (amplitude, nets), color in zip(AMPLITUDES.items(), colors_A):
        per_net = profiles(UNSTRUCTURED, g, amplitude, nets)
        mean = np.nanmean(per_net, axis=0)
        sem = np.nanstd(per_net, axis=0, ddof=1) / np.sqrt(np.isfinite(per_net).sum(axis=0))
        ax.fill_between(FREQS, mean - sem, mean + sem, color=color, alpha=0.2, lw=0)
        ax.plot(FREQS, mean, color=color, lw=0.8, ls="-", label=f"{amplitude:g} nA")
    ax.set_xlim(0, FREQS[-1])
    ax.set_xlabel("Input frequency $f$ (Hz)")
    ax.set_ylabel("Accuracy $R^2$")
    ax.text(0.5, 1.02, f"{UNSTRUCTURED_LABEL}\n$g$ = {g:g} nA", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=FONT_SMALL, linespacing=1.3)
    ax.set_yticks([0, 0.4, 0.8])
    ax.text(0.25, 0.9, f"$I_0$ = {I0:g} nA", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=FONT_TINY)
ax_c2.set_ylim(ax_c1.get_ylim())                # the same scale in (i) and (ii)
# the legend of the amplitudes, once, in (i)
ax_c1.legend(title="Input amplitude $h$", loc="upper right", bbox_to_anchor=(1.1, 1.02), ncol=2, fontsize=FONT_TINY,
             title_fontsize=FONT_TINY, borderaxespad=0.2, handlelength=1.50)
ax_c2.legend(title="Input amplitude $h$", loc="upper right", bbox_to_anchor=(1.1, 1.02), ncol=2, fontsize=FONT_TINY,
             title_fontsize=FONT_TINY, borderaxespad=0.2, handlelength=1.50)
# =============================================================================
# PANEL d (under c(i)): connectivity rank
# =============================================================================
label_mm(fig, 4, 78, "d")
ax_d = axes_mm(fig, 13, 84, 33, 23)

# one line per rank; dashed: the unstructured network
greys = plt.cm.Greys(np.linspace(0.35, 1.0, len(RANKS_SHOWN)))
for rank, color in zip(RANKS_SHOWN, greys):
    per_net = profiles(f"rank{rank}", G_RANKS)
    mean = np.nanmean(per_net, axis=0)
    sem = np.nanstd(per_net, axis=0, ddof=1) / np.sqrt(np.isfinite(per_net).sum(axis=0))
    ax_d.fill_between(FREQS, mean - sem, mean + sem, color=color, alpha=0.2, lw=0)
    ax_d.plot(FREQS, mean, color=color, lw=0.8, label=f"$R$ = {rank}")
color_unstr = CMAP_P(norm_P(P_mean[GS.index(G_RANKS), conns.index(UNSTRUCTURED)]))
per_net = profiles(UNSTRUCTURED, G_RANKS)
mean = np.nanmean(per_net, axis=0)
sem = np.nanstd(per_net, axis=0, ddof=1) / np.sqrt(np.isfinite(per_net).sum(axis=0))
ax_d.fill_between(FREQS, mean - sem, mean + sem, color=color_unstr, alpha=0.2, lw=0)
ax_d.plot(FREQS, mean, color=color_unstr, lw=0.8, ls="-", label=f"unstr.\n($p$ = {UNSTRUCTURED[1:]})")

ax_d.set_xlim(0, FREQS[-1])
ax_d.set_xlabel("Input frequency $f$ (Hz)")
ax_d.set_ylabel("Accuracy $R^2$")
ax_d.legend(title="Connectivity rank", loc="upper right", bbox_to_anchor=(1.1, 0.95), title_fontsize=FONT_TINY, fontsize=FONT_TINY, ncol=2, borderaxespad=0.2, handlelength=1.50)
ax_d.text(0.5, 1.02, f"$g$ = {G_RANKS:g} nA, $h$ = {A:g} nA", transform=ax_d.transAxes,
          ha="center", va="bottom", fontsize=FONT_SMALL)
ax_d.set_yticks([0,0.4,0.8])
ax_d.text(0.25, 0.9, f"$I_0$ = {I0:g} nA", transform=ax_d.transAxes,
           ha="center", va="bottom", fontsize=FONT_TINY)
# =============================================================================
# PANEL e (under c(ii)): heatmap of the resonance index over coupling and connectivity, as high
# as d and a little narrower: its colour bar is beside it
# =============================================================================
label_mm(fig, 52, 78, "e")
ax_e = axes_mm(fig, 61, 84, 29, 23)
ax_e_bar = axes_mm(fig, 91.5, 84, 2.5, 23)

GS_HEAT = GS[1:]                                # the heatmap without g = 0
image = ax_e.imshow(P_mean[1:], origin="lower", aspect="auto", cmap=CMAP_P, norm=norm_P,
                    interpolation="nearest")
# every connectivity has a tick; at this size only every second rank and the unstructured
# network are named
ax_e.set_xticks(range(len(conns)), [label if k % 2 == 0 else "" for k, label in enumerate(conn_labels)])
ax_e.set_yticks([GS_HEAT.index(g) for g in G_TICKS], [f"{g:g}" for g in G_TICKS])
ax_e.tick_params(length=1.5)
for spine in ax_e.spines.values():
    spine.set_visible(True)
ax_e.set_xlabel("Connectivity rank $R$")
ax_e.set_ylabel("Coupling $g$ (nA)")
ax_e.text(0.5, 1.02, f"$I_0$ = {I0:g} nA, $h$ = {A:g} nA", transform=ax_e.transAxes,
          ha="center", va="bottom", fontsize=FONT_SMALL)

bar_P = fig.colorbar(image, cax=ax_e_bar, ticks=[0, 0.02, 0.08, 0.14], format="%g")
bar_P.set_label(INDEX_NAME, fontsize=FONT_SMALL)       # the bar is 23 mm high
bar_P.ax.tick_params(labelsize=FONT_SMALL, length=1.5)
bar_P.outline.set_linewidth(0.5)

# =============================================================================
# SAVE
# =============================================================================
save(fig, "main_figure_2")
report_missing()
