# %% [markdown]
# Supplementary Figure 2. Two blocks: DATA reads everything once into variables,
# PLOT only draws from those variables. In Jupyter, run DATA once and then PLOT
# as often as needed; as a script the file runs both.

# %% SETTINGS
"""Supplementary Figure 2: controls of the frequency response
(run_frequency_response_profile.sh, phase 2).

a(i)    profiles with the input and without it (the same sinusoids decoded
        from unstimulated activity), for two couplings
a(ii)   heatmap of the R^2 without input over target frequency and coupling
        (negative R^2 shown as zero)
b(i)    polar plot: R^2 against the phase of the input, one line per frequency
b(ii)   profiles for different input phases (colours) and couplings (line styles)
c       profiles for different input amplitudes at one coupling (mean and
        s.e.m. over the realizations NETS)
d(i), (ii)  profiles for different constant currents: (i) one coupling,
        (ii) two couplings (line styles)
e       profiles for different connection probabilities (colours) and
        couplings (line styles)
f       the resonance index: (i), (ii) example profiles with their
        stretched-exponential fit, (iii) their residuals and P
g       resonance index versus coupling (g > 0) for three connectivities
        (colours) and two input amplitudes (line styles)

All panels show one network realization (NET), except c and g: mean and s.e.m.
over the realizations NETS.

Resonance index: the profile R^2(f) of a realization is fitted with a stretched
exponential F(f) = a exp(-(f/f0)^beta) + c, and P = sqrt(mean_f (R^2(f) - F(f))^2).

Without coupling (g = 0) the connectivity plays no role: the files of the
unstructured network p = 0.1 at g = 0 are the g = 0 point of every connectivity.

The file has three blocks, separated by "# %%" lines (cells in Jupyter):
    SETTINGS  the values of the sweep, what each panel shows, colors
    DATA      reads data/ once into the dictionary D and prints every file
              that was not found; nothing is drawn
    PLOT      draws the figure from D only; no file is read
Changing what a panel shows (couplings, amplitudes, ...) needs DATA again;
changing how it looks (legends, positions, colors) needs only PLOT.

DATA first reads every profile of the figure, and fits those of panel g, with
N_WORKERS processes (PRELOAD); the lines that fill D then find them already
read. The results do not depend on N_WORKERS.
"""
import multiprocessing
import os

N_WORKERS = 32                                  # processes that read and fit; 1: no parallel work
if N_WORKERS > 1:                               # one numerical thread per process, as in the sweep
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):    # scripts;
        os.environ[variable] = "1"              # must be set before numpy is imported

import numpy as np                              # noqa: E402
import matplotlib.pyplot as plt                 # noqa: E402
from matplotlib.lines import Line2D             # noqa: E402
from matplotlib.patches import Patch            # noqa: E402
from scipy.optimize import least_squares        # noqa: E402

from common import (G_LISTS, MISSING, FONT_SMALL, FONT_TINY, figure, axes_mm, label_mm, decoded,  # noqa: E402
                    save, report_missing)

# --- values of the sweep (keep in step with run_frequency_response_profile.sh)
NET = 0                                         # the realization of the single-network panels
NETS = range(5)                                 # the realizations of panels c and g
GS = [0.0] + G_LISTS["G16"]                     # nA
UNSTRUCTURED = "p0.1"
I0 = 1.6                                        # nA, constant current of the main sweep
A = 0.3                                         # nA, input amplitude of the main sweep
FREQS = np.arange(4, 161, 2)                    # Hz

# --- panel a(i): with and without input
GS_CONTROL = [0, 0.6]                           # nA
# --- panel a(ii): the couplings that get a tick
G_TICKS = [0, 0.3, 1.2, 5, 20]                  # nA
# --- panel b(i): fine phase sweep
G_POLAR = 1.2                                   # nA
FREQS_POLAR = [4, 12, 50, 60, 80]               # Hz
PHASES_POLAR = [0.0] + [round(0.1 * k, 1) for k in range(1, 20)]    # units of pi: 0, 0.1, ..., 1.9;
                                                # 0 is the main sweep
# --- panel b(ii): phase sweep over all frequencies
GS_PHASE = [0.1, 1.2, 5]                        # nA
PHASES = [0, 0.25, 0.5, 1]                      # units of pi; 0 is the main sweep
# --- panel c: input amplitudes
G_AMPLITUDES = 1.2                              # nA
AMPLITUDES = [0.05, 0.1, 0.3, 1]                # nA
# --- panel d: constant currents
G_I0_FIRST = 0.1                                # nA, the coupling of d(i)
GS_I0_SECOND = [1.2, 5]                         # nA, the couplings of d(ii), one line style each
I0S = [1.6, 1.8, 2.0]                           # nA
# --- panel e: connection probabilities
GS_P = [0.1, 1.2, 5]                            # nA
PS = [0.1, 0.4, 0.7, 1.0]
# --- panel f: the example profiles of the resonance index
G_RESONANT = 0.1                                # nA, the profile of f(i)
GS_SMOOTHER = [0.6, 5]                          # nA, the profiles of f(ii)
# --- panel g: resonance index of three connectivities for two amplitudes
GS_INDEX = G_LISTS["G16"]                       # nA, g > 0
CONNS_INDEX = {"rank1": "$R$ = 1", "rank2": "$R$ = 2", UNSTRUCTURED: "unstr."}
AMPLITUDES_INDEX = [0.3, 1]                     # nA, one line style each

X_FREQ = "Input frequency $f$ (Hz)"
Y_R2 = "Accuracy $R^2$"
STYLES = ["-", "--", ":"]                       # line styles of up to three couplings or amplitudes

# --- colors: one family per quantity that distinguishes the lines
COLORS_PHASE = ["k", "#c9453d", "#3b6fb6", "#e69f00"]
COLORS_FREQ = plt.cm.viridis(np.linspace(0.0, 0.9, len(FREQS_POLAR)))
COLORS_A = plt.cm.Greens(np.linspace(0.4, 0.95, len(AMPLITUDES)))
COLORS_I0 = plt.cm.Blues(np.linspace(0.4, 0.95, len(I0S)))
COLORS_P = plt.cm.YlOrBr(np.linspace(0.3, 0.9, len(PS)))
COLORS_CONN = ["0.65", "0.25", "#0059b3"]       # rank 1, rank 2, unstructured
COLOR_RESONANT, COLOR_MIDDLE, COLOR_SMOOTH = "#5b2a86", "#c9453d", "#e8853d"

# --- the four columns of every row (mm): left edge of the axes, their width, panel letters
COLUMNS = [13.0, 57.5, 102.0, 146.5]
LETTERS = [3.0, 47.5, 92.0, 136.5]
WIDTH, HEIGHT = 31.0, 28.0
ROWS = [9.0, 55.0, 101.0]                       # top of the axes of each row

# --- horizontal squeeze: every panel and letter is moved and narrowed towards the left margin
SQUEEZE = 0.985                                  # 1 = no change; smaller = more white space on the right
LEFT_MARGIN = LETTERS[0]                        # mm, the position that does not move
_axes_mm, _label_mm = axes_mm, label_mm         # the functions of common.py


def axes_mm(fig, left, top, width, height, **kwargs):
    return _axes_mm(fig, LEFT_MARGIN + (left - LEFT_MARGIN) * SQUEEZE, top, width * SQUEEZE, height,
                    **kwargs)


def label_mm(fig, left, top, letter, **kwargs):
    return _label_mm(fig, LEFT_MARGIN + (left - LEFT_MARGIN) * SQUEEZE, top, letter, **kwargs)

READ = {}                                       # profiles already read, by their key
INDEX = {}                                      # their resonance index, where it was computed


def profile_key(g, conn=UNSTRUCTURED, net=NET, current=I0, amplitude=A, phase=0):
    """What identifies a profile with input; the arguments of profile()."""
    if g == 0:                                  # no coupling: the files of the unstructured network
        conn = UNSTRUCTURED
    return ("input", g, conn, net, current, amplitude, phase)


def control_key(g, net=NET, current=I0):
    """What identifies a profile without input; the arguments of control()."""
    return ("control", g, UNSTRUCTURED, net, current, A, 0)


def read(key):
    """Reads the profile of a key from data/, array (freqs,)."""
    kind, g, conn, net, current, amplitude, phase = key
    if kind == "control":
        return np.array([decoded(net, conn, g, current, "none", f"sinusoid:f={f},A={amplitude:g}")
                         for f in FREQS])
    tail = f",phase={phase:g}" if phase else ""
    return np.array([decoded(net, conn, g, current, f"sinusoid:f={f},A={amplitude:g}{tail}")
                     for f in FREQS])


def read_job(job):
    """One job of PRELOAD. job: (key, whether the resonance index is wanted). Returns the key,
    the profile, its index (or None) and the files that were not found (a process has its own
    MISSING list)."""
    key, with_index = job
    before = len(MISSING)
    r2 = read(key)
    return key, r2, resonance_index(r2) if with_index else None, MISSING[before:]


def preload(jobs):
    """Reads (and fits) the jobs that are not yet read, shared among N_WORKERS processes."""
    wanted = {}
    for key, with_index in jobs:                # a profile asked twice is read once
        wanted[key] = wanted.get(key, False) or with_index
    jobs = [(key, with_index) for key, with_index in wanted.items()
            if key not in READ or (with_index and key not in INDEX)]
    in_parallel = N_WORKERS > 1 and len(jobs) > 1
    print(f"PRELOAD: reading {len(jobs)} profiles, fitting {sum(w for _, w in jobs)} of them, "
          f"with {N_WORKERS if in_parallel else 1} process(es)", flush=True)
    if in_parallel:                             # forked here: the processes see everything above
        with multiprocessing.get_context("fork").Pool(min(N_WORKERS, len(jobs))) as pool:
            results = pool.map(read_job, jobs, chunksize=1)
    else:
        results = [read_job(job) for job in jobs]
    for key, r2, index, missing in results:
        READ[key] = r2
        if index is not None:
            INDEX[key] = index
        if in_parallel:                         # found in another process: note them here
            MISSING.extend(name for name in missing if name not in MISSING)


def profile(g, conn=UNSTRUCTURED, net=NET, current=I0, amplitude=A, phase=0):
    """R^2 versus input frequency of one network, array (freqs,)."""
    key = profile_key(g, conn, net, current, amplitude, phase)
    if key not in READ:
        READ[key] = read(key)
    return READ[key]


def profile_index(g, **kwargs):
    """Resonance index P of the profile of these arguments (those of profile())."""
    key = profile_key(g, **kwargs)
    if key not in INDEX:
        INDEX[key] = resonance_index(profile(g, **kwargs))
    return INDEX[key]


def mean_profile(g, nets=NETS, **kwargs):
    """Mean and s.e.m. over networks of the profiles, two arrays (freqs,)."""
    per_net = np.array([profile(g, net=net, **kwargs) for net in nets])
    n = np.isfinite(per_net).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(per_net, axis=0), np.nanstd(per_net, axis=0, ddof=1) / np.sqrt(n)


def control(g, net=NET, current=I0):
    """R^2 of the sinusoids of the main sweep decoded from unstimulated activity, (freqs,)."""
    key = control_key(g, net, current)
    if key not in READ:
        READ[key] = read(key)
    return READ[key]


def stretched_exponential(f, a, f0, beta, c):
    return a * np.exp(-(f / f0) ** beta) + c


def fit_baseline(f, r2):
    """Least-squares fit of the stretched exponential from several starts;
    returns F(f) on the same frequencies (NaN with fewer than 10 frequencies)."""
    ok = np.isfinite(r2)
    if ok.sum() < 10:
        return np.full(len(f), np.nan)
    lower, upper = [0, 1, 0.1, -0.5], [2, 500, 5, 1]
    starts = [[max(r2[ok][0] - r2[ok][-1], 0.01), f0, beta, r2[ok][-1]]
              for f0 in (10, 30, 100) for beta in (0.5, 1, 2)]
    best = min((least_squares(lambda p: stretched_exponential(f[ok], *p) - r2[ok],
                              x0=np.clip(s, lower, upper), bounds=(lower, upper))
                for s in starts), key=lambda result: result.cost)
    return stretched_exponential(f, *best.x)


def resonance_index(r2):
    """P of one profile: RMS of its residuals from its own fit."""
    return np.sqrt(np.nanmean((r2 - fit_baseline(FREQS, r2)) ** 2))


def style_legend(ax, labels, **kwargs):
    """A second legend of ax: one black line of each style per label."""
    handles = [Line2D([], [], color="k", lw=0.8, ls=ls) for ls in STYLES[:len(labels)]]
    legend = ax.legend(handles, labels, **{"fontsize": FONT_TINY, "handlelength": 2.2,
                                       "borderaxespad": 0.2, **kwargs})
    ax.add_artist(legend)


# %% DATA: everything the figure shows is read here, once, into the dictionary D
# =============================================================================
# DATA
# =============================================================================
D = {}

# --- PRELOAD: every profile the lines below ask for, read in parallel; (key, True): with its
# resonance index (panel g). A profile that is not listed here is simply read where it is asked.
preload(
    [(profile_key(g), False) for g in GS_CONTROL]                                           # a(i)
    + [(control_key(g), False) for g in GS_CONTROL + GS]                                    # a(i), a(ii)
    + [(profile_key(g, phase=phase), False) for g in GS_PHASE for phase in PHASES]          # b(ii)
    + [(profile_key(G_AMPLITUDES, net=net, amplitude=amplitude), False)                     # c
       for amplitude in AMPLITUDES for net in NETS]
    + [(profile_key(g, current=current), False)                                             # d
       for g in [G_I0_FIRST] + GS_I0_SECOND for current in I0S]
    + [(profile_key(g, conn=f"p{p:g}"), False) for g in GS_P for p in PS]                   # e
    + [(profile_key(g), False) for g in [G_RESONANT] + GS_SMOOTHER]                         # f
    + [(profile_key(g, conn=conn, net=net, amplitude=amplitude), True)                      # g
       for amplitude in AMPLITUDES_INDEX for conn in CONNS_INDEX for g in GS_INDEX for net in NETS])

# --- a(i): {g: profile} with the input and without it
D["a1_input"] = {g: profile(g) for g in GS_CONTROL}
D["a1_control"] = {g: control(g) for g in GS_CONTROL}

# --- a(ii): R^2 without input, array (g, freqs), as saved (negative values included)
D["a2_control"] = np.array([control(g) for g in GS])

# --- b(i): {f: R^2 of each phase of PHASES_POLAR}
D["b1_r2"] = {f: [decoded(NET, UNSTRUCTURED, G_POLAR, I0,
                          f"sinusoid:f={f},A={A:g}" + (f",phase={phase:g}" if phase else ""))
                  for phase in PHASES_POLAR] for f in FREQS_POLAR}

# --- b(ii): {(g, phase): profile}
D["b2"] = {(g, phase): profile(g, phase=phase) for g in GS_PHASE for phase in PHASES}

# --- c: {amplitude: (mean, s.e.m.) over NETS}
D["c"] = {amplitude: mean_profile(G_AMPLITUDES, amplitude=amplitude) for amplitude in AMPLITUDES}

# --- d: {(g, current): profile}
D["d"] = {(g, current): profile(g, current=current)
          for g in [G_I0_FIRST] + GS_I0_SECOND for current in I0S}

# --- e: {(g, p): profile}
D["e"] = {(g, p): profile(g, conn=f"p{p:g}") for g in GS_P for p in PS}

# --- f: {g: (profile, fit, P)}
D["f"] = {}
for g in [G_RESONANT] + GS_SMOOTHER:
    r2 = profile(g)
    fit = fit_baseline(FREQS, r2)
    D["f"][g] = (r2, fit, np.sqrt(np.nanmean((r2 - fit) ** 2)))
    print(f"panel f: g = {g:g} nA, net {NET}: P = {D['f'][g][2]:.4f}")

# --- g: {(amplitude, conn): (mean, s.e.m.) of P over NETS, arrays (GS_INDEX,)}
D["g"] = {}
for amplitude in AMPLITUDES_INDEX:
    for conn in CONNS_INDEX:
        print(f"reading the profiles of {conn}, amplitude {amplitude:g} nA", flush=True)
        P = np.array([[profile_index(g, conn=conn, net=net, amplitude=amplitude)
                       for g in GS_INDEX] for net in NETS])     # (nets, g)
        with np.errstate(invalid="ignore", divide="ignore"):
            D["g"][amplitude, conn] = (np.nanmean(P, axis=0),
                                       np.nanstd(P, axis=0, ddof=1) / np.sqrt(np.isfinite(P).sum(axis=0)))

report_missing()

# %% PLOT: draws from D only; run this block again after every change of the layout
# =============================================================================
# FIGURE: 180 mm wide, 142 mm high; all positions below in mm from the top left
# =============================================================================
fig = figure("double", 142, layout="none")

# NOTE: the panels were reordered; the names of the axes still follow the old order:
# ax_a3 is panel a(i), ax_a4 is a(ii), ax_a1 is a(iii), ax_a2 is a(iv).

# =============================================================================
# PANEL a(i): R^2 against the phase of the input (polar)
# =============================================================================
label_mm(fig, LETTERS[0], ROWS[0] - 6, r"$\mathbf{a}$(i)", fontweight="normal")
ax_a3 = axes_mm(fig, COLUMNS[0] - 1, ROWS[0] + 2, 24, 24, projection="polar")

angles = np.pi * np.array(PHASES_POLAR + PHASES_POLAR[:1])      # closed curves
for f, color in zip(FREQS_POLAR, COLORS_FREQ):
    r2 = D["b1_r2"][f]
    ax_a3.plot(angles, r2 + r2[:1], color=color, lw=0.8, marker="o", ms=1.0, label=f"{f} Hz")

ax_a3.set_ylim(0, 1)

r_arrow = 1.18                                  # distance of the arrow from the centre (circle = 1)
theta_arrow = np.pi * np.linspace(0.60, 0.90, 50)
ax_a3.plot(theta_arrow, np.full(50, r_arrow), color="k", lw=0.5, clip_on=False)
ax_a3.annotate("", xy=(theta_arrow[-1], r_arrow), xytext=(theta_arrow[-3], r_arrow), annotation_clip=False,
               arrowprops=dict(arrowstyle="-|>", color="k", lw=0.5, mutation_scale=5, shrinkA=0, shrinkB=0))
ax_a3.text(np.pi * 0.75, r_arrow + 0.15, "Sinusoidal\nphase", rotation=45, ha="center", va="center", fontsize=FONT_TINY)

ax_a3.set_yticks([0.5, 1.0], ["", ""])                          # rings only, no numbers inside

# --- the radius as a small ruler under the right half of the circle: centre (0) to edge (1)
ax_a3_scale = axes_mm(fig, COLUMNS[0] - 1 + 12, ROWS[0] + 2 + 24 + 4.5, 12, 0.1)
ax_a3_scale.set_xlim(0, 1)
ax_a3_scale.set_xticks([0, 0.5, 1], ["0", "0.5", "1"], fontsize=FONT_TINY)
ax_a3_scale.set_yticks([])
ax_a3_scale.spines["left"].set_visible(False)
ax_a3_scale.tick_params(length=1.5, pad=1)
ax_a3_scale.set_xlabel("Accuracy $R^2$ (radius)", fontsize=FONT_TINY, labelpad=1)
ax_a3.set_xticks(np.pi * np.arange(0, 2, 0.5), ["0", "0.5π", "π", "1.5π"], fontsize=FONT_TINY)
ax_a3.tick_params(pad=-5)
ax_a3.grid(lw=0.3, color="0.7")
ax_a3.spines["polar"].set_linewidth(0.5)
ax_a3.legend(title="Sinusoidal\nfrequency " "$f$", loc="center left", bbox_to_anchor=(1.06, 0.7), fontsize=FONT_TINY,
             title_fontsize=FONT_TINY, borderaxespad=0, handlelength=1.2, labelspacing=0.3)

ax_a3.text(0.5, 1.18, f"$g$ = {G_POLAR:g} nA, $I_0$ = {I0:g} nA", transform=ax_a3.transAxes,
           ha="center", va="bottom", fontsize=FONT_SMALL)

# =============================================================================
# PANEL a(ii): profiles for different input phases and couplings
# =============================================================================
label_mm(fig, LETTERS[1], ROWS[0] - 6, "(ii)", fontweight="normal")
ax_a4 = axes_mm(fig, COLUMNS[1], ROWS[0], WIDTH, HEIGHT)

for g, ls in zip(GS_PHASE, STYLES):
    for phase, color in zip(PHASES, COLORS_PHASE):
        ax_a4.plot(FREQS, D["b2"][g, phase], color=color, lw=0.7, ls=ls,
                   label=f"{phase:g}π" if g == GS_PHASE[0] else None)

ax_a4.set_xlim(0, FREQS[-1])
ax_a4.set_xlabel(X_FREQ)
ax_a4.set_ylabel(Y_R2)
style_legend(ax_a4, [f"$g$ = {g:g} nA" for g in GS_PHASE], title="Coupling strength",
             title_fontsize=FONT_TINY, loc="upper right", handlelength=1.5)
ax_a4.legend(title="Sinusoidal phase", ncol=4, loc="upper right", bbox_to_anchor=(0.95, 1.2),
             fontsize=FONT_TINY, title_fontsize=FONT_TINY, borderaxespad=0.2, handlelength=1.2,
             columnspacing=0.8)
ax_a4.text(0.27, 0.87, f"$I_0$ = {I0:g} nA", transform=ax_a4.transAxes,
           ha="center", va="bottom", fontsize=FONT_TINY)

# =============================================================================
# PANEL a(iii): profiles with and without the input
# =============================================================================
label_mm(fig, LETTERS[2], ROWS[0] - 6, "(iii)", fontweight="normal")
ax_a1 = axes_mm(fig, COLUMNS[2], ROWS[0], WIDTH, HEIGHT)

for g, color in zip(GS_CONTROL, (COLOR_RESONANT, COLOR_SMOOTH)):
    ax_a1.plot(FREQS, D["a1_input"][g], color=color, lw=0.8, ls="--")
    ax_a1.plot(FREQS, D["a1_control"][g], color=color, lw=0.8, label=f"$g$ = {g:g} nA")

ax_a1.set_xlim(0, FREQS[-1])
ax_a1.set_xlabel(X_FREQ)
ax_a1.set_ylabel(Y_R2)
style_legend(ax_a1, ["without sinusoidal input", "with sinusoidal input"], loc="upper right", bbox_to_anchor=(0.8, 1.1),
             handlelength=1.5)
ax_a1.legend(title="Coupling strength", title_fontsize=FONT_TINY, loc="upper right", bbox_to_anchor=(1.1, 0.83), handlelength=1.5,
             fontsize=FONT_TINY, borderaxespad=0.2)
ax_a1.text(0.38, 0.8, f"$I_0$ = {I0:g} nA", transform=ax_a1.transAxes,
           ha="center", va="bottom", fontsize=FONT_TINY)

# =============================================================================
# PANEL a(iv): heatmap of the R^2 without input (negative values shown as zero)
# =============================================================================
label_mm(fig, LETTERS[3], ROWS[0] - 6, "(iv)", fontweight="normal")
NARROWER = 4.0                                  # mm taken off the right side of panel a(iv)
ax_a2 = axes_mm(fig, COLUMNS[3], ROWS[0], WIDTH - 5 - NARROWER, HEIGHT)
ax_a2_bar = axes_mm(fig, COLUMNS[3] + WIDTH - 4 - NARROWER, ROWS[0], 1.5, HEIGHT)

r2_control = np.clip(D["a2_control"], 0, None)                  # negative R^2 -> 0; NaN stays NaN
half = (FREQS[1] - FREQS[0]) / 2
image = ax_a2.imshow(r2_control, origin="lower", aspect="auto", cmap="Reds", vmin=0, vmax=0.02,
                     interpolation="nearest",
                     extent=[FREQS[0] - half, FREQS[-1] + half, -0.5, len(GS) - 0.5])

for spine in ax_a2.spines.values():
    spine.set_visible(True)
ax_a2.set_yticks([GS.index(g) for g in G_TICKS], [f"{g:g}" for g in G_TICKS])
ax_a2.set_xlabel("Target frequency $f$ (Hz)")
ax_a2.set_ylabel("Coupling strength $g$ (nA)")
ax_a2.text(0.5, 1.02, f"without sinusoidal input, $I_0$ = {I0:g} nA", transform=ax_a2.transAxes,
           ha="center", va="bottom", fontsize=FONT_SMALL)
bar_a2 = fig.colorbar(image, cax=ax_a2_bar, ticks=[0, 0.01, 0.02])
bar_a2.set_label(Y_R2, fontsize=FONT_SMALL, labelpad=1)
bar_a2.ax.tick_params(labelsize=FONT_TINY, length=1.5)
bar_a2.outline.set_linewidth(0.5)

# =============================================================================
# PANEL b(i): input amplitude
# =============================================================================
label_mm(fig, LETTERS[0], ROWS[1] - 6, r"$\mathbf{b}$(i)", fontweight="normal")
ax_b1 = axes_mm(fig, COLUMNS[0], ROWS[1], WIDTH, HEIGHT)

for amplitude, color in zip(AMPLITUDES, COLORS_A):
    mean, sem = D["c"][amplitude]
    ax_b1.plot(FREQS, mean, color=color, lw=0.8, label=f"{amplitude:g} nA")
    ax_b1.fill_between(FREQS, mean - sem, mean + sem, color=color, alpha=0.2, lw=0)

ax_b1.set_xlim(0, FREQS[-1])
ax_b1.set_xlabel(X_FREQ)
ax_b1.set_ylabel(Y_R2)
ax_b1.legend(title="Input amplitude $h$", loc="upper right", fontsize=FONT_TINY,
            title_fontsize=FONT_TINY, borderaxespad=0.2, handlelength=1.5)
ax_b1.text(0.5, 1.02, f"$g$ = {G_AMPLITUDES:g} nA, $I_0$ = {I0:g} nA", transform=ax_b1.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)

# =============================================================================
# PANEL b(ii): constant current, one panel per coupling
# =============================================================================
label_mm(fig, LETTERS[1], ROWS[1] - 6, "(ii)", fontweight="normal")
label_mm(fig, LETTERS[2], ROWS[1] - 6, "(iii)", fontweight="normal")
ax_b2 = axes_mm(fig, COLUMNS[1], ROWS[1], WIDTH, HEIGHT)
ax_b3 = axes_mm(fig, COLUMNS[2], ROWS[1], WIDTH, HEIGHT)

# --- (i): one coupling
for current, color in zip(I0S, COLORS_I0):
    ax_b2.plot(FREQS, D["d"][G_I0_FIRST, current], color=color, lw=0.8,
               label=f"$I_0$ = {current:g} nA")
ax_b2.set_xlim(0, FREQS[-1])
ax_b2.set_xlabel(X_FREQ)
ax_b2.set_ylabel(Y_R2)
ax_b2.legend(title="Background input", loc="upper right", fontsize=FONT_TINY, title_fontsize=FONT_TINY, ncol=2, borderaxespad=0.2, handlelength=1.5)
ax_b2.text(0.5, 1.02, f"$g$ = {G_I0_FIRST:g} nA, $h$ = {A:g} nA", transform=ax_b2.transAxes, ha="center",
           va="bottom", fontsize=FONT_SMALL)

# --- (iii): two couplings, one line style each
for g, ls in zip(GS_I0_SECOND, STYLES):
    for current, color in zip(I0S, COLORS_I0):
        ax_b3.plot(FREQS, D["d"][g, current], color=color, lw=0.8, ls=ls,
                   label=f"$I_0$ = {current:g} nA" if g == GS_I0_SECOND[0] else None)
ax_b3.set_xlim(0, FREQS[-1])
ax_b3.set_xlabel(X_FREQ)
ax_b3.set_ylabel(Y_R2)
style_legend(ax_b3, [f"$g$ = {g:g} nA" for g in GS_I0_SECOND], title="Coupling strength",
             title_fontsize=FONT_TINY, loc="upper right", bbox_to_anchor=(0.88, 0.95), handlelength=1.5)
ax_b3.legend(title="Background input", loc="upper right", bbox_to_anchor=(1.1, 0.58), fontsize=FONT_TINY, title_fontsize=FONT_TINY, borderaxespad=0.2,
             handlelength=1.5)
ax_b3.text(0.5, 1.02, f"$h$ = {A:g} nA", transform=ax_b3.transAxes, ha="center",
           va="bottom", fontsize=FONT_SMALL)

# =============================================================================
# PANEL c: connection probability (colours) and coupling (line styles)
# =============================================================================
label_mm(fig, LETTERS[3], ROWS[1] - 6, "c")
ax_c = axes_mm(fig, COLUMNS[3], ROWS[1], WIDTH, HEIGHT)

for g, ls in zip(GS_P, STYLES):
    for p, color in zip(PS, COLORS_P):
        ax_c.plot(FREQS, D["e"][g, p], color=color, lw=0.7, ls=ls,
                  label=f"$p$ = {p:g}" if g == GS_P[0] else None)

ax_c.set_xlim(0, FREQS[-1])
ax_c.set_xlabel(X_FREQ)
ax_c.set_ylabel(Y_R2)
style_legend(ax_c, [f"$g$ = {g:g} nA" for g in GS_P], title="Coupling strength", title_fontsize=FONT_TINY, loc="upper right", bbox_to_anchor=(1.1, 0.75), handlelength=1.5)
ax_c.legend(ncol=2, title="Connection probability", title_fontsize=FONT_TINY, loc="upper right", bbox_to_anchor=(0.97, 1.02), fontsize=FONT_TINY,
            borderaxespad=0.2, handlelength=1.2, columnspacing=0.8)
ax_c.text(0.5, 1.02, f"$h$ = {A:g} nA, $I_{{0}}$ = {I0:g} nA", transform=ax_c.transAxes, ha="center",
           va="bottom", fontsize=FONT_SMALL)

# =============================================================================
# PANEL d: the resonance index, from example profiles
# =============================================================================
label_mm(fig, LETTERS[0], ROWS[2] - 6, r"$\mathbf{d}$(i)", fontweight="normal")
label_mm(fig, LETTERS[1], ROWS[2] - 6, "(ii)", fontweight="normal")
label_mm(fig, LETTERS[2], ROWS[2] - 6, "(iii)", fontweight="normal")
ax_d1 = axes_mm(fig, COLUMNS[0], ROWS[2], WIDTH, HEIGHT)        # resonant profile and its fit
ax_d2 = axes_mm(fig, COLUMNS[1], ROWS[2], WIDTH, HEIGHT)        # smoother profiles and their fits
ax_d3 = axes_mm(fig, COLUMNS[2], ROWS[2], WIDTH, HEIGHT)        # residuals of all examples

examples = [(ax_d1, G_RESONANT, COLOR_RESONANT)]
examples += [(ax_d2, g, color) for g, color in zip(GS_SMOOTHER, (COLOR_MIDDLE, COLOR_SMOOTH))]
for ax, g, color in examples:
    r2, fit, P_example = D["f"][g]
    # (i), (ii): the profile, its fit, and the residuals as the shaded area between them
    ax.fill_between(FREQS, fit, r2, color=color, alpha=0.3, lw=0,
                label="residual" if g in (G_RESONANT, GS_SMOOTHER[0]) else None)
    ax.plot(FREQS, r2, color=color, lw=0.8, label=f"$R^2(f)$, $g$ = {g:g} nA")
    ax.plot(FREQS, fit, color="k", lw=0.6, ls=(0, (3, 2)),
            label="fit $F(f)$" if g in (G_RESONANT, GS_SMOOTHER[0]) else None)
    # (iii): the residuals, and +-P as dotted lines
    ax_d3.plot(FREQS, r2 - fit, color=color, lw=0.8, label=f"$g$ = {g:g} nA, $P$ = {P_example:.3f}")
    ax_d3.axhline(P_example, color=color, lw=0.5, ls=":")
    ax_d3.axhline(-P_example, color=color, lw=0.5, ls=":")

for ax in (ax_d1, ax_d2):
    ax.set_xlim(0, FREQS[-1])
    ax.set_xlabel(X_FREQ)
    ax.set_ylabel(Y_R2)

# --- legends of f(i) and f(ii): profile, fit, residual, in this order
fit_line = Line2D([], [], color="k", lw=0.6, ls=(0, (3, 2)))

# (i): one legend, in the colour of its profile
ax_d1.legend([Line2D([], [], color=COLOR_RESONANT, lw=0.8), fit_line,
              Patch(facecolor=COLOR_RESONANT, alpha=0.3, lw=0)],
             [f"$R^2(f)$", "fit $F(f)$", "residual"],
             loc="upper right", fontsize=FONT_TINY, borderaxespad=0.2, handlelength=1.8)
ax_d1.text(0.5, 1.02, f"$h$ = {A:g} nA, $I_{{0}}$ = {I0:g} nA", transform=ax_d1.transAxes, ha="center",
           va="bottom", fontsize=FONT_SMALL)
ax_d1.text(0.38, 0.8, f"$g$ = {G_RESONANT:g} nA", transform=ax_d1.transAxes,
           ha="center", va="bottom", fontsize=FONT_TINY)

# (ii), first legend: the couplings, by colour
couplings = ax_d2.legend([Line2D([], [], color=color, lw=0.8) for color in (COLOR_MIDDLE, COLOR_SMOOTH)],
                         [f"$g$ = {g:g} nA" for g in GS_SMOOTHER], title="Coupling strength",
                         title_fontsize=FONT_TINY, loc="upper right", fontsize=FONT_TINY,
                         borderaxespad=0.2, handlelength=1.5)
ax_d2.add_artist(couplings)
# (ii), second legend: the same three entries as in (i), in neutral grey
ax_d2.legend([Line2D([], [], color="0.4", lw=0.8), fit_line, Patch(facecolor="0.4", alpha=0.3, lw=0)],
             ["$R^2(f)$", "fit $F(f)$", "residual"], loc="upper right", bbox_to_anchor=(1.0, 0.62),
             fontsize=FONT_TINY, borderaxespad=0.2, handlelength=1.8)
low = min(ax_d1.get_ylim()[0], ax_d2.get_ylim()[0])           # (i) and (ii) share the R^2 axis
high = max(ax_d1.get_ylim()[1], ax_d2.get_ylim()[1])
ax_d1.set_ylim(low, high)
ax_d2.set_ylim(low, high)
ax_d3.axhline(0, color="k", lw=0.4)
ax_d3.set_xlim(0, FREQS[-1])
ax_d3.set_xlabel(X_FREQ)
ax_d3.set_ylabel("Residual $R^2(f) - F(f)$")
# --- legends of f(iii): couplings (solid, the residuals) and resonance index (dotted, the lines at +-P)
gs_f = [G_RESONANT] + GS_SMOOTHER
colors_f = [COLOR_RESONANT, COLOR_MIDDLE, COLOR_SMOOTH]

couplings = ax_d3.legend([Line2D([], [], color=color, lw=0.8) for color in colors_f],
                         [f"$g$ = {g:g} nA" for g in gs_f], title="Coupling strength",
                         title_fontsize=FONT_TINY, ncol=1, loc="upper center", bbox_to_anchor=(.23, 1.14), fontsize=FONT_TINY,
                         borderaxespad=0.2, handlelength=1.2, columnspacing=0.8)
ax_d3.add_artist(couplings)
ax_d3.legend([Line2D([], [], color=color, lw=0.5, ls=":") for color in colors_f],
             [f"$P$ = {D['f'][g][2]:.3f}" for g in gs_f], title="Resonance index",
             title_fontsize=FONT_TINY, ncol=1, loc="lower center", bbox_to_anchor=(0.85, 0.72), fontsize=FONT_TINY,
             borderaxespad=0.2, handlelength=1.5, columnspacing=0.8)

# =============================================================================
# PANEL e: resonance index versus coupling (g > 0): connectivities (colours)
# and input amplitudes (line styles)
# =============================================================================
label_mm(fig, LETTERS[3], ROWS[2] - 6, "e")
ax_e = axes_mm(fig, COLUMNS[3], ROWS[2], WIDTH, HEIGHT)

for amplitude, ls in zip(AMPLITUDES_INDEX, STYLES):
    for (conn, name), color in zip(CONNS_INDEX.items(), COLORS_CONN):
        mean, sem = D["g"][amplitude, conn]
        ax_e.plot(GS_INDEX, mean, color=color, lw=0.8, ls=ls,
                  label=name if amplitude == AMPLITUDES_INDEX[0] else None)
        ax_e.fill_between(GS_INDEX, mean - sem, mean + sem, color=color, alpha=0.2, lw=0)

ax_e.set_xscale("log")
ax_e.set_ylim(0, None)
ax_e.set_xlabel("Coupling strength $g$ (nA)")
ax_e.set_ylabel("Resonance index $P$")
style_legend(ax_e, [f"{amplitude:g} nA" for amplitude in AMPLITUDES_INDEX], title="Input amplitude $h$", loc="upper right",
             bbox_to_anchor=(0.6, 1.), title_fontsize=FONT_TINY, handlelength=1.5)
ax_e.legend(title="Connectivity rank", loc="upper right", bbox_to_anchor=(1.05, 0.9), ncol=1, fontsize=FONT_TINY, title_fontsize=FONT_TINY, borderaxespad=0.2,
            handlelength=1.5)
ax_e.text(0.5, 1.02, f"$I_{{0}}$ = {I0:g} nA", transform=ax_e.transAxes, ha="center",
           va="bottom", fontsize=FONT_SMALL)

# =============================================================================
# SAVE
# =============================================================================
save(fig, "supp_figure_2")
