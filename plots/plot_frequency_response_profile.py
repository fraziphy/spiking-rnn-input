"""Frequency response (run_frequency_response_profile.sh): encoding R^2 of
single sinusoids, 4-160 Hz, versus coupling and connectivity rank.

Resonance index: for every network realization, the profile R^2(f) is fitted
with a stretched exponential B(f) = a exp(-(f/tau)^beta) + c and the residual
RMS P = sqrt(mean_f (R^2(f) - B(f))^2) is taken; P is averaged over the
realizations (mean and s.e.m.). Figures: the profiles of the unstructured
network stacked by g, P versus g per rank, and a heatmap of P over (g, rank)."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from common import G_LISTS, decoded, curves, save, report_missing

# --- values of the sweep (keep in step with run_frequency_response_profile.sh)
NETS = range(5)
GS = G_LISTS["G17"]
RANKS = [1, 2, 3, 5, 7, 10]
UNSTRUCTURED = "p0.1"                           # shown as rank 1000
I0 = 1.6                                        # nA
A = 0.3                                        # nA
FREQS = np.arange(4, 161, 2)                    # Hz


def stretched_exponential(f, a, tau, beta, c):
    return a * np.exp(-(f / tau) ** beta) + c


def fit_baseline(f, r2):
    """Least-squares fit of the stretched exponential from several starts;
    returns B(f) on the same frequencies."""
    ok = np.isfinite(r2)
    lower, upper = [0, 1, 0.1, -0.5], [2, 500, 5, 1]
    starts = [[max(r2[ok][0] - r2[ok][-1], 0.01), tau, beta, r2[ok][-1]]
              for tau in (10, 30, 100) for beta in (0.5, 1, 2)]
    best = min((least_squares(lambda p: stretched_exponential(f[ok], *p) - r2[ok],
                              x0=np.clip(s, lower, upper), bounds=(lower, upper))
                for s in starts), key=lambda result: result.cost)
    return stretched_exponential(f, *best.x)


def profiles(conn, g):
    """R^2 versus frequency, array (nets, freqs)."""
    return curves(NETS, FREQS, lambda net, f: decoded(net, conn, g, I0, f"sinusoid:f={f},A={A}"))


def residual_rms(per_net):
    """P of each realization: RMS of the residuals from its own fit."""
    return np.array([np.sqrt(np.nanmean((row - fit_baseline(FREQS, row)) ** 2)) for row in per_net])


# --- data
conns = [f"rank{r}" for r in RANKS] + [UNSTRUCTURED]
labels = [str(r) for r in RANKS] + ["1000 (unstr.)"]
P = np.full((len(GS), len(conns), len(NETS)), np.nan)         # (g, connectivity, net)
unstructured = {}
for i, g in enumerate(GS):
    print(f"g = {g:g}", flush=True)
    for j, conn in enumerate(conns):
        rows = profiles(conn, g)
        if conn == UNSTRUCTURED:
            unstructured[g] = rows
        if np.isfinite(rows).any():
            P[i, j] = residual_rms(rows)
P_mean, P_sem = np.nanmean(P, axis=2), np.nanstd(P, axis=2) / np.sqrt(len(NETS))

# --- figure 1: stacked profiles of the unstructured network, with the fit of the mean
fig, ax = plt.subplots(figsize=(5, 0.75 * len(GS) + 1))
colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(GS)))
step = 1.1
for i, (g, color) in enumerate(zip(GS, colors)):
    mean = np.nanmean(unstructured[g], axis=0)
    base = i * step
    ax.fill_between(FREQS, base, base + mean, color=color, alpha=0.6, lw=0)
    ax.plot(FREQS, base + mean, color=color, lw=1)
    ax.plot(FREQS, base + fit_baseline(FREQS, mean), color="k", lw=0.6, ls="--")
    ax.text(FREQS[-1], base + 0.5, f"g = {g:g}", ha="right", va="center", fontsize=8)
ax.plot([0, 0], [0, 1], color="k", lw=1.5, clip_on=False)
ax.text(-3, 0, "0", ha="right", va="center", fontsize=8)
ax.text(-3, 1, "1", ha="right", va="center", fontsize=8)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("Input frequency (Hz)")
ax.set_ylabel("Input reconstruction accuracy R²  (dashed: stretched-exponential fit)")
ax.set_title(f"unstructured network ({UNSTRUCTURED}), mean over {len(NETS)} realizations")
save(fig, "frequency_response_profiles")

# --- figure 2: residual RMS versus g per rank
fig, ax = plt.subplots(figsize=(5, 3.6))
greys = list(plt.cm.Greys(np.linspace(0.35, 1, len(RANKS)))) + ["C0"]
for j, (label, color) in enumerate(zip(labels, greys)):
    ax.errorbar(GS, P_mean[:, j], P_sem[:, j], color=color, marker="o", ms=3, lw=1.2,
                capsize=2, label=f"R = {label}")
ax.set_xscale("log")
ax.set_xlabel("Coupling strength g (nA)")
ax.set_ylabel("Residual RMS P (mean ± s.e.m.)")
ax.legend(ncol=2)
save(fig, "frequency_response_resonance_vs_g")

# --- figure 3: heatmap of the residual RMS over (g, rank)
fig, ax = plt.subplots(figsize=(4.5, 5))
im = ax.imshow(P_mean, origin="lower", aspect="auto", cmap="magma")
ax.set_xticks(range(len(conns)), labels, rotation=45, ha="right")
ax.set_yticks(range(len(GS)), [f"{g:g}" for g in GS])
ax.set_xlabel("Connectivity rank R")
ax.set_ylabel("Coupling strength g (nA)")
fig.colorbar(im, ax=ax, label="Residual RMS P")
save(fig, "frequency_response_resonance_heatmap")

np.savez(FIGURES_DATA := "figures/frequency_response_resonance.npz", g=GS, conns=conns,
         P=P, P_mean=P_mean, P_sem=P_sem)
print(f"saved {FIGURES_DATA}")
report_missing()
plt.show()
