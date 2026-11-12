"""Rates from spikes and the cross-validated ridge readout (spec 4.1, 4.2).

Ridge regression on the rates plus a column of ones, all columns penalized:
W = (X'X + lambda 1)^-1 X'Y. Every fit and every held-out R^2 is computed from
the per-trial matrices X'X and X'Y, so the stacked X is never formed.
"""
import numpy as np
from scipy.signal import lfilter

from .model import make_rng
from .params import (N, dt, tau_r, n_outer, n_inner, lam_start, lam_points, lam_extend,
                    lam_tol, lam_rounds, r2_floor, lam_fallback)


def spike_counts(times, neurons, duration, bin_ms=dt):
    """(duration / bin_ms, N) matrix of spike counts."""
    n_bins = round(duration / bin_ms)
    bins = np.rint(times / dt).astype(int) // round(bin_ms / dt)
    return np.bincount(bins * N + neurons, minlength=n_bins * N).reshape(n_bins, N).astype(float)


def rates_from_spikes(times, neurons, duration, tau=tau_r):
    """(T, N) counts at dt, filtered causally: r[t] = a r[t-1] + (1 - a) x[t]."""
    a = np.exp(-dt / tau)
    return lfilter([1 - a], [1, -a], spike_counts(times, neurons, duration), axis=0)


def trial_rates(evoked):
    """The (T, N) rates of each trial of a file written by simulate_evoked.py."""
    for trial in range(evoked["n_trials"]):
        mask = evoked["trials"] == trial
        yield rates_from_spikes(evoked["times"][mask], evoked["neurons"][mask],
                                float(evoked["duration"]))


def split_fold(G, b, G_all, b_all, test, Y):
    """The ridge problem with the `test` trials held out, in the eigenbasis of the
    training X'X, where the weights for any lambda are train / (evals + lambda)."""
    G_test, b_test = sum(G[i] for i in test), sum(b[i] for i in test)
    evals, Q = np.linalg.eigh(G_all - G_test)
    return {"evals": np.clip(evals, 0.0, None),
            "train": Q.T @ (b_all - b_test),            # X'Y of the training trials
            "test": Q.T @ b_test,                       # X'Y of the held-out trials
            "G_test": Q.T @ G_test @ Q,                 # X'X of the held-out trials
            "ss_y": len(test) * (Y ** 2).sum(axis=0),
            "ss_tot": len(test) * ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)}


def heldout_r2(fold, lams, cols):
    """R^2 over all held-out (trial, time) samples for the target columns `cols`,
    shape (len(lams), len(cols)); sum (y - Xw)^2 = y'y - 2 w'X'y + w'X'Xw."""
    w = fold["train"][:, cols, None] / (fold["evals"][:, None, None] + lams)
    ss_res = (fold["ss_y"][cols, None] - 2 * (w * fold["test"][:, cols, None]).sum(axis=0)
              + (w * np.tensordot(fold["G_test"], w, axes=1)).sum(axis=0))
    return 1 - ss_res.T / fold["ss_tot"][cols]


def choose_lambda(folds, cols):
    """Lambda maximizing the R^2 averaged over inner folds and target columns: a
    decade grid, refined around the best value until R^2 stops improving."""
    def score(lams):
        return np.mean([heldout_r2(fold, np.asarray(lams), cols) for fold in folds], axis=(0, 2))

    def between(lam_a, lam_b):          # values between two lambdas, not within 1% of a tested one
        values = np.geomspace(lam_a, lam_b, lam_points + 2)[1:-1]
        return [lam for lam in values if not any(abs(lam - t) / t < 0.01 for t in tested)]

    lams = 10.0 ** np.arange(lam_start[0], lam_start[1] + 1)
    tested = dict(zip(lams, score(lams)))
    low, high = lams[0], lams[-1]       # range covered so far
    previous = -np.inf
    for round_ in range(lam_rounds):
        best = max(tested, key=tested.get)
        if round_ > 0 and tested[best] > 0 and tested[best] - previous < lam_tol:
            break                       # converged; a negative R^2 keeps the search going
        previous = tested[best]
        grid = sorted(tested)
        i = grid.index(best)
        new = []
        if i == 0:                      # best at the lower edge: three values further down
            new += list(np.geomspace(low / 10 ** lam_extend, low, 4)[:-1])
            low /= 10 ** lam_extend
        if i == len(grid) - 1:          # best at the upper edge: three values further up
            new += list(np.geomspace(high, high * 10 ** lam_extend, 4)[1:])
            high *= 10 ** lam_extend
        left = grid[i - 1] if i > 0 else best / 10
        right = grid[i + 1] if i < len(grid) - 1 else best * 10
        new += between(left, right)
        new += between(best, sorted(tested, key=tested.get)[-2])        # the two best
        tested.update(zip(new, score(new)))
    best = max(tested, key=tested.get)
    return best if tested[best] > r2_floor else lam_fallback


def fit_readout_cv(rates, targets, seed):
    """Cross-validated readout of each target from the same rates.

    rates: one (T, n) array per trial (any iterable); targets: list of (T, q)
    arrays, identical on every trial.
    For each target, lambda is chosen once on all trials by inner CV; R^2 is then
    measured by outer CV, per output dimension and averaged over dimensions.
    Returns r2, shape (n_targets, n_outer), and lam, shape (n_targets,).
    """
    Y = np.hstack(targets)
    cols = np.split(np.arange(Y.shape[1]), np.cumsum([y.shape[1] for y in targets])[:-1])
    G, b = [], []                                       # X'X and X'Y of each trial
    for r in rates:
        X = np.column_stack([r, np.ones(len(r))])
        G.append(X.T @ X)
        b.append(X.T @ Y)
    G_all, b_all, n_trials = sum(G), sum(b), len(G)

    rng = make_rng("cv", seed)
    inner, outer = (np.array_split(rng.permutation(n_trials), k) for k in (n_inner, n_outer))
    folds = [split_fold(G, b, G_all, b_all, test, Y) for test in inner]
    lam = np.array([choose_lambda(folds, c) for c in cols])
    r2 = np.empty((len(targets), n_outer))
    for j, test in enumerate(outer):
        fold = split_fold(G, b, G_all, b_all, test, Y)
        for i, c in enumerate(cols):
            r2[i, j] = heldout_r2(fold, lam[i:i + 1], c).mean()
    return r2, lam
