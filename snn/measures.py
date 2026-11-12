"""Measures of spontaneous activity (spec 4.3)."""
import numpy as np

from .inputs import participation_ratio
from .params import N, n_min


def firing_rates(neurons, window):
    """Per-neuron rate in Hz from the spikes of a window of `window` ms."""
    return np.bincount(neurons, minlength=N) / (window / 1000.0)


def isi_cv(times, neurons):
    """Per-neuron s.d. / mean of the interspike intervals; NaN below n_min spikes."""
    order = np.argsort(neurons, kind="stable")          # keeps the time order
    counts = np.bincount(neurons, minlength=N)
    cv = np.full(N, np.nan)
    for i, t in enumerate(np.split(times[order], np.cumsum(counts)[:-1])):
        if t.size >= n_min:
            isi = np.diff(t)
            cv[i] = isi.std() / isi.mean()
    return cv


def participation_ratio_of_rates(x, bin_ms, windows):
    """Participation ratio of the first `window` ms of x, for each window.
    x: (n_bins, N) rates or spike counts with rows `bin_ms` apart."""
    return np.array([participation_ratio(x[:round(window / bin_ms)]) for window in windows])
