"""Chooses the multi-feature inputs of run_input_dimensionality.sh so that their
dimensionality is sampled uniformly; writes sweeps/dimensionality_inputs.sh.

Why: with a fixed number of inputs per nominal dimensionality d, the measured
dimensionality (participation ratio of the features) is unevenly sampled.

Rule, applied to every set of inputs (frequencies F, K features); it uses the
signals only, never a simulation:
    1. candidates: ids 0 .. POOL - 1 for every d = 1 .. K
    2. a candidate is eligible if, for every target of the set (output ids),
       the mean |correlation| between the target and its features lies in
       BAND: the relation between input and target is then the same at every
       input dimensionality
    3. bins of width BIN_WIDTH of the measured dimensionality, from MIN_DIM to
       K. Below MIN_DIM the features are nearly aligned copies of one signal;
       such inputs are encoded worse the better they are aligned, so they are
       left out
    4. the range kept is the longest run of neighbouring bins that each hold at
       least PER_BIN eligible candidates (the highest dimensionalities are rare)
    5. in every bin of that range the first PER_BIN eligible candidates are
       taken, in the order of their id (then d). The id is a random seed, so
       this is a random draw that anyone can repeat.
The inputs of a smaller PER_BIN are therefore among those of a larger one with
the same F, K and targets: BASE (robustness conditions) is part of MAIN.

Usage, from the repository root:   python sweeps/design_dimensionality.py
"""
import multiprocessing
import os
import re
import sys
from pathlib import Path

N_WORKERS = min(32, os.cpu_count())
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"                  # must be set before numpy is imported

import numpy as np                              # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from snn.inputs import parse_spec, make_signal, participation_ratio     # noqa: E402
from snn.params import t_stim                   # noqa: E402

A = 0.1                                         # nA, amplitude of every sinusoid
BIN_WIDTH = 0.25                                # of the input dimensionality
MIN_DIM = 1.5                                   # lowest input dimensionality kept
BAND = (0.10, 0.20)                             # mean |correlation| between a target and the features
F_MAIN = "4:4:52"                               # Hz, frequencies of the main sweep
OUTPUT = HERE / "dimensionality_inputs.sh"

# frequencies of the numbered sets, from signals.sh
SET_F = {int(number): freqs for number, freqs in
         re.findall(r"SET_F\[(\d+)\]=([\d,]+);", (HERE / "signals.sh").read_text())}

# name of the list: (frequencies, K, candidates per d, inputs per bin, output ids of the targets)
DESIGNS = {
    "MAIN": (F_MAIN, 5, 8000, 60, (0, 1)),      # main Figure 4
    "BASE": (F_MAIN, 5, 8000, 15, (0, 1)),      # other couplings, connectivities, currents, targets
    "K3": (F_MAIN, 3, 2000, 15, (0,)),
    "K7": (F_MAIN, 7, 2000, 15, (0,)),
    **{f"SET{number}": (SET_F[number], 5, 2000, 15, (0,)) for number in (2, 3, 4, 10, 50)},
}


def unit(signal):
    """Columns with zero mean and unit norm: their products are correlations."""
    signal = signal - signal.mean(axis=0)
    return signal / np.linalg.norm(signal, axis=0)


def measure(job):
    """Of one candidate: its dimensionality, and for each target the mean |correlation|
    between the target and the features."""
    freqs, k, d, seed, targets = job
    signal = make_signal(parse_spec(f"multifeature:F={freqs},A={A:g},k={k},d={d},id={seed}"), "input", t_stim)
    target_signals = np.column_stack(
        [make_signal(parse_spec(f"multifeature:F={freqs},A={A:g},k=1,d=1,id={target}"), "target", t_stim)[:, 0]
         for target in targets])
    return [participation_ratio(signal), *np.abs(unit(signal).T @ unit(target_signals)).mean(axis=0)]


def candidates(freqs, k, pool, targets, workers):
    """Array (K, pool, 1 + targets), row d - 1, column id: dimensionality, then the mean
    |correlation| with each target."""
    jobs = [(freqs, k, d, seed, targets) for d in range(1, k + 1) for seed in range(pool)]
    return np.array(workers.map(measure, jobs, chunksize=200)).reshape(k, pool, 1 + len(targets))


def select(measures, per_bin):
    """The rule of the docstring. Returns the chosen (d, id) pairs in the order of
    their bins, the edges of all bins, the eligible candidates per bin and the kept
    range (first bin, bin after the last)."""
    k = measures.shape[0]
    dims, correlations = measures[..., 0], measures[..., 1:]
    edges = MIN_DIM + BIN_WIDTH * np.arange(round((k - MIN_DIM) / BIN_WIDTH) + 1)
    eligible = ((correlations >= BAND[0]) & (correlations < BAND[1])).all(axis=-1) & (dims >= MIN_DIM)
    bins = np.clip(np.digitize(dims, edges) - 1, 0, len(edges) - 2)
    counts = np.bincount(bins[eligible], minlength=len(edges) - 1)
    full = np.append(counts >= per_bin, False)
    best, start = (0, 0), None
    for b, ok in enumerate(full):               # the longest run of full bins
        if ok and start is None:
            start = b
        if not ok and start is not None:
            if b - start > best[1] - best[0]:
                best = (start, b)
            start = None
    chosen = []
    for b in range(*best):
        d_index, seeds = np.nonzero((bins == b) & eligible)
        order = np.lexsort((d_index, seeds))[:per_bin]          # by id, then d
        chosen += [(int(d_index[i]) + 1, int(seeds[i])) for i in order]
    return chosen, edges, counts, best


def main():
    lines = ["# Multi-feature inputs with uniformly sampled dimensionality, written by",
             "# sweeps/design_dimensionality.py, which documents the rule; do not edit.",
             f"# DIM_<name> = \"d:id d:id ...\"; bins of width {BIN_WIDTH:g} of the input dimensionality from "
             f"{MIN_DIM:g};",
             f"# mean |correlation| between each target and the features in [{BAND[0]:g}, {BAND[1]:g})."]
    pools = {}
    with multiprocessing.get_context("fork").Pool(N_WORKERS) as workers:
        for name, (freqs, k, pool, per_bin, targets) in DESIGNS.items():
            if (freqs, k, pool, targets) not in pools:
                print(f"{name}: {k * pool} candidates", flush=True)
                pools[freqs, k, pool, targets] = candidates(freqs, k, pool, targets, workers)
            chosen, edges, counts, (first, last) = select(pools[freqs, k, pool, targets], per_bin)
            print(f"{name}: F = {freqs}, K = {k}, targets {targets}: eligible candidates per bin {counts.tolist()}")
            print(f"{name}: kept {edges[first]:g} to {edges[last]:g}: {last - first} bins x {per_bin} "
                  f"= {len(chosen)} inputs, highest id {max(seed for _, seed in chosen)}", flush=True)
            lines.append(f"# {name}: F = {freqs}, K = {k}, {pool} candidates per d, {per_bin} per bin, "
                         f"targets {','.join(map(str, targets))}, dimensionality {edges[first]:g} to "
                         f"{edges[last]:g}, {len(chosen)} inputs")
            lines.append(f"DIM_{name}=\"{' '.join(f'{d}:{seed}' for d, seed in chosen)}\"")
    OUTPUT.write_text("\n".join(lines) + "\n")
    print(f"written: {OUTPUT}")


if __name__ == "__main__":
    main()
