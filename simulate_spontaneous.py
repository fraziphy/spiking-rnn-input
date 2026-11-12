"""Spontaneous activity of one network and its measures (spec 3 S1, 4.3).

Saves per-neuron rates (Hz), per-neuron ISI CVs and the participation ratio of
the activity in the first `window` ms for each window; does nothing if the
file exists.
"""
import argparse

from snn import store
from snn.measures import firing_rates, isi_cv, participation_ratio_of_rates
from snn.model import network_arguments, network_params, build_network, initial_state, simulate
from snn.params import dt, t_transient, t_spont, tau_r
from snn.readout import spike_counts, rates_from_spikes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    network_arguments(parser)
    parser.add_argument("--transient", type=float, default=t_transient, help="discarded, ms")
    parser.add_argument("--duration", type=float, default=t_spont, help="recorded, ms")
    parser.add_argument("--kernel", type=float, default=tau_r, help="rate filter, ms")
    parser.add_argument("--pr_windows", type=float, nargs="+", default=[t_spont],
                        help="window lengths for the participation ratio of the rates, ms")
    parser.add_argument("--pr_bins", type=float, nargs="*", default=[],
                        help="also from spike counts with these bin widths, ms")
    parser.add_argument("--save_spikes", action="store_true")
    args = parser.parse_args()
    params = {**network_params(args), "transient": args.transient, "duration": args.duration,
              "kernel": args.kernel, "pr_windows": args.pr_windows, "pr_bins": args.pr_bins}
    if store.path("spontaneous", params).exists():
        return

    net = build_network(args)
    _, state = simulate(net, initial_state(args.net, 0, args.I0), None, args.transient)
    (times, neurons), _ = simulate(net, state, None, args.duration)
    rates = rates_from_spikes(times, neurons, args.duration, args.kernel)
    arrays = {"rates": firing_rates(neurons, args.duration), "cv": isi_cv(times, neurons),
              "pr_windows": args.pr_windows,
              "pr": participation_ratio_of_rates(rates, dt, args.pr_windows)}
    if args.pr_bins:
        counts = [spike_counts(times, neurons, args.duration, b) for b in args.pr_bins]
        arrays["pr_bins"] = args.pr_bins            # pr_counts: (bins, windows)
        arrays["pr_counts"] = [participation_ratio_of_rates(x, b, args.pr_windows)
                               for x, b in zip(counts, args.pr_bins)]
    if args.save_spikes:
        arrays.update(times=times, neurons=neurons)
    store.save("spontaneous", params, **arrays)


if __name__ == "__main__":
    main()
