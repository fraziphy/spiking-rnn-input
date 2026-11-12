"""Evoked activity of one network for one input (spec 3 S3; S4 with --input none).

Every trial starts from its post-transient state (simulate_transient.py) and
receives the same signal. Saves the spikes of all trials (times in ms from
stimulus onset, neurons, trials) and the signal; does nothing if the file exists.
"""
import argparse

import numpy as np

from snn import store
from snn.inputs import parse_spec, make_signal, participation_ratio
from snn.model import network_arguments, network_params, build_network, simulate
from snn.params import t_stim, default_input
from snn.readout import trial_rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    network_arguments(parser)
    parser.add_argument("--duration", type=float, default=t_stim, help="ms")
    parser.add_argument("--input", default=default_input, help="signal spec, see inputs.py")
    parser.add_argument("--save_pr", action="store_true",
                        help="also save the participation ratio of the input and of the rates")
    args = parser.parse_args()
    network = network_params(args)
    params = {**network, "input": parse_spec(args.input)}
    if store.path("evoked", params).exists():
        return

    states = store.load("transient", network)
    n_trials = len(states["t"])
    signal = make_signal(params["input"], "input", args.duration)
    net = build_network(args, signal.shape[1])
    spikes = [simulate(net, {key: value[trial] for key, value in states.items()},
                       signal, args.duration)[0] for trial in range(n_trials)]
    arrays = {"signal": signal, "duration": args.duration, "n_trials": n_trials,
              "times": np.concatenate([times for times, _ in spikes]),
              "neurons": np.concatenate([neurons for _, neurons in spikes]),
              "trials": np.repeat(np.arange(n_trials), [times.size for times, _ in spikes])}
    if args.save_pr:
        pr = np.array([participation_ratio(rates) for rates in trial_rates(arrays)])
        arrays.update(input_pr=participation_ratio(signal), rate_pr_trials=pr,
                      rate_pr_mean=pr.mean(), rate_pr_sd=pr.std())
    store.save("evoked", params, **arrays)


if __name__ == "__main__":
    main()
