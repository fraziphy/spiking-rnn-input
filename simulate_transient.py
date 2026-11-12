"""Post-transient states of one network (spec 1.5, 3 S2).

Each trial starts from its own random state and runs with the constant current
only. Saves the end states, from which simulate_evoked.py starts; does nothing
if the file exists.
"""
import argparse

import numpy as np

from snn import store
from snn.model import network_arguments, network_params, build_network, initial_state, simulate
from snn.params import n_trials, t_transient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    network_arguments(parser)
    parser.add_argument("--n_trials", type=int, default=n_trials)
    parser.add_argument("--transient", type=float, default=t_transient, help="ms")
    args = parser.parse_args()
    params = network_params(args)
    if store.path("transient", params).exists():
        return

    net = build_network(args)
    states = [simulate(net, initial_state(args.net, trial, args.I0, args.n_trials), None, args.transient)[1]
              for trial in range(args.n_trials)]
    store.save("transient", params,
               **{key: np.array([state[key] for state in states]) for key in states[0]})


if __name__ == "__main__":
    main()
