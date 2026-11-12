"""Network construction and the integrator (spec 1 and 3)."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .params import (N, dt, tau_m, R, v_rest, v_th, v_reset, tau_ref, tau_s, p_in,
                     default_net, default_conn, default_g, default_I0)

ROLES = ("connectivity", "input_matrix", "input", "target", "trial", "cv", "phase")


def make_rng(role, *ids):
    """The only source of randomness: one independent stream per (role, ids)."""
    return np.random.default_rng([ROLES.index(role), *ids])


@dataclass
class Network:
    J: sparse.csc_matrix    # (N, N) recurrent weights, nA
    W_in: np.ndarray        # (N, k) Boolean input matrix
    I0: float               # nA, constant external current


def build_connectivity(net_id, kind, value, g):
    """J = g * M in nA. kind "p": unstructured with connection probability `value`;
    kind "rank": structured with rank `value`. M does not depend on g."""
    rng = make_rng("connectivity", net_id)
    off_diagonal = ~np.eye(N, dtype=bool)
    M = np.zeros((N, N))
    if kind == "p":
        mask = off_diagonal & (rng.random((N, N)) < value)
        w = rng.normal(0.0, 1.0 / np.sqrt(N * value), mask.sum())
        M[mask] = w - w.mean()
    elif kind == "rank":
        U = rng.standard_normal((N, value))
        V = rng.standard_normal((N, value))
        w = (U @ V.T)[off_diagonal]
        w = w - w.mean()
        M[off_diagonal] = w / (w.std() * np.sqrt(N))
    else:
        raise ValueError(f"unknown connectivity kind {kind!r}")
    return sparse.csc_matrix(g * M)


def build_input_matrix(net_id, k):
    """(N, k) Boolean matrix; column m is the same for every k."""
    return make_rng("input_matrix", net_id).random((k, N)).T < p_in


def network_arguments(parser):
    """The four arguments that identify a network, shared by all entry points."""
    parser.add_argument("--net", type=int, default=default_net, help="network id")
    parser.add_argument("--conn", default=default_conn,
                        help="pP: unstructured with connection probability P; "
                             "rankR: structured with rank R")
    parser.add_argument("--g", type=float, default=default_g, help="coupling strength, nA")
    parser.add_argument("--I0", type=float, default=default_I0, help="constant current, nA")


def parse_conn(conn):
    """"p0.1" -> ("p", 0.1); "rank5" -> ("rank", 5)."""
    return ("rank", int(conn[4:])) if conn.startswith("rank") else ("p", float(conn[1:]))


def network_params(args):
    """Canonical description of the network: the first part of every file name."""
    kind, value = parse_conn(args.conn)
    return {"net": args.net, "conn": f"{kind}{value:g}", "g": args.g, "I0": args.I0}


def build_network(args, k=1):
    """Network with k input features from the parsed command-line arguments."""
    kind, value = parse_conn(args.conn)
    return Network(build_connectivity(args.net, kind, value, args.g),
                   build_input_matrix(args.net, k), args.I0)


def initial_state(net_id, trial_id, I0, n_trials=1):
    """Uniform firing-phase initialization, stratified over the trials of a
    network. The firing cycle under I0 alone (period T, refractory period
    included) is cut into n_trials equal intervals; across the trials each
    neuron takes one phase from every interval, in an order given by its own
    random permutation (drawn from the network id, so identical in every
    trial), at a uniform position inside the interval (drawn per trial). With
    n_trials = 1 the phase is uniform over the whole cycle."""
    v_inf = v_rest + R * I0
    if v_inf <= v_th:
        raise ValueError(f"I0 = {I0} nA does not drive the neurons to threshold")
    t_int = tau_m * np.log((v_inf - v_reset) / (v_inf - v_th))
    period = t_int + tau_ref
    order = make_rng("phase", net_id).permuted(np.tile(np.arange(n_trials), (N, 1)), axis=1)
    u = make_rng("trial", net_id, trial_id).uniform(0.0, 1.0, N)
    theta = period / n_trials * (order[:, trial_id] + u)
    integrating = theta < t_int
    v = np.where(integrating, v_inf + (v_reset - v_inf) * np.exp(-theta / tau_m), v_reset)
    remaining = np.where(integrating, 0.0, period - theta)
    return {"v": v,
            "refrac": np.ceil(remaining / dt).astype(int),
            "I": np.full(N, float(I0)),
            "spiked": np.zeros(N, dtype=bool),
            "t": 0.0}


def simulate(net, state, signal, duration):
    """Integrate for `duration` ms starting from `state`.

    signal: (T, k) array in nA, or None for the constant current only.
    Returns (times, neurons) of all spikes, times in ms from the start of the
    call, and the final state.
    """
    v, refrac, I, spiked = (state[key].copy() for key in ("v", "refrac", "I", "spiked"))
    n_steps = round(duration / dt)
    ref_steps = round(tau_ref / dt)
    decay = np.exp(-dt / tau_s)
    J = net.J
    drive = np.zeros((n_steps, 1)) if signal is None else signal @ net.W_in.T   # (T, N)
    steps, neurons = [], []

    for n in range(n_steps):
        # (1) synapses: decay, spikes of the previous step, external current of this step
        I = I * decay + (dt / tau_s) * (net.I0 + drive[n])
        for j in np.flatnonzero(spiked):            # I += J[:, spiked].sum(axis=1)
            column = slice(J.indptr[j], J.indptr[j + 1])
            I[J.indices[column]] += J.data[column]
        # (2) voltage of non-refractory neurons
        active = refrac <= 0
        v[active] += dt * ((v_rest - v[active]) / tau_m + (R / tau_m) * I[active])
        # (3) spikes
        spiked = v >= v_th
        v[spiked] = v_reset
        refrac[spiked] = ref_steps
        fired = np.flatnonzero(spiked)
        steps.append(np.full(fired.size, n))
        neurons.append(fired)
        # (4) timers
        refrac -= 1

    final = {"v": v, "refrac": refrac, "I": I, "spiked": spiked,
             "t": state["t"] + n_steps * dt}
    return (np.concatenate(steps) * dt, np.concatenate(neurons)), final
