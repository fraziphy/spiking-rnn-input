"""Fixed constants. Times in ms, voltages in mV, currents in nA, capacitance in nF."""

# neurons (spec 1.1)
N = 1000              # number of neurons
dt = 0.1              # ms, integration step
tau_m = 10.0          # ms, membrane time constant
C = 1.0               # nF, membrane capacitance
R = tau_m / C         # MOhm, membrane resistance
v_rest = -70.0        # mV
v_th = -55.0          # mV, spike threshold
v_reset = -75.0       # mV
tau_ref = 2.0         # ms, refractory period

# synapses and input (spec 1.2, 1.4, 2.3)
tau_s = 5.0           # ms, synaptic time constant
p_in = 0.1            # probability of an input connection
rho_min = 0.7         # minimal |correlation| between a copied feature and its source

# initial state (spec 1.5)
init_t_max = (100.0, 500.0)   # ms, range of the per-trial maximal refractory timer
init_a_max = (0.0, 100.0)     # nA, range of the per-trial maximum of each initial current

# durations and trials (spec 1.5, 2, 3)
t_transient = 1000.0  # ms, discarded before every recording
t_stim = 250.0        # ms, stimulated trial
t_spont = 10000.0     # ms, spontaneous recording
n_trials = 100

# analyses (spec 4)
tau_r = 5.0           # ms, rate filter
n_min = 10            # minimal spike count for a CV
pr_eps = 1e-10        # eigenvalues below this are discarded in the participation ratio

# readout: cross-validation and search for the ridge parameter lambda
n_outer = 20          # folds over trials for the reported R^2
n_inner = 5           # folds over trials for choosing lambda
lam_start = (-3, 3)   # first grid: one lambda per decade from 10^-3 to 10^3
lam_points = 5        # lambdas tested between two already tested ones
lam_extend = 2        # decades added when the best lambda is at an edge
lam_tol = 0.001       # stop when the best R^2 improves by less than this
lam_rounds = 10       # maximal number of refinement rounds
r2_floor = 0.01       # at or below this R^2 the fallback lambda is used
lam_fallback = 1e5

# defaults of the command-line arguments that are not constants above
default_net = 0                             # network id
default_conn = "p0.1"                       # pP: unstructured, probability P; rankR: structured
default_g = 1.0                             # nA, coupling strength
default_I0 = 1.6                            # nA, constant external current
default_input = "sinusoid:f=4,A=0.3"        # signal spec, see inputs.parse_spec
