"""
Named benchmarks. Each entry builds a list of cost functions, one per task,
over the shared search space [0, 1]^50. Every task has minimum cost 0.

  ci_hs ... ni_ls    the nine CEC 2017 two-task problems (arXiv:1706.03470).
                     Optima: ci/pi/ni = complete/partial/no intersection.
                     Landscapes: hs/ms/ls = high/medium/low similarity.
  shift_*            the COD benchmark (Controlled Optimum Distance): seven
                     tasks that are the same at every level except for how far
                     apart their optima are (see _shift). COD_LEVELS lists the
                     five levels COD-0 ... COD-4; the other shift_* levels are
                     extra distances used in earlier checks.
"""
import numpy as np

from mtsoo import CI_HS, CI_MS, CI_LS, PI_HS, PI_MS, PI_LS, NI_HS, NI_MS, NI_LS
from mtsoo.functions import sphere, rosenbrock, ackley, rastrigin, griewank, weierstrass, schwefel

DIM = 50
SHIFT_INSTANCE_SEED = 2017


def bounded_schwefel(z):
    """Schwefel on [-500, 500]. Outside, where the plain function drops below 0,
    z is clipped and a quadratic penalty is added, so the minimum (0) stays unique."""
    inside = np.clip(z, -500, 500)
    return schwefel(inside) + 0.01 * np.sum((z - inside) ** 2)


# function, width of its search range, position of its own optimum
SHIFT_TASKS = [(sphere, 200, 0), (rosenbrock, 100, 1), (ackley, 100, 0),
               (rastrigin, 100, 0), (griewank, 200, 0), (weierstrass, 1, 0),
               (bounded_schwefel, 1000, 420.9687)]
# RMS distance per variable between the optima of two tasks (space width = 1)
SHIFT_LEVELS = {'shift_0': 0.0, 'shift_0002': 0.002, 'shift_0005': 0.005, 'shift_001': 0.01,
                'shift_002': 0.02, 'shift_005': 0.05, 'shift_015': 0.15, 'shift_03': 0.30}
# COD-0 ... COD-4: roughly log-spaced, covering the range where transfer stops paying
COD_LEVELS = ['shift_0', 'shift_0002', 'shift_001', 'shift_005', 'shift_03']


def shift_optima(distance):
    """(K, DIM) optimum positions. The base point keeps every variable at least
    0.1 away from the centre; each task then moves by +-distance/sqrt(2) per
    variable, with orthogonal sign patterns, so all pairs are equally far apart."""
    rng = np.random.default_rng(SHIFT_INSTANCE_SEED)
    base = 0.5 + rng.choice([-1, 1], DIM) * rng.uniform(0.1, 0.25, DIM)
    signs = np.empty((len(SHIFT_TASKS), DIM))
    for k in range(len(SHIFT_TASKS)):
        while True:     # any two patterns differ in exactly half of the variables
            signs[k] = rng.choice([-1, 1], DIM)
            if all(signs[k] @ signs[j] in (-2, 0, 2) for j in range(k)):
                break
    return base + signs * distance / np.sqrt(2)


def _shift(distance):
    optima = shift_optima(distance)
    rng = np.random.default_rng(SHIFT_INSTANCE_SEED + 1)

    def task(f, width, own, optimum):
        rotation = np.linalg.qr(rng.standard_normal((DIM, DIM)))[0]
        return lambda x: f(rotation @ (width * (x - optimum)) + own)

    return [task(*spec, o) for spec, o in zip(SHIFT_TASKS, optima)]


CEC17 = {'ci_hs': CI_HS, 'ci_ms': CI_MS, 'ci_ls': CI_LS,
         'pi_hs': PI_HS, 'pi_ms': PI_MS, 'pi_ls': PI_LS,
         'ni_hs': NI_HS, 'ni_ms': NI_MS, 'ni_ls': NI_LS}

BENCHMARK_GROUPS = {'cec17': list(CEC17), 'cod': COD_LEVELS,
                    'shift_extra': [b for b in SHIFT_LEVELS if b not in COD_LEVELS]}
BENCHMARKS = list(CEC17) + list(SHIFT_LEVELS)


def make_benchmark(name):
    if name in CEC17:
        return CEC17[name]().functions
    return _shift(SHIFT_LEVELS[name])
