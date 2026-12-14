"""
Named benchmark presets, replacing the func_low_similarity / func_high_similarity
lists that used to be hand-assembled inline in run.py.

Each preset is a list of cost functions (one per task) built from the MTSOO
task classes in mtsoo.tasks. Add a new preset by adding a key here -- no other
file needs to change.
"""
from mtsoo import CI_HS, CI_MS, CI_LS, NI_HS, NI_MS


def _low_similarity():
    # CI_MS + CI_LS + NI_MS: 3 task-pairs -> 6 tasks, K=6
    return CI_MS().functions + CI_LS().functions + NI_MS().functions


def _high_similarity():
    # CI_HS + NI_HS: 2 task-pairs -> 4 tasks, K=4
    return CI_HS().functions + NI_HS().functions


BENCHMARK_PRESETS = {
    'low_similarity': _low_similarity,
    'high_similarity': _high_similarity,
}


def make_benchmark(name):
    if name not in BENCHMARK_PRESETS:
        raise ValueError(f'Unknown benchmark {name!r}. Choose one of {sorted(BENCHMARK_PRESETS)}.')
    return BENCHMARK_PRESETS[name]()
