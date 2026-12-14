"""
Per-run CSV log, one file per seed (seed<N>.csv), one row per logged generation:

    generation, fes,
    fitness_task_k      population mean cost on task k
    min_fitness_task_k  best cost on task k in the current population
    max_fitness_task_k  worst
    diversity

`fes` is the number of function evaluations used so far; plot against it, not
against generation, because methods spend different amounts per generation.

The file is called seed<N>.csv.part until the run completes, so a seed<N>.csv is
always a finished run.
"""
import csv
import os

import numpy as np


def score_all(population, functions):
    """(population, task) cost matrix of every individual on every task."""
    return np.array([[f(x) for f in functions] for x in population])


class RunLogger:

    def __init__(self, round_dir, seed, K):
        os.makedirs(round_dir, exist_ok=True)
        self.path = os.path.join(round_dir, f'seed{seed}.csv')
        self._fh = open(self.path + '.part', 'w', newline='')
        self._writer = csv.writer(self._fh)
        self._writer.writerow(['generation', 'fes']
                              + [f'{stat}fitness_task_{k}' for stat in ('', 'min_', 'max_') for k in range(K)]
                              + ['diversity'])

    def log_generation(self, t, fes, population, cost):
        spread = np.mean(np.std(population, axis=0))
        self._writer.writerow([t, fes, *cost.mean(axis=0), *cost.min(axis=0), *cost.max(axis=0),
                               spread / (1 + spread)])
        self._fh.flush()

    def close(self):
        self._fh.close()

    def finish(self):
        """Call only when the run completed."""
        self.close()
        os.replace(self.path + '.part', self.path)
