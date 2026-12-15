"""
Two files per run. They keep two different evaluations apart:

  external  our measurement, used to compare methods. The same for every method:
            the N survivors of the generation are all scored on all tasks, here,
            without charging the budget.
  internal  the costs the method itself computed and selected with.

seed<N>.csv: summary of the external evaluation, one row per logged generation:

    generation, fes,
    fitness_task_k      mean cost on task k
    min_fitness_task_k  best
    max_fitness_task_k  worst
    diversity

seed<N>.npz: the raw data (T logged generations, N individuals, K tasks):

    generation, fes     (T,)
    external_cost       (T, N, K)
    internal_cost       (T, N, K)  nan where the method did not evaluate that task
    skill_factor        (T, N)     only for methods that have one (mfea, mfeaii)
    (method-specific)   e.g. semfo5: type, task (T, N), offspring_by_couple / successes_by_couple (T, 3)
    final_population    (N, D)     the solutions of the last logged generation

`fes` is the number of function evaluations used so far; plot against it, not
against generation, because methods spend different amounts per generation.

The csv is called seed<N>.csv.part until the run completes, so a seed<N>.csv is
always a finished run, with its npz.
"""
import csv
import os

import numpy as np


class RunLogger:

    def __init__(self, round_dir, seed, functions):
        self.functions = functions
        self._raw = {}
        K = len(functions)
        os.makedirs(round_dir, exist_ok=True)
        self.path = os.path.join(round_dir, f'seed{seed}.csv')
        self._fh = open(self.path + '.part', 'w', newline='')
        self._writer = csv.writer(self._fh)
        self._writer.writerow(['generation', 'fes']
                              + [f'{stat}fitness_task_{k}' for stat in ('', 'min_', 'max_') for k in range(K)]
                              + ['diversity'])

    def log_generation(self, t, fes, population, internal_cost, skill_factor=None, extra=None):
        cost = np.array([[f(x) for f in self.functions] for x in population])
        spread = np.mean(np.std(population, axis=0))
        self._writer.writerow([t, fes, *cost.mean(axis=0), *cost.min(axis=0), *cost.max(axis=0),
                               spread / (1 + spread)])
        self._fh.flush()

        row = {'generation': t, 'fes': fes, 'external_cost': cost.astype(np.float32),
               'internal_cost': np.where(np.isinf(internal_cost), np.nan, internal_cost).astype(np.float32)}
        if skill_factor is not None:
            row['skill_factor'] = skill_factor.astype(np.int16)
        row.update(extra or {})
        for key, value in row.items():
            self._raw.setdefault(key, []).append(value)
        self._final_population = population.copy()

    def close(self):
        self._fh.close()

    def finish(self):
        """Call only when the run completed."""
        self.close()
        with open(self.path[:-len('.csv')] + '.npz', 'wb') as fh:
            np.savez_compressed(fh, final_population=self._final_population,
                                **{key: np.array(rows) for key, rows in self._raw.items()})
        os.replace(self.path + '.part', self.path)
