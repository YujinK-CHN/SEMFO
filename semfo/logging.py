"""
Shared per-run CSV logger.

Every method previously hand-rolled this block (random filename, header row,
one writerow per generation) -- five near-identical copies. RunLogger is that
block, written once. The schema is unchanged from the original CSVs:

    generation, fitness_task_0..K, min_fitness_task_0..K, max_fitness_task_0..K, diversity

so every existing paper_figures-style script that reads these columns via
pandas keeps working unmodified.

Filenames are now seed-deterministic (seed<N>.csv) instead of a random
6-character hash, so a result file's origin is never ambiguous -- this is the
main thing this module exists to fix, see main.py's round-conflict check for
the other half.
"""
import csv
import os


class RunLogger:

    def __init__(self, round_dir, seed, K):
        os.makedirs(round_dir, exist_ok=True)
        self.path = os.path.join(round_dir, f'seed{seed}.csv')
        self._fh = open(self.path, 'w', newline='')
        self._writer = csv.writer(self._fh)
        header = (['generation']
                  + [f'fitness_task_{i}' for i in range(K)]
                  + [f'min_fitness_task_{i}' for i in range(K)]
                  + [f'max_fitness_task_{i}' for i in range(K)]
                  + ['diversity'])
        self._writer.writerow(header)

    def log_generation(self, t, fitness_values, min_values, max_values, diversity):
        self._writer.writerow([t] + list(fitness_values) + list(min_values)
                               + list(max_values) + [diversity])

    def close(self):
        self._fh.close()
