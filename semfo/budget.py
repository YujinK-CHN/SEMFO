"""
Function-evaluation budget: the common currency that makes methods comparable.

One call of one task function on one solution costs 1. Methods evaluate through
budget.functions, which counts; diagnostics for the log use budget.raw, which
does not. A generation starts only if one the size of the last still fits, so
the budget is never exceeded.
"""
from tqdm import tqdm


class Budget:

    def __init__(self, functions, max_fes, log_points):
        self.raw = functions
        self.functions = [self._counted(f) for f in functions]
        self.max_fes = max_fes
        self.used = 0
        self._interval = max_fes / log_points
        self._next_log = 0
        self._start = 0

    def _counted(self, f):
        def call(x):
            self.used += 1
            return f(x)
        return call

    def _fits_another(self):
        return self.used + (self.used - self._start) <= self.max_fes

    def generations(self):
        t = 0
        # disable=None: no progress bar when the output is a log file
        with tqdm(total=self.max_fes, unit='FE', mininterval=5, disable=None) as bar:
            while True:
                self._start = self.used
                yield t
                if self.used == self._start:
                    raise RuntimeError('A generation used no evaluations.')
                bar.update(self.used - bar.n)
                if not self._fits_another():
                    return
                t += 1

    def log_due(self):
        """Call once per generation, after its evaluations. Always true for the last one."""
        if self.used < self._next_log and self._fits_another():
            return False
        while self._next_log <= self.used:
            self._next_log += self._interval
        return True
