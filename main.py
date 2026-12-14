"""
Single entry point for every method.

    python main.py --method semfo --benchmark ci_hs --seed 0 --exp-name check

Normally invoked through run.sh.

main.py resolves the benchmark preset, builds the round directory (refusing to
mix two different configurations into one --exp-name, see prepare_round), and
hands the task functions + a plain config dict + a RunLogger to the method
named by --method.

Output: one folder per round (--exp-name), one CSV per seed.

    results/<exp-name>/
        round.json             every setting but the seed, paths and --overwrite
        config_seed<N>.json    every setting, for that seed
        seed<N>.csv            generation, fes, fitness_task_0..K-1, min_fitness_task_0..K-1,
                                max_fitness_task_0..K-1, diversity -- --log-points rows

Every method stops at the same number of function evaluations (semfo/budget.py).

Note: the original run.py/config.yaml system never seeded numpy's RNG -- each
repeat was pure randomness, not reproducible. --seed now actually seeds it
(numpy and random), so two runs with the same --seed and settings reproduce.
"""
import json
import os
import random

import numpy as np

from config import parse_args, round_settings, save_config, to_method_config
import semfo.methods  # noqa: F401  (importing registers every method)
from semfo.benchmarks import make_benchmark
from semfo.budget import Budget
from semfo.logging import RunLogger
from semfo.registry import METHODS

ROUND_FILE = 'round.json'


def _read_round(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def prepare_round(args):
    """Create round_dir, refusing to mix a differently-configured run into it.

    A round is one configuration (round.json); its seeds can be averaged.
    --overwrite replaces the round outright (all of its existing seeds).
    Returns False if there is nothing to do (--skip-finished).
    """
    round_path = os.path.join(args.round_dir, ROUND_FILE)
    seed_path = os.path.join(args.round_dir, f'seed{args.seed}.csv')
    recorded = _read_round(round_path)
    mine = round_settings(args)

    if recorded is not None and recorded != mine:
        if not args.overwrite:
            diffs = sorted(k for k in set(mine) | set(recorded) if mine.get(k) != recorded.get(k))
            shown = ', '.join(f'{k}: {recorded.get(k)!r} -> {mine.get(k)!r}' for k in diffs[:8])
            more = f' (+{len(diffs) - 8} more)' if len(diffs) > 8 else ''
            raise SystemExit(
                f'{args.round_dir} already holds a round with different settings: '
                f'{shown}{more}. A round is one configuration: use another --exp-name, '
                f'or --overwrite to replace it (removes its existing seeds).')
        for f in os.listdir(args.round_dir):
            if f.startswith('seed') and f.endswith(('.csv', '.npz')):
                os.remove(os.path.join(args.round_dir, f))
    elif os.path.exists(seed_path) and not args.overwrite:
        if args.skip_finished:
            return False
        raise SystemExit(f'{seed_path} already exists. Use --overwrite to replace it.')

    os.makedirs(args.round_dir, exist_ok=True)
    if recorded != mine:
        # several seeds may start at once: never leave a half-written round.json
        tmp = f'{round_path}.{os.getpid()}'
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(mine, fh, indent=2, sort_keys=True)
        try:
            os.replace(tmp, round_path)
        except PermissionError:     # Windows: another seed is writing or reading it
            os.remove(tmp)
            if _read_round(round_path) != mine:
                raise
    return True


def main(argv=None):
    args = parse_args(argv)
    functions = make_benchmark(args.benchmark)
    K = len(functions)

    if not prepare_round(args):
        return
    save_config(args, os.path.join(args.round_dir, f'config_seed{args.seed}.json'))

    random.seed(args.seed)      # semfo.probabilistic_choice falls back to random.choice
    np.random.seed(args.seed)

    budget = Budget(functions, args.fes_per_task * K, args.log_points)
    logger = RunLogger(args.round_dir, args.seed, functions)
    method_fn = METHODS.get(args.method)
    config = to_method_config(args)

    print(f'[semfo] {args.method} on {args.benchmark} (K={K}) '
          f'pop_size={args.pop_size} max_fes={budget.max_fes} seed={args.seed} '
          f'-> {logger.path}', flush=True)

    try:
        method_fn(budget, config, logger)
        logger.finish()
    finally:
        logger.close()


if __name__ == '__main__':
    main()
