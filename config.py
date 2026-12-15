"""
Single source of truth: defaults + argparse, replacing config.yaml.

Every hyper-parameter that used to live in config.yaml is a flag here, with
the same default value config.yaml had. A method function still receives a
plain dict (not an argparse.Namespace) so semfo/methods/*.py's existing
`config['pop_size']`-style bodies don't need touching.
"""
import argparse
import json
import os

from semfo.benchmarks import BENCHMARKS


# Settings that may differ between the seeds of one round: the seed itself
# and where files go. Everything else defines the round (see main.py).
NOT_ROUND_SETTINGS = {'seed', 'round_dir', 'results_dir', 'overwrite', 'skip_finished'}


def _biased_task_type(value):
    """Preserves the legacy sentinel: the string "None" means "no bias",
    anything else is a task index. semfo.py compares against the string
    "None" directly (a quirk of config.yaml's bare `None` -> PyYAML string,
    not Python None -- kept as-is rather than silently "fixed")."""
    return value if value == 'None' else int(value)


def build_parser():
    p = argparse.ArgumentParser(description='SEMFO: run one method on one benchmark.')

    # ───────────────────────── run identity ─────────────────────────
    p.add_argument('--method', required=True,
                    help='Registered method name (see semfo.registry.METHODS).')
    p.add_argument('--benchmark', required=True, choices=BENCHMARKS,
                    help='Named benchmark (semfo/benchmarks.py).')
    p.add_argument('--exp-name', default='check', help='Round name: results/<exp-name>/.')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--results-dir', default='results')
    p.add_argument('--overwrite', action='store_true',
                    help='Replace an existing seed result instead of refusing to.')
    p.add_argument('--skip-finished', action='store_true', dest='skip_finished',
                    help='Do nothing if this seed already has a result (used by run.sh to resume).')

    # ───────────────────────── shared hyper-parameters ───────────────
    p.add_argument('--pop-size', type=int, default=100, dest='pop_size',
                    help='Total population size N, the same for every method (even number). Methods that '
                         'need one subpopulation per task split it themselves.')
    p.add_argument('--fes-per-task', type=int, default=50000, dest='fes_per_task',
                    help='Budget: total function evaluations = fes_per_task * K, for every method.')
    p.add_argument('--log-points', type=int, default=200, dest='log_points',
                    help='Evenly spaced log rows per run (plus the final generation).')
    p.add_argument('--sbxdi', type=float, default=15)
    p.add_argument('--pmdi', type=float, default=15)
    p.add_argument('--pswap', type=float, default=0.5)
    p.add_argument('--dimension', type=int, default=50)

    # ───────────────────────── MFEA ──────────────────────────────────
    p.add_argument('--rmp', type=float, default=0.3, help='Random mating probability (MFEA).')

    # ───────────────────────── SEMFO ─────────────────────────────────
    p.add_argument('--tau', type=float, default=0.5, help='Mating threshold for known skill.')
    p.add_argument('--alpha', type=float, default=0.3,
                    help='Trade-off weight: survival score and loner-mutation ranking.')
    p.add_argument('--max-attempts', type=int, default=50, dest='max_attempts',
                    help='Bidirectional-matching retry cap per generation.')
    p.add_argument('--window', type=int, default=5,
                    help='Diversity history buffer size for the adaptive mode threshold.')
    p.add_argument('--generalist-trigger', type=int, default=5000, dest='generalist_trigger')
    p.add_argument('--specialist-trigger', type=int, default=50, dest='specialist_trigger')
    p.add_argument('--enable-semfo-mutation', action='store_true', dest='enable_semfo_mutation',
                    help='Rank-aware directed mutation for loners (better generalization, hurts diversity).')
    p.add_argument('--biased-task', type=_biased_task_type, default='None', dest='biased_task',
                    help='Task index to explicitly bias the mating preference, or "None".')
    p.add_argument('--bias-strength', type=float, default=1.0, dest='bias_strength')

    # ───────────────────────── SEMFO2 ────────────────────────────────
    p.add_argument('--skill-threshold', type=float, default=0.2, dest='skill_threshold',
                    help='Good at task k if (cost - best_k) / (median_k - best_k) <= this.')
    p.add_argument('--type-mutation', type=float, default=0.05, dest='type_mutation',
                    help='Probability that a child switches type (generalist <-> specialist).')
    p.add_argument('--generalist-share', type=float, default=0.5, dest='generalist_share',
                    help='Share of generalists in the initial population.')

    # ───────────────────────── SEMFO3 ────────────────────────────────
    p.add_argument('--mate-candidates', type=int, default=3, dest='mate_candidates',
                    help='A chooser picks the partner its type likes best among this many random others.')
    p.add_argument('--sbxdi-generalist', type=float, default=2, dest='sbxdi_generalist',
                    help='SBX index for children made by generalists (specialists use --sbxdi).')

    return p


def parse_args(argv=None):
    args = build_parser().parse_args(argv)
    if args.pop_size < 2 or args.pop_size % 2:
        raise SystemExit('--pop-size must be an even number (parents are paired).')
    args.round_dir = os.path.join(args.results_dir, args.exp_name)
    return args


def round_settings(args):
    """What defines the round: every setting but the seed, paths and overwrite."""
    settings = vars(args).copy()
    return {k: v for k, v in settings.items() if k not in NOT_ROUND_SETTINGS}


def save_config(args, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(vars(args), fh, indent=2, sort_keys=True)


def to_method_config(args):
    """The plain dict every semfo/methods/*.py function expects as `config`."""
    return vars(args).copy()
