"""
SEMFO3: generalists and specialists as two complete strategies.

  specialist  "deepen":  seeks partners strong on its own best task; its children
              are made with small crossover steps and swap variables only if
              both parents have the same best task
  generalist  "connect": seeks partners strong where it is weak; its children are
              made with larger crossover steps and always swap

Types are inherited and survival ignores them, so the share of each strategy
follows how well its children survive. Mating, skills, scarcity and survival
are those of semfo2.

Every generation (N individuals, K tasks, everyone evaluated on every task):
  1. skills and attractiveness as in semfo2: q(k) = 1 - (rank on k - 1) / N,
     attractiveness = mean over tasks of q(k) * scarcity(k)
  2. N/2 choosers drawn WITH replacement in proportion to attractiveness; each
     looks at `mate_candidates` random others and takes the one its own type
     likes best (ties at random):
       specialist: q_b on the chooser's best task
       generalist: mean of q_b over tasks, weighted by the chooser's weakness
                   1 - q_a(k)
  3. two children per couple. Each child's type is set first: same-type
     parents -> that type, G x S -> 50/50, then a `type_mutation` chance to
     switch. Its type decides how it is made: SBX with index `sbxdi`
     (specialist) or `sbxdi_generalist` (generalist), polynomial mutation,
     variable swap always (generalist) or only if both parents have the same
     best task (specialist)
  4. the N children are evaluated on all K tasks
  5. survival as in semfo2: each task's best, then quality, no-skill last
"""
from mtsoo import *

from semfo.registry import METHODS
from semfo.methods.semfo2 import GENERALIST, SPECIALIST, task_ranks, attractiveness, survive


def preference(chooser, candidates, q, best_task, chooser_type):
    """How much the chooser likes each candidate, by its own type's rule."""
    if chooser_type == SPECIALIST:
        return q[candidates, best_task[chooser]]
    weakness = 1 - q[chooser]
    if weakness.sum() == 0:
        return q[candidates].mean(1)
    return q[candidates] @ weakness / weakness.sum()


def make_child(p1, p2, child_type, same_best_task, config):
    """One child, made the way its own type makes children."""
    sbxdi = config['sbxdi_generalist'] if child_type == GENERALIST else config['sbxdi']
    c1, c2 = sbx_crossover(p1, p2, sbxdi)
    c1, c2 = mutate(c1, config['pmdi']), mutate(c2, config['pmdi'])
    if child_type == GENERALIST or same_best_task:
        c1, c2 = variable_swap(c1, c2, config['pswap'])
    return c1 if np.random.rand() < 0.5 else c2


@METHODS.register('semfo3')
def semfo3(budget, config, logger):
    functions = budget.functions
    K = len(functions)
    N = config['pop_size']
    D = config['dimension']
    threshold = config['skill_threshold']
    type_mutation = config['type_mutation']
    n_candidates = config['mate_candidates']

    def evaluate(x):
        return np.array([f(x) for f in functions])

    # initialize: random solutions, generalist_share of them generalists
    population = np.random.rand(N, D)
    cost = np.array([evaluate(x) for x in population])
    types = np.full(N, SPECIALIST)
    types[np.random.permutation(N)[:int(round(config['generalist_share'] * N))]] = GENERALIST
    best_so_far = cost.min(0)
    offspring = np.zeros(3, int)    # children per parent couple (GG, GS, SS), cumulative
    successes = np.zeros(3, int)    # of those, new best on at least one task

    for t in budget.generations():
        attract, _ = attractiveness(cost, threshold)
        q = 1 - (task_ranks(cost) - 1) / N
        best_task = np.array([np.random.choice(np.flatnonzero(row == row.max())) for row in q])
        choosers = np.random.choice(N, N // 2, p=attract / attract.sum())

        children, child_types, child_couple = [], [], []
        for a in choosers:
            others = np.delete(np.arange(N), a)
            cand = np.random.choice(others, min(n_candidates, N - 1), replace=False)
            pref = preference(a, cand, q, best_task, types[a])
            b = np.random.choice(cand[pref == pref.max()])

            kid_types = [types[a]] * 2 if types[a] == types[b] else list(np.random.choice([GENERALIST, SPECIALIST], 2))
            kid_types = [1 - k if np.random.rand() < type_mutation else k for k in kid_types]
            same_best = best_task[a] == best_task[b]
            for k in kid_types:
                children.append(make_child(population[a], population[b], k, same_best, config))
            child_types += kid_types
            couple = 0 if types[a] + types[b] == 2 else 1 if types[a] != types[b] else 2
            child_couple += [couple, couple]
        child_types = np.array(child_types)

        child_cost = np.array([evaluate(x) for x in children])
        new_best = (child_cost < best_so_far).any(1)
        np.add.at(offspring, child_couple, 1)
        np.add.at(successes, child_couple, new_best.astype(int))
        best_so_far = np.minimum(best_so_far, child_cost.min(0))

        all_pop = np.vstack([population, children])
        all_cost = np.vstack([cost, child_cost])
        all_types = np.concatenate([types, child_types])
        keep = survive(all_cost, N, threshold)
        population, cost, types = all_pop[keep], all_cost[keep], all_types[keep]

        if budget.log_due():
            logger.log_generation(t, budget.used, population, cost,
                                  extra={'type': types.astype(np.int8),
                                         'offspring_by_couple': offspring.copy(),
                                         'successes_by_couple': successes.copy()})
