"""
SEMFO2: generalists and specialists in one population.

Two types of individuals that differ in one thing, the variable swap:
generalists swap across tasks, specialists only with a partner whose best task
is their own. Types are inherited and survival ignores them, so the share of
generalists, and with it the amount of cross-task transfer, follows how well
their children survive. Mating favours individuals with scarce skills.

Every generation (N individuals, K tasks, everyone evaluated on every task):
  1. skills: closeness on k = (cost - best_k) / (median_k - best_k); profile =
     tasks with closeness <= skill_threshold; scarcity of k = 1 / number good
     at k, scaled to mean 1 over the tasks; q(k) = 1 - (rank on k - 1) / N
  2. attractiveness of b = mean over tasks of q_b(k) * scarcity(k), the same
     for every partner
  3. N/2 couples drawn WITH replacement, in proportion to
     attractiveness(a) * attractiveness(b): attractive individuals have more
     children
  4. two children per couple: SBX + polynomial mutation; variable swap if both
     parents are generalists, otherwise only if both have the same best task
     (the task they rank best on); type of same-type parents is inherited,
     G x S gives each child either type (50/50); then each child switches type
     with probability `type_mutation`
  5. the N children are evaluated on all K tasks
  6. survival over parents + children: each task's best, then by quality =
     1 - (r - 1) / 2N, r = mean rank over the individual's own profile tasks;
     individuals with no skill last, by mean rank over all tasks. Ties at random.
"""
from mtsoo import *

from semfo.registry import METHODS

GENERALIST, SPECIALIST = 1, 0


def task_ranks(cost):
    """(n, K) ranks per task, 1 = best."""
    return np.argsort(np.argsort(cost, axis=0, kind='stable'), axis=0, kind='stable') + 1


def profiles(cost, threshold):
    """(n, K) bool: good at k = within `threshold` of the best, relative to best..median."""
    best = cost.min(0)
    spread = np.median(cost, axis=0) - best
    flat = spread <= 0                                       # median == best: only the best cost counts
    closeness = np.where(flat, np.where(cost > best, np.inf, 0.0), (cost - best) / np.where(flat, 1, spread))
    return closeness <= threshold


def attractiveness(cost, threshold):
    """(N,) attractiveness of each individual; also the profiles."""
    N, K = cost.shape
    q = 1 - (task_ranks(cost) - 1) / N
    prof = profiles(cost, threshold)
    holders = prof.sum(0)                                   # every task has at least its best
    scarcity = (1 / holders) / np.mean(1 / holders)
    return (q * scarcity).mean(1), prof


def draw_couples(attract_each, n_couples):
    """Couples drawn with replacement, each in proportion to the product of both attractivenesses."""
    N = len(attract_each)
    attract = np.triu(np.outer(attract_each, attract_each), 1)
    total = attract.sum()
    if total > 0:
        flat = np.random.choice(attract.size, n_couples, p=(attract / total).ravel())
        return list(zip(flat // N, flat % N))
    return [tuple(np.random.choice(N, 2, replace=False)) for _ in range(n_couples)]


def survive(cost, N, threshold):
    """Indices of the N survivors among the candidates (rows of cost)."""
    n, K = cost.shape
    ranks = task_ranks(cost)
    prof = profiles(cost, threshold)
    n_prof = prof.sum(1)
    r = (ranks * prof).sum(1) / np.maximum(n_prof, 1)
    score = np.where(n_prof > 0, 1 - (r - 1) / n, -1 - ranks.mean(1) / n)

    elites = []
    for k in range(K):    # each task's best, ties at random
        best = np.flatnonzero(cost[:, k] == cost[:, k].min())
        elites.append(np.random.choice(best))
    chosen = list(dict.fromkeys(elites))
    order = np.lexsort((np.random.rand(n), -score))    # by score, ties at random
    for i in order:
        if len(chosen) >= N:
            break
        if i not in chosen:
            chosen.append(i)
    return np.array(chosen)


@METHODS.register('semfo2')
def semfo2(budget, config, logger):
    functions = budget.functions
    K = len(functions)
    N = config['pop_size']
    D = config['dimension']
    sbxdi = config['sbxdi']
    pmdi = config['pmdi']
    pswap = config['pswap']
    threshold = config['skill_threshold']
    type_mutation = config['type_mutation']

    def evaluate(x):
        return np.array([f(x) for f in functions])

    # initialize: random solutions, generalist_share of them generalists
    population = np.random.rand(N, D)
    cost = np.array([evaluate(x) for x in population])
    types = np.full(N, SPECIALIST)
    types[np.random.permutation(N)[:int(round(config['generalist_share'] * N))]] = GENERALIST
    best_so_far = cost.min(0)
    offspring = np.zeros(3, int)    # children per couple type (GG, GS, SS), cumulative
    successes = np.zeros(3, int)    # of those, new best on at least one task

    for t in budget.generations():
        attract, _ = attractiveness(cost, threshold)
        ranks = task_ranks(cost)
        best_task = np.array([np.random.choice(np.flatnonzero(row == row.min())) for row in ranks])

        children, child_types, child_couple = [], [], []
        for a, b in draw_couples(attract, N // 2):
            c1, c2 = sbx_crossover(population[a], population[b], sbxdi)
            c1, c2 = mutate(c1, pmdi), mutate(c2, pmdi)
            both_generalists = types[a] == GENERALIST and types[b] == GENERALIST
            if both_generalists or best_task[a] == best_task[b]:
                c1, c2 = variable_swap(c1, c2, pswap)
            if types[a] == types[b]:
                kids = [types[a], types[a]]
            else:
                kids = list(np.random.choice([GENERALIST, SPECIALIST], 2))
            couple = 0 if types[a] + types[b] == 2 else 1 if types[a] != types[b] else 2
            children += [c1, c2]
            child_types += kids
            child_couple += [couple, couple]
        child_types = np.array(child_types)
        flip = np.random.rand(N) < type_mutation
        child_types[flip] = 1 - child_types[flip]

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
