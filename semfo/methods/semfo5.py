"""
SEMFO5: semfo4 with cheaper generalists.

  specialist  one task, evaluated only on it (1 evaluation)
  generalist  evaluated on 2 tasks: its parents' tasks (a specialist parent's
              own task, a generalist parent's best task); if both are the same,
              that task plus a random other one (2 evaluations)

So a generalist child directly tests whether the transfer between its parents'
tasks worked. Everything else is semfo4, except:
  - a generalist's best task is its best among the tasks it was evaluated on
  - in a generalist chooser's preference, tasks it was not evaluated on count
    as fully weak (q = 0)
  - initial generalists are evaluated on 2 random tasks
"""
from mtsoo import *

from semfo.registry import METHODS
from semfo.methods.semfo2 import GENERALIST, SPECIALIST
from semfo.methods.semfo3 import make_child
from semfo.methods.semfo4 import attractiveness, survive


def preference(a, cand, q, task, types):
    """How much chooser a likes each candidate, by its own type's rule."""
    if types[a] == SPECIALIST:
        return np.nan_to_num(q[cand, task[a]], nan=-np.inf)
    weakness = 1 - np.nan_to_num(q[a], nan=0.0)          # not evaluated on k: fully weak
    weakness = weakness / weakness.mean() if weakness.mean() > 0 else np.ones_like(weakness)
    return np.nanmean(q[cand] * weakness, axis=1)


def generalist_tasks(t1, t2, K):
    """The parents' tasks; if they are the same, that task plus a random other one."""
    if t1 != t2:
        return [t1, t2]
    return [t1, np.random.choice([k for k in range(K) if k != t1])]


@METHODS.register('semfo5')
def semfo5(budget, config, logger):
    functions = budget.functions
    K = len(functions)
    N = config['pop_size']
    D = config['dimension']
    threshold = config['skill_threshold']
    type_mutation = config['type_mutation']
    n_candidates = config['mate_candidates']

    def evaluate(x, tasks):
        c = np.full(K, np.nan)
        for k in tasks:
            c[k] = functions[k](x)
        return c

    # initialize: random solutions, generalist_share of them generalists (2 random
    # tasks each), specialists spread evenly over the tasks
    population = np.random.rand(N, D)
    types = np.full(N, SPECIALIST)
    types[np.random.permutation(N)[:int(round(config['generalist_share'] * N))]] = GENERALIST
    task = np.full(N, -1)
    spec = np.flatnonzero(types == SPECIALIST)
    task[spec] = np.random.permutation(np.arange(len(spec)) % K)
    cost = np.array([evaluate(x, [tk] if ty == SPECIALIST else np.random.choice(K, 2, replace=False))
                     for x, ty, tk in zip(population, types, task)])
    best_so_far = np.nanmin(cost, axis=0)
    offspring = np.zeros(3, int)    # children per parent couple (GG, GS, SS), cumulative
    successes = np.zeros(3, int)    # of those, new best on at least one task

    def extra():
        return {'type': types.astype(np.int8), 'task': task.astype(np.int8),
                'offspring_by_couple': offspring.copy(), 'successes_by_couple': successes.copy()}

    last_unlogged = None
    for t in budget.generations():
        attract, q = attractiveness(cost, threshold)
        best_task = np.where(types == SPECIALIST, task,
                             [np.random.choice(np.flatnonzero(row == np.nanmax(row))) for row in q])
        choosers = np.random.choice(N, N // 2, p=attract / attract.sum())

        children, child_types, child_tasks, child_eval, child_couple = [], [], [], [], []
        for a in choosers:
            others = np.delete(np.arange(N), a)
            cand = np.random.choice(others, min(n_candidates, N - 1), replace=False)
            pref = preference(a, cand, q, task, types)
            b = np.random.choice(cand[pref == pref.max()])

            kid_types = [types[a]] * 2 if types[a] == types[b] else list(np.random.choice([GENERALIST, SPECIALIST], 2))
            kid_types = [1 - k if np.random.rand() < type_mutation else k for k in kid_types]
            same_best = best_task[a] == best_task[b]
            for k in kid_types:
                children.append(make_child(population[a], population[b], k, same_best, config))
                if k == GENERALIST:
                    child_tasks.append(-1)
                    child_eval.append(generalist_tasks(best_task[a], best_task[b], K))
                    continue
                if types[a] != types[b]:
                    tk = task[a] if types[a] == SPECIALIST else task[b]
                elif types[a] == SPECIALIST:
                    tk = task[a] if np.random.rand() < 0.5 else task[b]
                else:
                    tk = best_task[a] if np.random.rand() < 0.5 else best_task[b]
                child_tasks.append(tk)
                child_eval.append([tk])
            child_types += kid_types
            couple = 0 if types[a] + types[b] == 2 else 1 if types[a] != types[b] else 2
            child_couple += [couple, couple]
        child_types, child_tasks = np.array(child_types), np.array(child_tasks)

        # stop if this generation's evaluations do not fit the budget
        if budget.used + sum(len(e) for e in child_eval) > budget.max_fes:
            if last_unlogged is not None:
                logger.log_generation(*last_unlogged)
            break

        child_cost = np.array([evaluate(x, e) for x, e in zip(children, child_eval)])
        with np.errstate(invalid='ignore'):
            new_best = (child_cost < best_so_far).any(1)
        np.add.at(offspring, child_couple, 1)
        np.add.at(successes, child_couple, new_best.astype(int))
        best_so_far = np.fmin(best_so_far, np.nanmin(np.vstack([child_cost, best_so_far]), axis=0))

        all_pop = np.vstack([population, children])
        all_cost = np.vstack([cost, child_cost])
        all_types = np.concatenate([types, child_types])
        all_tasks = np.concatenate([task, child_tasks])
        keep = survive(all_cost, N, threshold)
        population, cost, types, task = all_pop[keep], all_cost[keep], all_types[keep], all_tasks[keep]

        args = (t, budget.used, population, cost, None, extra())
        if budget.log_due():
            logger.log_generation(*args)
            last_unlogged = None
        else:
            last_unlogged = args
