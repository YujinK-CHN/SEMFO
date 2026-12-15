"""
SEMFO: generalists and specialists as two strategies in one population.

  specialist  "deepen":  one task, evaluated only on it (1 evaluation); seeks
              partners strong on its task; its children are made with small
              crossover steps and swap variables only if both parents have
              the same best task
  generalist  "connect": evaluated on 2 tasks, its parents' tasks (a
              specialist parent's own task, a generalist parent's best task;
              if both are the same, that task plus a random other one), so it
              directly tests whether transfer between them worked; seeks
              partners strong where it is weak; its children are made with
              larger crossover steps and always swap

Types are inherited and survival ignores them, so the share of each strategy
follows how well its children survive, per evaluation spent.

Every generation (N individuals, K tasks):
  1. per task, ranks only among those evaluated on it, made relative:
     rel = (rank - 1) / group size (0 = best); q = 1 - rel. Good at k: within
     `skill_threshold` of the best, relative to best..median, among those
     evaluated on k. Scarcity of k = 1 / number good at k, scaled to mean 1.
     Best task: a specialist's own task; a generalist's best among the tasks
     it was evaluated on.
  2. attractiveness = mean of q(k) * scarcity(k) over the tasks the individual
     was evaluated on. N/2 choosers drawn WITH replacement in proportion to it;
     each looks at `mate_candidates` random others and takes the one its own
     type likes best (ties at random):
       specialist: candidates only among those evaluated on the chooser's task
                   (anyone, if there is no such other); q_b on that task.
                   Plus one random generalist g, taken instead with
                   probability rep(g) / (rep(g) + s(k)): rep(g) = share of
                   g's children (lifetime) that survived, starting neutral as
                   if 2 children had survived at the average rate; s(k) =
                   survival rate of the specialist children of task k from
                   S x S couples. Both rates are exponential averages (weight
                   0.1 per generation), starting at 0.5. So transfer between
                   tasks goes only through generalists, and specialists take
                   it where generalists' children survive about as well as
                   their own (reputation: generalists supply transfer as a
                   public good, and are rewarded with partners for it).
                   --no-reputation drops the extra candidate (ablation)
       generalist: mean over the partner's evaluated tasks of
                   weakness_a(k) * q_b(k), weakness = 1 - q_a (tasks the
                   chooser was not evaluated on count as fully weak), scaled
                   to mean 1
  3. two children per couple. Each child's type is set first: same-type
     parents -> that type, G x S -> 50/50, then a `type_mutation` chance to
     switch. Its type decides how it is made: SBX with index `sbxdi`
     (specialist) or `sbxdi_generalist` (generalist), polynomial mutation,
     variable swap always (generalist) or only if both parents have the same
     best task (specialist). A child that becomes a specialist takes the
     specialist parent's task; S x S with different tasks: either parent's
     task at random; G x G: a random parent's best task.
  4. children are evaluated on their tasks (see above); a generation that
     does not fit the remaining budget is not run
  5. survival over parents + children: each task's best (among those evaluated
     on it), then quality = 1 - mean relative rank over the tasks the
     individual is good at; those good at nothing last, by mean relative rank
     over the tasks they were evaluated on. Ties at random.

Initial population: random solutions, `generalist_share` of them generalists
(evaluated on 2 random tasks), the specialists spread evenly over the tasks.
"""
from mtsoo import *

from semfo.registry import METHODS

GENERALIST, SPECIALIST = 1, 0


def relative_ranks(cost):
    """(n, K) relative rank per task among those evaluated on it (0 = best); nan where not evaluated."""
    rel = np.full(cost.shape, np.nan)
    for k in range(cost.shape[1]):
        idx = np.flatnonzero(~np.isnan(cost[:, k]))
        order = idx[np.argsort(cost[idx, k], kind='stable')]
        rel[order, k] = np.arange(len(idx)) / len(idx)
    return rel


def profiles(cost, threshold):
    """(n, K) bool: good at k, among those evaluated on k."""
    known = ~np.isnan(cost)
    prof = np.zeros(cost.shape, bool)
    for k in range(cost.shape[1]):
        c = cost[known[:, k], k]
        best, spread = c.min(), np.median(c) - c.min()
        if spread <= 0:                       # median == best: only the best cost counts
            prof[known[:, k], k] = c <= best
        else:
            prof[known[:, k], k] = (c - best) / spread <= threshold
    return prof


def attractiveness(cost, threshold):
    q = 1 - relative_ranks(cost)
    holders = profiles(cost, threshold).sum(0)
    scarcity = (1 / holders) / np.mean(1 / holders)
    return np.nanmean(q * scarcity, axis=1), q


def make_child(p1, p2, child_type, same_best_task, config):
    """One child, made the way its own type makes children."""
    sbxdi = config['sbxdi_generalist'] if child_type == GENERALIST else config['sbxdi']
    c1, c2 = sbx_crossover(p1, p2, sbxdi)
    c1, c2 = mutate(c1, config['pmdi']), mutate(c2, config['pmdi'])
    if child_type == GENERALIST or same_best_task:
        c1, c2 = variable_swap(c1, c2, config['pswap'])
    return c1 if np.random.rand() < 0.5 else c2


def survive(cost, N, threshold):
    """Indices of the N survivors among the candidates (rows of cost, nan = not evaluated)."""
    n, K = cost.shape
    rel = relative_ranks(cost)
    prof = profiles(cost, threshold)
    n_prof = prof.sum(1)
    r = np.where(prof, rel, 0).sum(1) / np.maximum(n_prof, 1)
    score = np.where(n_prof > 0, 1 - r, -1 - np.nanmean(rel, axis=1))

    elites = []
    for k in range(K):    # each task's best among those evaluated on it, ties at random
        best = np.flatnonzero(cost[:, k] == np.nanmin(cost[:, k]))
        elites.append(np.random.choice(best))
    chosen = list(dict.fromkeys(elites))
    order = np.lexsort((np.random.rand(n), -score))    # by score, ties at random
    for i in order:
        if len(chosen) >= N:
            break
        if i not in chosen:
            chosen.append(i)
    return np.array(chosen)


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


@METHODS.register('semfo')
def semfo(budget, config, logger):
    functions = budget.functions
    K = len(functions)
    N = config['pop_size']
    D = config['dimension']
    threshold = config['skill_threshold']
    type_mutation = config['type_mutation']
    n_candidates = config['mate_candidates']
    use_reputation = config['reputation']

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
    # reputation: children each individual had, and how many of them survived (lifetime)
    kids, kids_survived = np.zeros(N), np.zeros(N)
    avg_survival = 0.5              # survival rate of all children, averaged over recent generations
    spec_survival = np.full(K, 0.5)  # s(k): same, for specialist children of task k from S x S couples
    took_generalist = np.zeros(K, int)    # specialist choices of task k that took the generalist, cumulative
    spec_choices = np.zeros(K, int)       # all specialist choices of task k, cumulative

    def extra():
        return {'type': types.astype(np.int8), 'task': task.astype(np.int8),
                'offspring_by_couple': offspring.copy(), 'successes_by_couple': successes.copy(),
                'spec_survival': spec_survival.copy(), 'took_generalist': took_generalist.copy(),
                'spec_choices': spec_choices.copy()}

    last_unlogged = None
    for t in budget.generations():
        attract, q = attractiveness(cost, threshold)
        best_task = np.where(types == SPECIALIST, task,
                             [np.random.choice(np.flatnonzero(row == np.nanmax(row))) for row in q])
        choosers = np.random.choice(N, N // 2, p=attract / attract.sum())

        generalists = np.flatnonzero(types == GENERALIST)
        children, child_types, child_tasks, child_eval, child_couple, child_parents = [], [], [], [], [], []
        for a in choosers:
            others = np.delete(np.arange(N), a)
            if types[a] == SPECIALIST:    # a specialist only considers those evaluated on its task
                on_task = others[~np.isnan(cost[others, task[a]])]
                others = on_task if len(on_task) else others
            cand = np.random.choice(others, min(n_candidates, len(others)), replace=False)
            pref = preference(a, cand, q, task, types)
            b = np.random.choice(cand[pref == pref.max()])
            if use_reputation and types[a] == SPECIALIST and len(generalists):
                # one extra candidate: a random generalist, taken with probability rep / (rep + s(k))
                g = np.random.choice(generalists)
                rep = (kids_survived[g] + 2 * avg_survival) / (kids[g] + 2)
                spec_choices[task[a]] += 1
                if rep > 0 and np.random.rand() < rep / (rep + spec_survival[task[a]]):
                    b = g
                    took_generalist[task[a]] += 1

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
            child_parents += [(a, b), (a, b)]
        child_types, child_tasks, child_couple = np.array(child_types), np.array(child_tasks), np.array(child_couple)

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

        # reputation bookkeeping: credit both parents of every child, and of every surviving child
        survived = np.zeros(len(children), bool)
        survived[keep[keep >= N] - N] = True
        parents = np.array(child_parents)
        np.add.at(kids, parents.ravel(), 1)
        np.add.at(kids_survived, parents[survived].ravel(), 1)
        avg_survival = 0.9 * avg_survival + 0.1 * survived.mean()
        for k in range(K):
            ss = (child_couple == 2) & (child_types == SPECIALIST) & (child_tasks == k)
            if ss.any():
                spec_survival[k] = 0.9 * spec_survival[k] + 0.1 * survived[ss].mean()
        all_kids = np.concatenate([kids, np.zeros(len(children))])
        all_kids_survived = np.concatenate([kids_survived, np.zeros(len(children))])

        population, cost, types, task = all_pop[keep], all_cost[keep], all_types[keep], all_tasks[keep]
        kids, kids_survived = all_kids[keep], all_kids_survived[keep]

        args = (t, budget.used, population, cost, None, extra())
        if budget.log_due():
            logger.log_generation(*args)
            last_unlogged = None
        else:
            last_unlogged = args
