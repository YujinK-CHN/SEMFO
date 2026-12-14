"""
Ablation: SEMFO with canonical (uniform random) mate selection.

Everything else is identical to semfo.py -- multi-task-aware evaluation,
SEMFO min-rank-with-soft-backup survival, SBX crossover, polynomial
mutation -- except the mate-selection stage. Instead of bidirectional
acceptance (mate_with_population_info / bidirectional_selection, which
scores partners by rank-based skill complementarity and only pairs mutual
picks), individuals are paired uniformly at random with no preference,
no threshold, and no loners. This isolates the contribution of the
bidirectional acceptance mechanism itself.
"""
from mtsoo import *

from semfo.registry import METHODS
from semfo.methods.semfo import semfo_survival


def canonical_pairing(N):
    """Uniformly random pairing of the N-individual mating pool.

    Returns a list of (i, j) index pairs covering every individual with no
    preference/threshold and (for even N) no loners.
    """
    order = np.random.permutation(N)
    pairs = [(int(order[k]), int(order[k + 1])) for k in range(0, N - (N % 2), 2)]
    loner = [int(order[-1])] if N % 2 == 1 else []
    return pairs, loner


@METHODS.register('semfo_canonical')
def semfo_canonical(functions, config, callback=None, logger=None):
    # unpacking hyper-parameters
    K = len(functions)
    N = config['pop_size'] * K
    D = config['dimension']
    T = config['num_iter']
    sbxdi = config['sbxdi']
    pmdi = config['pmdi']
    alpha = config['alpha']

    # initialize
    population = np.random.rand(2 * N, D)
    factorial_cost = np.full([2 * N, K], np.inf)

    # evaluate
    for sf in range(K):
        for i in range(2 * N):
            factorial_cost[i, sf] = functions[sf](population[i])

    # evolve
    iterator = trange(T)
    for t in iterator:

        # Compute diversity (logged only; canonical mating doesn't use it)
        genotype_div = np.mean(np.std(population, axis=0))
        div = genotype_div / (1 + genotype_div)

        # ---- canonical (uniform random) mate selection ----
        pairs, loners = canonical_pairing(N)

        # ---- pairs (crossover) ----
        index = 0
        for k in range(0, len(pairs), 2):
            i, j = pairs[k]
            p1, p2 = population[i], population[j]
            c1, c2 = sbx_crossover(p1, p2, sbxdi)

            c1 = mutate(c1, pmdi)
            c2 = mutate(c2, pmdi)

            population[N + k, :], population[N + k + 1, :] = c1[:], c2[:]
            index = N + k + 1

        for k, i in enumerate(loners):
            p = population[i]
            c = mutate(p, pmdi)
            population[index + k, :] = c[:]

        ####################### SEMFO evaluation #######################

        # only the N new offspring need evaluating; survivors carried over
        # from last generation's semfo_survival() keep their known cost.
        for sf in range(K):
            for i in range(N, 2 * N):
                factorial_cost[i, sf] = functions[sf](population[i])

        # optimization info
        message = {'algorithm': 'semfo_canonical', 'div: ': div}
        results = get_global_optimization_results(t, population, factorial_cost, message)
        if callback:
            callback(results)

        # ------- SEMFO survival (unchanged from semfo.py) -------
        population, factorial_cost = semfo_survival(population, factorial_cost, alpha=alpha)

        ####################### SEMFO evaluation #######################
        fitness_values = [res.fun for res in results]
        min_values = [res.min for res in results]
        max_values = [res.max for res in results]
        if logger:
            logger.log_generation(t, fitness_values, min_values, max_values, div)

        desc = 'gen:{} fitness:{} message:{}'.format(t, ' '.join('{:0.6f}'.format(res.min) for res in results), message)
        iterator.set_description(desc)
