from mtsoo import *
import csv
import os
import random
import string

import numpy as np

def calculate_scalar_fitness_and_skill(factorial_cost, method="mean", p=1.0, alpha=0.5):
    """
    Multi-task scalar fitness + skill factor based on ranks.

    Args:
        factorial_cost: (N, K) array (lower is better)
        method: "mean", "power", or "hybrid"
        p: power parameter for power mean
        alpha: weight for hybrid method

    Returns:
        scalar_fitness: (N,)
        skill_factor: (N,)
    """

    # Rank per task (lower cost = better rank)
    ranks = np.argsort(np.argsort(factorial_cost, axis=0), axis=0) + 1  # (N, K)

    # --- Skill factor: best rank across tasks ---
    skill_factor = np.argmin(ranks, axis=1)

    # --- Scalar fitness (multi-task aggregation) ---
    if method == "mean":
        agg_rank = ranks.mean(axis=1)

    elif method == "power":
        # generalized mean
        agg_rank = (np.mean(ranks ** p, axis=1)) ** (1 / p)

    elif method == "hybrid":
        min_rank = np.min(ranks, axis=1)
        mean_rank = ranks.mean(axis=1)
        agg_rank = alpha * min_rank + (1 - alpha) * mean_rank

    else:
        raise ValueError("Unknown method")

    # Convert to fitness (higher is better)
    scalar_fitness = 1.0 / agg_rank

    return scalar_fitness, skill_factor

def get_optimization_results(t, population, factorial_cost, scalar_fitness, skill_factor, message):
    K = factorial_cost.shape[1]
    N = len(population) // 2
    results = []

    for k in range(K):
        result = OptimizeResult()

        idx = np.where(skill_factor == k)[0]

        if len(idx) == 0:
            # fallback: global best on task k
            best_idx = np.argmin(factorial_cost[:, k])
        else:
            # ✅ use task-specific performance
            best_idx = idx[np.argmin(factorial_cost[idx, k])]

        result.x = population[best_idx]
        result.fun = factorial_cost[best_idx, k]
        result.message = message
        result.nit = t
        result.nfev = (t + 1) * N

        results.append(result)

    return results
 
###################### Mating Matrix #####################

def known_classes(fitness, threshold=0.1):
    """Return indices of classes this model knows (above threshold)."""
    return {i for i, acc in enumerate(fitness) if acc > threshold}


def mating_score(fitness_a, fitness_b, 
                 mode="threshold", 
                 threshold=0.1,
                 weight_extra=0.9, 
                 weight_common=0.1):
    """
    Compute how much A values B as a mate.

    Args:
        fitness_a: list of accuracies for model A (per class)
        fitness_b: list of accuracies for model B (per class)
        mode: "threshold" or "soft"
        threshold: cutoff for class considered 'known' (if threshold mode)
        weight_extra: weight for extra skills (B knows what A doesn't)
        weight_common: weight for common skills (overlap)
    """
    if mode == "threshold":
        known_a = known_classes(fitness_a, threshold)
        known_b = known_classes(fitness_b, threshold)

        extra_skills = known_b - known_a
        common_skills = known_a & known_b

        score = weight_extra * sum(fitness_b[i] for i in extra_skills)
        score += weight_common * sum(fitness_b[i] for i in common_skills)

    return score

def build_score_matrix(N, fitness_matrix, **kwargs):
    """
    Build a matrix of directional mating scores.
    kwargs are passed to mating_score.
    """
    scores = {}
    for a in range(N):
        fa = fitness_matrix[a]
        scores[a] = {}
        for b in range(N):
            if a is b:
                continue
            fb = fitness_matrix[b]
            scores[a][b] = mating_score(fa, fb, **kwargs)
    return scores


def probabilistic_choice(score_dict):
    """Pick a mate from score_dict probabilistically."""
    if not score_dict:
        return None
    models = list(score_dict.keys())
    weights = np.array(list(score_dict.values()), dtype=float)
    if weights.sum() == 0:
        return random.choice(models)  # fallback
    probs = weights / weights.sum()
    return np.random.choice(models, p=probs)



def bidirectional_selection(scores, max_attempts=100, return_loners=True):
    models = list(scores.keys())
    available = set(models)

    pairs = []
    retry = 0
    while len(available) > 1 and retry < max_attempts:
        # Step 1: each agent picks one preferred partner
        choices = {}
        for m in available:
            candidates = {k: v for k, v in scores[m].items() if k in available and k != m}
            if candidates:
                choices[m] = probabilistic_choice(candidates)
            else:
                choices[m] = None

        matched = set()

        # Step 2: mutual matching
        for a in list(available):
            b = choices.get(a)
            if (
                b is not None and
                choices.get(b) == a
            ):
                pair = tuple(sorted((a, b)))
                pairs.append(pair)
                matched.update([a, b])

        # Step 3: remove matched
        available -= matched
        
        retry += 1
    loners = list(available)

    if return_loners:
        return pairs, loners
    return pairs


# this will be called.
def mate_with_population_info(
                    N,
                    factorial_cost, 
                    threshold=0.5,
                    weight_extra=0.9, 
                    weight_common=0.1,
                    max_attempts=100):
    
    # Build directional score matrix
    ranks = np.argsort(np.argsort(factorial_cost, axis=0), axis=0) + 1
    fitness_matrix = 1 / ranks
    #print(fitness_matrix[:3])
    scores = build_score_matrix(
                        N,
                        fitness_matrix, 
                        mode="threshold", 
                        threshold=threshold, 
                        weight_extra=weight_extra,
                        weight_common=weight_common
                      )
    #print("Scores:\n", scores)
    # Do bidirectional probabilistic selection
    pairs, loners = bidirectional_selection(scores, max_attempts=max_attempts) 
    # Example output:
    # [(1,2), (8,13), (7,10), ...]

    return pairs, loners
###################### Mating Matrix #####################


def semfo(functions, config, callback=None):
    # unpacking hyper-parameters
    K = len(functions)
    N = config['pop_size'] * K
    D = config['dimension']
    T = config['num_iter']
    sbxdi = config['sbxdi']
    pmdi  = config['pmdi']
    pswap = config['pswap']
    tau = config['tau']
    max_attempts = config['max_attempts']
    rmp_matrix = np.zeros([K, K])

    # initialize
    population = np.random.rand(2 * N, D)
    skill_factor = np.array([i % K for i in range(2 * N)])
    factorial_cost = np.full([2 * N, K], np.inf)
    scalar_fitness = np.empty([2 * N])

    # evaluate
    for sf in range(K):
        for i in range(2 * N):
            factorial_cost[i, sf] = functions[sf](population[i])

    # sort 
    sort_index = np.argsort(scalar_fitness)[::-1]
    population = population[sort_index]
    skill_factor = skill_factor[sort_index]
    factorial_cost = factorial_cost[sort_index]

    ###################################################
    # ensure folder exists 
    os.makedirs("outputs", exist_ok=True)
    # generate unique filename
    while True:
        rand_code = ''.join(random.choices(string.ascii_lowercase + string.digits, k=6))
        filename = f"outputs/results/CIMS_CILS_NIMS/semfo/semfo_{rand_code}.csv"
        
        if not os.path.exists(filename):
            break  # found unused name
        
    # logger
    log_file = open(filename, "w", newline="")
    writer = csv.writer(log_file)

    header = ["generation"] + [f"fitness_task_{i}" for i in range(K)] + ["fitness_avg"]
    writer.writerow(header)
    ###################################################

    # evolve
    iterator = trange(T)
    for t in iterator:
        # permute current population
        permutation_index = np.random.permutation(N)
        population[:N] = population[:N][permutation_index]
        skill_factor[:N] = skill_factor[:N][permutation_index]
        factorial_cost[:N] = factorial_cost[:N][permutation_index]
        factorial_cost[N:] = np.inf
        
        # evaluate fitness
        for sf in range(K):
            for i in range(2 * N):
                factorial_cost[i, sf] = functions[sf](population[i])

        # adaptive threshold on weight coefficients and SESiL mating
        genotype_div = np.mean(np.std(population, axis=0))
        cost_norm = (factorial_cost - factorial_cost.mean(axis=0)) / (factorial_cost.std(axis=0) + 1e-12)
        performance_div = np.mean(np.std(cost_norm, axis=0))
        total_div = 0.5 * genotype_div + 0.5 * performance_div
        w1 = total_div / (1 + total_div)
        w2 = 1 - w1
        print(w1)
        print(w2)
        pairs, loners = mate_with_population_info(
                                            N,
                                            factorial_cost, 
                                            threshold=tau, 
                                            weight_extra=w1, 
                                            weight_common=w2,
                                            max_attempts=max_attempts)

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
            population[index+k, :] = c[:]

        # evaluate
        for i in range(N, 2 * N):
            sf = skill_factor[i]
            factorial_cost[i, sf] = functions[sf](population[i])
        scalar_fitness = calculate_scalar_fitness(factorial_cost)

        # sort
        sort_index = np.argsort(scalar_fitness)[::-1]
        population = population[sort_index]
        skill_factor = skill_factor[sort_index]
        factorial_cost = factorial_cost[sort_index]
        c1 = population[np.where(skill_factor == 0)][0]
        c2 = population[np.where(skill_factor == 1)][0]
        scalar_fitness = scalar_fitness[sort_index]

        # optimization info
        message = {'algorithm': 'semfo', 'rmp':round(rmp_matrix[0, 1], 1)}
        results = get_optimization_results(t, population, factorial_cost, scalar_fitness, skill_factor, message)
        if callback:
            callback(results)
        ''''''
        ########################################################
        fitness_values = [res.fun for res in results]
        avg_fitness = sum(fitness_values) / len(fitness_values)
        writer.writerow([t] + fitness_values + [avg_fitness])
        ########################################################
        
        desc = 'gen:{} fitness:{} message:{}'.format(t, ' '.join('{:0.6f}'.format(res.fun) for res in results), message)
        iterator.set_description(desc)
