from mtsoo import *
import csv
import os
import random
import string
import numpy as np
from tqdm import trange


import numpy as np
import random

# =========================================================
# Improved helper functions
# =========================================================

def differ_mutation(x_i, population, skill_factor, sf_i, N,
                   factorial_cost,
                   F_cr=0.8, F_xc=0.2):

    same_task_idx = np.where(skill_factor[:N] == sf_i)[0]
    if len(same_task_idx) < 3:
        same_task_idx = np.arange(N)

    # ---- FIX: correct best individual ----
    best_idx = same_task_idx[np.argmin(factorial_cost[same_task_idx, sf_i])]
    x_b = population[best_idx]

    r = np.random.choice(same_task_idx, 3, replace=False)
    x_r2 = population[r[1]]
    x_r3 = population[r[2]]

    v = (
        x_i
        + F_cr * (x_b - x_i)
        + F_xc * (x_r2 - x_r3)
    )

    return np.clip(v, 0.0, 1.0)


def rank_fitness(factorial_cost):
    ranks = np.argsort(np.argsort(factorial_cost, axis=0), axis=0)
    norm = 1.0 - ranks / (len(factorial_cost) - 1 + 1e-12)
    return np.mean(norm, axis=1)


def mating_score(i, j, skill_factor, fitness, rmp_matrix, alpha=0.5):
    sf_i, sf_j = skill_factor[i], skill_factor[j]

    fit_term = (fitness[i] + fitness[j]) / 2.0
    rmp_term = (rmp_matrix[sf_i, sf_j] + rmp_matrix[sf_j, sf_i]) / 2.0

    # ---- FIX: weighted sum instead of product ----
    return fit_term + alpha * rmp_term


def bidirectional_score(i, j, skill_factor, fitness, rmp_matrix):
    s_ij = mating_score(i, j, skill_factor, fitness, rmp_matrix)
    s_ji = mating_score(j, i, skill_factor, fitness, rmp_matrix)

    # ---- SESiL-style mutual acceptance ----
    return min(s_ij, s_ji)


# =========================================================
# MAIN ALGORITHM
# =========================================================

def mfeaii_fsesil(functions, config, callback=None):

    # -------------------------
    # unpacking hyper-parameters
    # -------------------------
    K = len(functions)
    N = config['pop_size'] * K
    D = config['dimension']
    T = config['num_iter']
    sbxdi = config['sbxdi']
    pmdi  = config['pmdi']
    pswap = config['pswap']
    rmp_matrix = np.zeros([K, K])
    population = np.random.rand(2 * N, D)
    skill_factor = np.array([i % K for i in range(2 * N)])
    factorial_cost = np.full([2 * N, K], np.inf)
    p_sesil = config.get('p_sesil', 0.5)
    tau = config.get('temperature', 0.7)

    # ---- init evaluation ----
    for i in range(2 * N):
        sf = skill_factor[i]
        factorial_cost[i, sf] = functions[sf](population[i])

    scalar_fitness = calculate_scalar_fitness(factorial_cost)

    sort_index = np.argsort(scalar_fitness)[::-1]
    population = population[sort_index]
    skill_factor = skill_factor[sort_index]
    factorial_cost = factorial_cost[sort_index]

    # -------------------------
    # logging setup
    # -------------------------
    os.makedirs("outputs/results/", exist_ok=True)

    while True:
        rand_code = ''.join(random.choices(string.ascii_lowercase + string.digits, k=6))
        filename = f"outputs/results/CIMS_CILS_NIMS/mfeaii_fsesil/mfeaiii_{rand_code}.csv"
        if not os.path.exists(filename):
            break

    log_file = open(filename, "w", newline="")
    writer = csv.writer(log_file)

    header = ["generation"] + [f"fitness_task_{i}" for i in range(K)] + ["fitness_avg"]
    writer.writerow(header)

    iterator = trange(T)
    for t in iterator:

        # ---- shuffle ----
        perm = np.random.permutation(N)
        population[:N] = population[:N][perm]
        skill_factor[:N] = skill_factor[:N][perm]
        factorial_cost[:N] = factorial_cost[:N][perm]
        factorial_cost[N:] = np.inf

        # ---- learn RMP ----
        subpops = get_subpops(population, skill_factor, N)
        rmp_matrix = learn_rmp(subpops, D)

        fitness = rank_fitness(factorial_cost[:N])

        # -------------------------
        # SESiL pairing
        # -------------------------
        pairs = []
        loners = []
        proposals = -np.ones(N, dtype=int)

        #tau = max(0.5, 1.0 - ctau * (t / T))

        # ---- Step 1: everyone proposes ----
        for i in range(N):

            # keep random pairing option
            if np.random.rand() > p_sesil:
                candidates = [j for j in range(N) if j != i]
                proposals[i] = np.random.choice(candidates)
                continue

            candidates = [j for j in range(N) if j != i]

            scores = np.array([
                mating_score(i, j, skill_factor, fitness, rmp_matrix)
                for j in candidates
            ])

            probs = np.exp((scores - np.max(scores)) / tau)
            probs /= probs.sum() + 1e-12

            proposals[i] = np.random.choice(candidates, p=probs)

        # ---- Step 2: mutual acceptance ----
        used = np.zeros(N, dtype=bool)

        for i in range(N):
            if used[i]:
                continue

            j = proposals[i]

            if proposals[j] == i and not used[j]:
                pairs.append((i, j))
                used[i] = True
                used[j] = True
            else:
                loners.append(i)
                used[i] = True

        offspring_idx = 0

        # ---- pairs (crossover) ----
        for (i, j) in pairs:

            p1, p2 = population[i], population[j]
            sf1, sf2 = skill_factor[i], skill_factor[j]

            if sf1 == sf2:
                c1, c2 = sbx_crossover(p1, p2, sbxdi)
                c1 = mutate(c1, pmdi)
                c2 = mutate(c2, pmdi)
                c1, c2 = variable_swap(c1, c2, pswap)
                sf_c1, sf_c2 = sf1, sf1

            elif np.random.rand() < rmp_matrix[sf1, sf2]:
                c1, c2 = sbx_crossover(p1, p2, sbxdi)
                c1 = mutate(c1, pmdi)
                c2 = mutate(c2, pmdi)
                sf_c1 = sf1 if np.random.rand() < 0.5 else sf2
                sf_c2 = sf1 if np.random.rand() < 0.5 else sf2

            else:
                p2 = find_relative(population, skill_factor, sf1, N)
                c1, c2 = sbx_crossover(p1, p2, sbxdi)
                c1 = mutate(c1, pmdi)
                c2 = mutate(c2, pmdi)
                c1, c2 = variable_swap(c1, c2, pswap)
                sf_c1, sf_c2 = sf1, sf1

            if offspring_idx < N:
                population[N + offspring_idx] = c1
                skill_factor[N + offspring_idx] = sf_c1
                offspring_idx += 1

            if offspring_idx < N:
                population[N + offspring_idx] = c2
                skill_factor[N + offspring_idx] = sf_c2
                offspring_idx += 1


        # ---- loners (mutation only) ----
        for i in loners:

            p = population[i]
            sf = skill_factor[i]

            #c = differ_mutation(p, population, skill_factor, sf, N, factorial_cost)
            c = mutate(p, pmdi)

            if offspring_idx < N:
                population[N + offspring_idx] = c
                skill_factor[N + offspring_idx] = sf
                offspring_idx += 1


        # ---- evaluation ----
        for i in range(N, 2 * N):
            sf = skill_factor[i]
            factorial_cost[i, sf] = functions[sf](population[i])

        scalar_fitness = calculate_scalar_fitness(factorial_cost)

        # ---- selection ----
        sort_index = np.argsort(scalar_fitness)[::-1]
        population = population[sort_index]
        skill_factor = skill_factor[sort_index]
        factorial_cost = factorial_cost[sort_index]

        best_fitness = np.min(factorial_cost, axis=0)
        c1 = population[np.where(skill_factor == 0)][0]
        c2 = population[np.where(skill_factor == 1)][0]
        scalar_fitness = scalar_fitness[sort_index]

        # -------------------------
        # logging
        # -------------------------
        message = {'algorithm': 'mfeaiv', 'rmp':round(rmp_matrix[0, 1], 1)}
        results = get_optimization_results(t, population, factorial_cost, scalar_fitness, skill_factor, message)
        if callback:
          callback(results)

        fitness_values = [res.fun for res in results]
        avg_fitness = sum(fitness_values) / len(fitness_values)
        writer.writerow([t] + fitness_values + [avg_fitness])

        desc = 'gen:{} fitness:{} rmp:{:.3f}'.format(
            t,
            ' '.join('{:0.6f}'.format(res.fun) for res in results),
            rmp_matrix[0, 1]
        )
        iterator.set_description(desc)



'''
MFEA-II works well because of:

Implicit genetic transfer
Controlled randomness (RMP)

But SESiL version:

biases mating too early
over-exploits current best individuals
may lock into suboptimal cross-task mappings

So:

- some tasks benefit (when transfer is helpful)
- others suffer (when transfer is misleading)
'''