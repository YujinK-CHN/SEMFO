from mtsoo import *
import csv
import os
import random
import string
import numpy as np

# -------------------------------------------------
# 1. Score matrix (vectorized + stronger selection)
# -------------------------------------------------
def compute_score_matrix(skill_factor, fitness, rmp):
    fit = np.asarray(fitness)

    # normalize fitness (higher is better)
    fit_norm = (fit.max() - fit) / (fit.max() - fit.min() + 1e-12)

    # pairwise fitness (bias toward stronger parent)
    f_i = fit_norm[:, None]
    f_j = fit_norm[None, :]
    F = 0.7 * np.maximum(f_i, f_j) + 0.3 * np.minimum(f_i, f_j)

    sf = np.asarray(skill_factor)

    # similarity matrix
    sim = (sf[:, None] == sf[None, :]).astype(float)

    # cross-task similarity via rmp
    cross_sim = rmp[sf[:, None], sf[None, :]]
    sim[sim == 0] = cross_sim[sim == 0]

    S = sim * F

    # sharpen selection pressure
    S = S ** 5

    np.fill_diagonal(S, 0.0)
    return S


# -------------------------------------------------
# 2. Pair selection (faster + less strict + fewer failures)
# -------------------------------------------------
def select_pairs(S, max_attempts=5):
    n = S.shape[0]

    P = S / S.sum(axis=1)

    selected_mask = np.zeros(n, dtype=bool)
    pairs = []

    for _ in range(max_attempts):
        for i in range(n):
            if selected_mask[i]:
                continue

            probs = P[i]
            #print(np.max(probs))
            masked = probs * (~selected_mask)
            masked[i] = 0

            s = masked.sum()
            if s == 0:
                # fallback: random pairing
                candidates = np.where(~selected_mask)[0]
                candidates = candidates[candidates != i]
                if len(candidates) > 0:
                    j = np.random.choice(candidates)
                    pairs.append((i, j))
                    selected_mask[i] = True
                    selected_mask[j] = True
                continue

            masked = masked / s
            j = np.random.choice(n, p=masked)

            # softer bidirectional check
            probs_j = P[j]
            masked_j = probs_j * (~selected_mask)
            masked_j[j] = 0

            s_j = masked_j.sum()
            accept = False

            if s_j > 0:
                masked_j /= s_j
                j_choice = np.random.choice(n, p=masked_j)

                # relaxed condition (KEY improvement)
                if j_choice == i or np.random.rand() < 0.5:
                    accept = True
            else:
                accept = True

            if accept:
                pairs.append((i, j))
                selected_mask[i] = True
                selected_mask[j] = True

    selected = set(np.where(selected_mask)[0])
    return pairs, selected

# -------------------------------------------------
# 3. Differentiable mutation
# -------------------------------------------------
def differ_mutate(x_i, population, skill_factor, sf_i, N,
                   F_cr=0.8, F_xc=0.2):
    """
    Differentiable-style DE mutation:
    
    v_i = x_i 
          + F_cr * (x_b - x_i)
          + F_xc * (x_r2 - x_r3)

    - x_b: best individual in same task
    - x_r2, x_r3: random individuals (same task preferred)
    """

    D = len(x_i)

    # -------------------------
    # find same-task indices
    # -------------------------
    same_task_idx = np.where(skill_factor[:N] == sf_i)[0]

    # fallback if too small
    if len(same_task_idx) < 3:
        same_task_idx = np.arange(N)

    # -------------------------
    # BEST individual (x_b)
    # -------------------------
    x_b = population[same_task_idx[0]]  # population already sorted

    # -------------------------
    # random distinct indices
    # -------------------------
    r = np.random.choice(same_task_idx, 3, replace=False)
    x_r1 = population[r[0]]
    x_r2 = population[r[1]]
    x_r3 = population[r[2]]

    # -------------------------
    # DIFFERENTIABLE mutation
    # -------------------------
    v = (
        x_i
        + F_cr * (x_b - x_i)
        + F_xc * (x_r2 - x_r3)
    )

    # -------------------------
    # keep bounds [0,1]
    # -------------------------
    v = np.clip(v, 0.0, 1.0)

    return v

# -------------------------------------------------
# 4. Reproduction (same logic, minor speedups)
# -------------------------------------------------
def reproduce(population, skill_factor, pairs, selected, N, sbxdi, pmdi):

    new_pop = []
    new_sf  = []

    append_pop = new_pop.append
    append_sf  = new_sf.append
    rand = np.random.rand

    # crossover for pairs
    for i, j in pairs:
        p1, p2 = population[i], population[j]
        sf1, sf2 = skill_factor[i], skill_factor[j]

        c1, c2 = sbx_crossover(p1, p2, sbxdi)
        c1 = mutate(c1, pmdi)
        c2 = mutate(c2, pmdi)

        append_pop(c1)
        append_pop(c2)

        append_sf(sf1 if rand() < 0.5 else sf2)
        append_sf(sf1 if rand() < 0.5 else sf2)

    # mutation for loners
    for i in range(N):
        if i not in selected:
            p = population[i]
            c = differ_mutate(p.copy(), pmdi)
            append_pop(c)
            append_sf(skill_factor[i])

    # ensure population size = N
    while len(new_pop) < N:
        i = np.random.randint(0, N)
        p = population[i]
        c = differ_mutate(p.copy(), pmdi)
        append_pop(c)
        append_sf(skill_factor[i])

    return np.asarray(new_pop[:N]), np.asarray(new_sf[:N])




def mfeaii_fullsesil(functions, config, callback=None):
  # unpacking hyper-parameters
  K = len(functions)
  N = config['pop_size'] * K
  D = config['dimension']
  T = config['num_iter']
  sbxdi = config['sbxdi']
  pmdi  = config['pmdi']
  pswap = config['pswap']
  rmp_matrix = np.zeros([K, K])

  # initialize
  population = np.random.rand(2 * N, D)
  skill_factor = np.array([i % K for i in range(2 * N)])
  factorial_cost = np.full([2 * N, K], np.inf)
  scalar_fitness = np.empty([2 * N])

  # evaluate
  for i in range(2 * N):
    sf = skill_factor[i]
    factorial_cost[i, sf] = functions[sf](population[i])
  scalar_fitness = calculate_scalar_fitness(factorial_cost)

  # sort 
  sort_index = np.argsort(scalar_fitness)[::-1]
  population = population[sort_index]
  skill_factor = skill_factor[sort_index]
  factorial_cost = factorial_cost[sort_index]
  ''''''
  ###################################################
  # ensure folder exists 
  os.makedirs("outputs", exist_ok=True)
  # generate unique filename
  while True:
      rand_code = ''.join(random.choices(string.ascii_lowercase + string.digits, k=6))
      filename = f"outputs/results/NIMS_CILS/mfeaii-fullsesil/mfeaiii_{rand_code}.csv"
      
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

    # learn rmp
    subpops    = get_subpops(population, skill_factor, N)
    rmp_matrix = learn_rmp(subpops, D)
    
    score_matrix = compute_score_matrix(skill_factor, scalar_fitness, rmp_matrix)
    pairs, selected = select_pairs(score_matrix, max_attempts=100)
    population, sf = reproduce(population, skill_factor, pairs, selected, len(population), sbxdi, pmdi)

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

    best_fitness = np.min(factorial_cost, axis=0)
    c1 = population[np.where(skill_factor == 0)][0]
    c2 = population[np.where(skill_factor == 1)][0]
    scalar_fitness = scalar_fitness[sort_index]

    # optimization info
    message = {'algorithm': 'mfea-s', 'rmp':round(rmp_matrix[0, 1], 1)}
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

'''
over-exploiting early structure and killing diversity too fast.
'''