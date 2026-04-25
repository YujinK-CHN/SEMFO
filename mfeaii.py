from mtsoo import *
import csv
import os
import random
import string

def mfeaii(functions, config, callback=None):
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

  ###################################################
  # ensure folder exists 
  os.makedirs("outputs", exist_ok=True)
  # generate unique filename
  while True:
      rand_code = ''.join(random.choices(string.ascii_lowercase + string.digits, k=6))
      filename = f"outputs/results/CIMS_CILS_NIMS/mfeaii/mfeaii_{rand_code}.csv"
      
      if not os.path.exists(filename):
          break  # found unused name
      
  # logger
  log_file = open(filename, "w", newline="")
  writer = csv.writer(log_file)

  header = ["generation"] \
                + [f"fitness_task_{i}" for i in range(K)] \
                + [f"min_fitness_task_{i}" for i in range(K)] \
                + [f"max_fitness_task_{i}" for i in range(K)] \
                + ["diversity"]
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

    # select pair to crossover
    for i in range(0, N, 2):
      p1, p2 = population[i], population[i + 1]
      sf1, sf2 = skill_factor[i], skill_factor[i + 1]

      # crossover
      if sf1 == sf2:
        c1, c2 = sbx_crossover(p1, p2, sbxdi)
        c1 = mutate(c1, pmdi)
        c2 = mutate(c2, pmdi)
        c1, c2 = variable_swap(c1, c2, pswap)
        skill_factor[N + i] = sf1
        skill_factor[N + i + 1] = sf1
      elif sf1 != sf2 and np.random.rand() < rmp_matrix[sf1, sf2]:
        c1, c2 = sbx_crossover(p1, p2, sbxdi)
        c1 = mutate(c1, pmdi)
        c2 = mutate(c2, pmdi)
        # c1, c2 = variable_swap(c1, c2, pswap)
        if np.random.rand() < 0.5: skill_factor[N + i] = sf1
        else: skill_factor[N + i] = sf2
        if np.random.rand() < 0.5: skill_factor[N + i + 1] = sf1
        else: skill_factor[N + i + 1] = sf2
      else:
        p2  = find_relative(population, skill_factor, sf1, N)
        c1, c2 = sbx_crossover(p1, p2, sbxdi)
        c1 = mutate(c1, pmdi)
        c2 = mutate(c2, pmdi)
        c1, c2 = variable_swap(c1, c2, pswap)
        skill_factor[N + i] = sf1
        skill_factor[N + i + 1] = sf1

      population[N + i, :], population[N + i + 1, :] = c1[:], c2[:]

    ''''''
    # evaluate - MFEA origin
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
    # ------ evaluate each agent on each task ------
    eval_factorial_cost = np.full([2 * N, K], np.inf)
    for sf in range(K):
      for i in range(2 * N):
        eval_factorial_cost[i, sf] = functions[sf](population[i])
    message = {'algorithm': 'mfeaii', 'rmp':round(rmp_matrix[0, 1], 1)}
    results = get_global_optimization_results(t, population, eval_factorial_cost, message)
    if callback:
      callback(results)

    ########################################################
    fitness_values = [res.fun for res in results]
    genotype_div = np.mean(np.std(population, axis=0))
    div = genotype_div / (1 + genotype_div)
    min_values = [res.min for res in results]
    max_values = [res.max for res in results]
    writer.writerow([t] + fitness_values + min_values + max_values + [div])
    ########################################################

    desc = 'gen:{} fitness:{} message:{}'.format(t, ' '.join('{:0.6f}'.format(res.fun) for res in results), message)
    iterator.set_description(desc)
