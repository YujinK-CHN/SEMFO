from mtsoo import *

from semfo.logging import score_all
from semfo.registry import METHODS


@METHODS.register('cea')
def cea(budget, config, logger):
  # unpacking hyper-parameters
  functions = budget.functions
  K = len(functions)
  N = config['pop_size']
  D = config['dimension']
  sbxdi = config['sbxdi']
  pmdi  = config['pmdi']
  pswap = config['pswap']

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

  # evolve
  for t in budget.generations():
    # permute current population
    permutation_index = np.random.permutation(N)
    population[:N] = population[:N][permutation_index]
    skill_factor[:N] = skill_factor[:N][permutation_index]
    factorial_cost[:N] = factorial_cost[:N][permutation_index]
    factorial_cost[N:] = np.inf

    # select pair to crossover
    for i in range(0, N, 2):
      # extract parent
      p1  = population[i]
      sf1 = skill_factor[i]
      p2  = find_relative(population, skill_factor, sf1, N)
      # recombine parent
      c1, c2 = sbx_crossover(p1, p2, sbxdi)
      c1 = mutate(c1, pmdi)
      c2 = mutate(c2, pmdi)
      c1, c2 = variable_swap(c1, c2, pswap)
      # save child
      population[N + i, :], population[N + i + 1, :] = c1[:], c2[:]
      skill_factor[N + i] = sf1
      skill_factor[N + i + 1] = sf1

    # evaluate - MFEA origin
    for i in range(N, 2 * N):
      sf = skill_factor[i]
      factorial_cost[i, sf] = functions[sf](population[i])
    scalar_fitness = calculate_scalar_fitness(factorial_cost)

    # sort
    sort_index     = np.argsort(scalar_fitness)[::-1]
    population     = population[sort_index]
    skill_factor   = skill_factor[sort_index]
    factorial_cost = factorial_cost[sort_index]
    scalar_fitness = scalar_fitness[sort_index]

    c1 = population[np.where(skill_factor == 0)][0]
    c2 = population[np.where(skill_factor == 1)][0]

    if budget.log_due():
      # diagnostics only: score everyone on every task, not charged to the budget
      logger.log_generation(t, budget.used, population, score_all(population, budget.raw))
