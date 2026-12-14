"""
CEA: a canonical evolutionary algorithm on all tasks at once. One population, no
sub-populations and no skill factors: every individual is evaluated on every
task, parents are paired at random, and the N best by scalar fitness (1 / best
rank over the tasks) survive.
"""
from mtsoo import *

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

  # initialize and evaluate
  population = np.random.rand(2 * N, D)
  factorial_cost = np.array([[f(x) for f in functions] for x in population])

  # sort
  sort_index = np.argsort(calculate_scalar_fitness(factorial_cost))[::-1]
  population = population[sort_index]
  factorial_cost = factorial_cost[sort_index]

  # evolve
  for t in budget.generations():
    # random pairs from the whole population
    parents = np.random.permutation(N)
    for i in range(0, N, 2):
      p1, p2 = population[parents[i]], population[parents[i + 1]]
      c1, c2 = sbx_crossover(p1, p2, sbxdi)
      c1 = mutate(c1, pmdi)
      c2 = mutate(c2, pmdi)
      c1, c2 = variable_swap(c1, c2, pswap)
      population[N + i, :], population[N + i + 1, :] = c1[:], c2[:]

    # evaluate the offspring on every task
    for i in range(N, 2 * N):
      factorial_cost[i] = [f(population[i]) for f in functions]

    # sort: the first N survive
    sort_index = np.argsort(calculate_scalar_fitness(factorial_cost))[::-1]
    population = population[sort_index]
    factorial_cost = factorial_cost[sort_index]

    if budget.log_due():
      logger.log_generation(t, budget.used, population[:N], factorial_cost[:N])
