import yaml
from .operators import get_best_individual, get_pop_average_performance
from scipy.optimize import OptimizeResult

def load_config(path='config.yaml'):
  with open(path) as fp:
    #config = yaml.load(fp)
    config = yaml.safe_load(fp)
  return config

def get_optimization_results(t, population, factorial_cost, scalar_fitness, skill_factor, message):
  K = len(set(skill_factor))
  N = len(population) // 2
  results = []
  for k in range(K):
    result         = OptimizeResult()
    x, fun         = get_best_individual(population, factorial_cost, scalar_fitness, skill_factor, k)
    result.x       = x
    result.fun     = fun
    result.message = message
    result.nit     = t
    result.nfev    = (t + 1) * N
    results.append(result)
  return results

def get_global_optimization_results(t, population, factorial_cost, message):
  K = factorial_cost.shape[1]
  N = len(population) // 2
  results = []
  for k in range(K):
    result         = OptimizeResult()
    x, min, max, fun = get_pop_average_performance(factorial_cost, k)
    result.x       = x
    result.min     = min
    result.max     = max
    result.fun     = fun
    result.message = message
    result.nit     = t
    result.nfev    = (t + 1) * N
    results.append(result)
  return results