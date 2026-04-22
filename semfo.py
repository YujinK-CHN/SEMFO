from mtsoo import *
import csv
import os
import random
import string

###################### Mating Matrix #####################

def known_classes(fitness, threshold=0.1):
    """Return indices of classes this model knows (above threshold)."""
    #print(fitness)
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

def build_score_matrix(fitness_matrix, **kwargs):
    """
    Build a matrix of directional mating scores.
    kwargs are passed to mating_score.
    """
    scores = {}
    for a in range(fitness_matrix.shape[0]):
        fa = fitness_matrix[a]
        scores[a] = {}
        for b in range(fitness_matrix.shape[0]):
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



def bidirectional_selection(scores, return_loners=True):
    models = list(scores.keys())
    available = set(models)

    pairs = []

    while len(available) > 1:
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
                b in available and
                choices.get(b) == a and
                a not in matched and
                b not in matched
            ):
                pair = tuple(sorted((a, b)))
                pairs.append(pair)
                pairs.append(pair)
                matched.update([a, b])

        # Step 3: remove matched
        available -= matched

        # Step 4 (optional but important): fallback greedy pairing
        if len(matched) == 0:
            # no mutual matches → force pairing to avoid deadlock
            a = available.pop()
            b = available.pop()
            pair = tuple(sorted((a, b)))
            pairs.append(pair)

    loners = list(available)

    if return_loners:
        return pairs, loners
    return pairs


# this will be called.
def mate_with_population_info(
                    factorial_cost, 
                    threshold=0.1,
                    weight_extra=0.9, 
                    weight_common=0.1):
    # Build directional score matrix (from our earlier code)
    fitness_matrix = 1 / (1 + factorial_cost)
    scores = build_score_matrix(
                        fitness_matrix, 
                        mode="threshold", 
                        threshold=threshold, 
                        weight_extra=weight_extra,
                        weight_common=weight_common
                      )
    #print("Scores:\n", scores)
    # Do bidirectional probabilistic selection
    pairs, loners = bidirectional_selection(scores) 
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
  rmp_matrix = np.zeros([K, K])

  # initialize
  population = np.random.rand(N, D)
  skill_factor = np.array([i % K for i in range(N)])
  factorial_cost = np.full([N, K], np.inf)
  scalar_fitness = np.empty([N])

  # evaluate
  for sf in range(K):
     for i in range(N):
        factorial_cost[i, sf] = functions[sf](population[i])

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

  # permute current population
  permutation_index = np.random.permutation(N)
  population[:N] = population[:N][permutation_index]
  skill_factor[:N] = skill_factor[:N][permutation_index]
  factorial_cost[:N] = factorial_cost[:N][permutation_index]
  factorial_cost[N:] = np.inf
  #print(population.shape)
  #print(skill_factor.shape)
  #print(factorial_cost.shape)

  # evolve
  iterator = trange(T)
  for t in iterator:
    
    # SESiL mating
    pairs, loners = mate_with_population_info(factorial_cost, threshold=tau, weight_extra=0.9, weight_common=0.1)
    #print(loners)

    # ---- pairs (crossover) ----
    for (i, j) in pairs:
      p1, p2 = population[i], population[j]
      #sf1, sf2 = skill_factor[i], skill_factor[j]

      c1, c2 = sbx_crossover(p1, p2, sbxdi)
      c1 = mutate(c1, pmdi)
      c2 = mutate(c2, pmdi)
      #sf_c1 = sf1 if np.random.rand() < 0.5 else sf2
      #sf_c2 = sf1 if np.random.rand() < 0.5 else sf2
      population[i] = c1
      population[j] = c2
      #skill_factor[i] = sf_c1
      #skill_factor[j] = sf_c2


    # evaluate
    for sf in range(K):
      for i in range(N):
          factorial_cost[i, sf] = functions[sf](population[i])
    scalar_fitness = calculate_scalar_fitness(factorial_cost)

    # sort
    sort_index = np.argsort(scalar_fitness)[::-1]
    population = population[sort_index]
    skill_factor = skill_factor[sort_index]
    factorial_cost = factorial_cost[sort_index]
    scalar_fitness = scalar_fitness[sort_index]

    # optimization info
    message = {'algorithm': 'mfeaii', 'rmp':round(rmp_matrix[0, 1], 1)}
    results = get_optimization_results(t, population, factorial_cost, scalar_fitness, skill_factor, message)
    if callback:
      callback(results)

    ########################################################
    fitness_values = [res.fun for res in results]
    avg_fitness = sum(fitness_values) / len(fitness_values)
    writer.writerow([t] + fitness_values + [avg_fitness])
    ########################################################

    desc = 'gen:{} fitness:{} message:{}'.format(t, ' '.join('{:0.6f}'.format(res.fun) for res in results), message)
    iterator.set_description(desc)
