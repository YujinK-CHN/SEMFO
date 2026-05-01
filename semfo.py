from mtsoo import *
import csv
import os
import random
import string
import numpy as np

def semfo_loner_mutate(x_i, population, factorial_cost, sbxdi, pswap, pmdi):
    """
    SEMFO loner mutation (corrected):

    1. For each task k:
       - compute score_{i,k} = rank_{i,k} + 0.3 * mean_rank_i
       - pick best agent for that task based on this score
    2. Collect K agents → mating_range
    3. Uniformly sample one agent
    4. Perform mutation
    """

    total_N, K = factorial_cost.shape

    # -------------------------
    # rank computation
    # -------------------------
    ranks = np.argsort(factorial_cost, axis=0) + 1
    #print(ranks)
    mean_rank = np.mean(ranks, axis=1)
    #print(mean_rank)

    # -------------------------
    # build mating_range (K agents via score per task)
    # -------------------------
    mating_range = []

    for k in range(K):
        # compute score for ALL agents on task k
        score_k = ranks[:, k] + 0.3 * mean_rank
        #print(score_k)

        # pick best agent under this score
        best_agent_idx = np.argmin(score_k)

        mating_range.append(best_agent_idx)
    

    #print(mating_range)
    # -------------------------
    # uniformly pick one
    # -------------------------
    mating_ids = list(set(mating_range)) # remove duplication for diversity.
    #print(mating_ids)
    selected_id = np.random.choice(mating_ids)
    #print(selected_id)
    x_j = population[selected_id]
    #print(selected_id)

    # -------------------------
    # mutation
    # -------------------------
    c1, c2 = sbx_crossover(x_i, x_j, sbxdi)
    c1 = mutate(c1, pmdi)
    c2 = mutate(c2, pmdi)
    c1, c2 = variable_swap(c1, c2, pswap)

    # -------------------------
    # randomly select one from c1 and c2
    # -------------------------
    if np.random.rand() < 0.5:
        return c1
    else:
        return c2

##################### SEMFO survival #####################

# Min-rank with soft backup
def semfo_survival(population, factorial_cost, alpha=0.3):
    """
    population: (2N, D)
    factorial_cost: (2N, K)
    
    Returns:
        population with top N individuals placed in population[0:N]
    """
    total_N, K = factorial_cost.shape
    keep_n = int(total_N * 0.5)  # should be N

    # rank-based utility
    ranks = np.argsort(factorial_cost, axis=0) + 1
    #print(ranks)
    best_rank = np.min(ranks, axis=1)
    #print(best_rank)
    mean_rank = np.mean(ranks, axis=1)
    #print(mean_rank)

    score = best_rank + alpha * mean_rank
    #print(score)

    order = np.argsort(score)
    #print(order)

    selected = set()
    
    for i in order:
        if len(selected) >= keep_n:
            break
        selected.add(i)

    selected = np.array(list(selected))

    # CRITICAL: copy survivors into first half
    new_population = population.copy()
    new_factorial_cost = factorial_cost.copy()
    new_population[:keep_n] = population[selected]
    new_factorial_cost[:keep_n] = factorial_cost[selected]

    return new_population, new_factorial_cost

##################### SEMFO survival #####################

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
    #print(fitness_a)
    #print(fitness_b)
    if mode == "threshold":
        known_a = known_classes(fitness_a, threshold)
        known_b = known_classes(fitness_b, threshold)

        extra_skills = known_b - known_a
        common_skills = known_a & known_b

        score = weight_extra * sum(fitness_b[i] for i in extra_skills)
        score += weight_common * sum(fitness_b[i] for i in common_skills)
    #print("score: ", score)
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
    alpha = config['alpha']
    max_attempts = config['max_attempts']
    window = config['window']
    specialize_trigger = config['trigger_weight']
    enable_semfo_mutatation = config['enable_semfo_mutatation']

    # initialize
    population = np.random.rand(2 * N, D)
    factorial_cost = np.full([2 * N, K], np.inf)

    # evaluate
    for sf in range(K):
        for i in range(2 * N):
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

    header = ["generation"] \
                + [f"fitness_task_{i}" for i in range(K)] \
                + [f"min_fitness_task_{i}" for i in range(K)] \
                + [f"max_fitness_task_{i}" for i in range(K)] \
                + ["diversity"]
    writer.writerow(header)
    ###################################################

    # evolve
    div_history = []
    specialize_count = 0
    iterator = trange(T)
    for t in iterator:
        '''
        # evaluate fitness (duplicate)
        for sf in range(K):
            for i in range(2 * N):
                factorial_cost[i, sf] = functions[sf](population[i])
        #factorial_cost[N:] = np.inf # for fairness, only consider top N individuals 
        '''
        # adaptive threshold on weight coefficients and SESiL mating
        genotype_div = np.mean(np.std(population, axis=0))
        '''
        div = genotype_div + 0.5 * performance_div
        w1 = total_div / (1 + total_div)
        w2 = 1 - w1
        '''
        div = genotype_div / (1 + genotype_div)
        ''''''
        div_history.append(div)
        if len(div_history) > window:
            div_history.pop(0)
        threshold = np.mean(div_history)
        '''
        threshold = 0.07 # <------- assume we know where the diversity converages.
        
        if div > threshold:
            mode = "generalist"
        else:
            mode = "specialist"
        '''
        if div > threshold: # if use window avg, need ">" -> div converage
            specialize_count += 1
        '''
        if mode == "generalist":
            w1 = 0.9
            w2 = 0.1
        else:
            w1 = 0.1
            w2 = 0.9
        '''
        if specialize_count < specialize_trigger:
            # being generalist
            w1 = 0.9
            w2 = 0.1
        else:
            # become specialist
            w1 = 0.1
            w2 = 0.9
        #print(w1)
        #print(w2)

        factorial_cost[N:] = 0.0 # for fairness, only consider top N individuals
        pairs, loners = mate_with_population_info(
                                            N,
                                            factorial_cost, 
                                            threshold=tau, 
                                            weight_extra=w1, 
                                            weight_common=w2,
                                            max_attempts=max_attempts)
        #print(len(pairs))
        #print(len(loners))

        # ---- pairs (crossover) ----
        index = 0
        for k in range(0, len(pairs), 2):
            i, j = pairs[k]
            p1, p2 = population[i], population[j]
            c1, c2 = sbx_crossover(p1, p2, sbxdi)
            
            c1 = mutate(c1, pmdi)
            c2 = mutate(c2, pmdi)
            '''
            c1 = differ_mutation(c1, population, factorial_cost)
            c2 = differ_mutation(c2, population, factorial_cost)
            '''
            population[N + k, :], population[N + k + 1, :] = c1[:], c2[:]
            index = N + k + 1

        for k, i in enumerate(loners):
            p = population[i]
            if enable_semfo_mutatation == True:
                c = semfo_loner_mutate(p, population, factorial_cost, sbxdi, pswap, pmdi)
            else:
                c = mutate(p, pmdi)
            population[index+k, :] = c[:]

        ####################### SEMFO evaluation ####################### 

        # ------ evaluate each agent on each task ------
        for sf in range(K):
            for i in range(2 * N):
                factorial_cost[i, sf] = functions[sf](population[i])

        # optimization info
        message = {'algorithm': 'semfo', 'div: ':div}
        results = get_global_optimization_results(t, population, factorial_cost, message)
        if callback:
            callback(results)
        
        # ------- SEMFO survival -------
        population, factorial_cost = semfo_survival(population, factorial_cost, alpha=alpha)
            
        ####################### SEMFO evaluation #######################
        ''''''
        ########################################################
        fitness_values = [res.fun for res in results]
        min_values = [res.min for res in results]
        max_values = [res.max for res in results]
        writer.writerow([t] + fitness_values + min_values + max_values + [div])
        ########################################################
        
        desc = 'gen:{} fitness:{} message:{}'.format(t, ' '.join('{:0.6f}'.format(res.min) for res in results), message)
        iterator.set_description(desc)
