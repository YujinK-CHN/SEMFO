"""
Computes the intrinsic (algorithm-required) function-evaluation (FE) cost of
each method, for the reviewer-requested cost comparison table.

"Intrinsic" here means: the evaluations the optimization loop itself needs to
make its next decision, not the extra full-population/all-task evaluation
that cea.py/mfea.py/mfeaii.py/semfo.py additionally perform purely to produce
the diagnostic CSV columns used for convergence plots. That diagnostic pass
was empirically confirmed (see conversation) to cost 2*N*K extra evaluations
per generation for the skill-factor family and is excluded here since it is
not required by the optimizer -- including it would conflate "cost of
plotting" with "cost of optimizing".

Formulas (verified against instrumented call counts, see chat):
  Skill-factor family (cea, mfea, mfeaii):
    each of the 2N initial individuals is evaluated once, on its own skill
    factor; each generation produces N offspring, each evaluated once, on
    its inherited skill factor.
      init:      2*N
      per gen:   N
      total(T):  2*N + T*N

  SEMFO family (semfo, semfo_canonical), multi-task-aware evaluation:
    every individual must be scored on every one of the K tasks, since
    rank-based mating/survival needs full task-wise fitness. After the
    survivor-caching fix (only the N new offspring are re-evaluated each
    generation; the N carried-over survivors' costs are reused):
      init:      2*N*K
      per gen:   N*K
      total(T):  2*N*K + T*N*K = N*K*(T+2)
"""
import csv


def mfea_family_fes(N, T):
    return {"init": 2 * N, "per_gen": N, "total": 2 * N + T * N}


def semfo_family_fes(N, K, T):
    per_gen = N * K
    return {"init": 2 * per_gen, "per_gen": per_gen, "total": N * K * (T + 2)}


def build_table(configs):
    rows = []
    for label, pop_size, K, T in configs:
        N = pop_size * K
        base = mfea_family_fes(N, T)
        semfo = semfo_family_fes(N, K, T)
        rows.append({
            "setting": label,
            "pop_size": pop_size,
            "K": K,
            "T": T,
            "N": N,
            "cea_mfea_mfeaii_per_gen": base["per_gen"],
            "cea_mfea_mfeaii_total": base["total"],
            "semfo_per_gen": semfo["per_gen"],
            "semfo_total": semfo["total"],
            "overhead_factor": semfo["per_gen"] / base["per_gen"],
        })
    return rows


if __name__ == "__main__":
    configs = [
        ("6-task low-similarity (general_performance / ablation_mating)", 4, 6, 5000),
        ("4-task high-similarity (func_high_similarity)", 4, 4, 5000),
    ]
    rows = build_table(configs)

    with open("fes_table.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(r)
