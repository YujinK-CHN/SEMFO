import os
import csv
import numpy as np
from collections import defaultdict

# =========================
# CONFIG
# =========================
K = 6  # number of tasks

RESULTS_DIR = "results"
OUTPUT_SUFFIX = "_curves"

MODE = "best"   # "best" or "average"

# =========================
# CORE FUNCTION
# =========================
def parse_csv(file_path, K, mode="best"):
    """
    Returns:
        task_curves: (K, T)
        diversity_curve: (T,)
    """

    task_data = defaultdict(list)
    diversity = []

    with open(file_path, "r") as f:
        reader = csv.reader(f)
        header = next(reader)

        # column indices
        gen_idx = 0

        fit_start = 1
        fit_end = fit_start + K

        min_start = fit_end
        min_end = min_start + K

        div_idx = min_end

        for row in reader:
            gen = int(row[gen_idx])

            # choose source
            if mode == "best":
                values = row[min_start:min_end]
            else:
                values = row[fit_start:fit_end]

            for k in range(K):
                task_data[k].append(float(values[k]))

            diversity.append(float(row[div_idx]))

    task_curves = np.array([task_data[k] for k in range(K)])
    diversity = np.array(diversity)

    return task_curves, diversity


# =========================
# AVERAGE MULTIPLE RUNS
# =========================
def aggregate_runs(run_files, K, mode="best"):
    all_tasks = []
    all_div = []

    for f in run_files:
        tasks, div = parse_csv(f, K, mode)
        all_tasks.append(tasks)
        all_div.append(div)

    # align runs (assume same length; if not, truncate)
    min_len = min(t.shape[1] for t in all_tasks)

    all_tasks = np.stack([t[:, :min_len] for t in all_tasks])
    all_div = np.stack([d[:min_len] for d in all_div])

    # mean across runs
    mean_tasks = np.mean(all_tasks, axis=0)
    mean_div = np.mean(all_div, axis=0)

    return mean_tasks, mean_div


# =========================
# WRITE TXT FILES
# =========================
def write_curves(out_dir, algo_name, tasks, div, K):
    os.makedirs(out_dir, exist_ok=True)

    T = tasks.shape[1]

    # task curves
    for k in range(K):
        path = os.path.join(out_dir, f"{algo_name}_t{k+1}.txt")
        with open(path, "w") as f:
            for t in range(T):
                f.write(f"{t} {tasks[k, t]}\n")

    # diversity curve
    div_path = os.path.join(out_dir, f"{algo_name}_div.txt")
    with open(div_path, "w") as f:
        for t in range(T):
            f.write(f"{t} {div[t]}\n")


# =========================
# MAIN PIPELINE
# =========================
def process_all(results_dir, K, mode="best"):
    for algo in os.listdir(results_dir):
        algo_path = os.path.join(results_dir, algo)

        if not os.path.isdir(algo_path):
            continue

        run_files = [
            os.path.join(algo_path, f)
            for f in os.listdir(algo_path)
            if f.endswith(".csv")
        ]

        if len(run_files) == 0:
            continue

        print(f"Processing {algo} with {len(run_files)} runs...")

        tasks, div = aggregate_runs(run_files, K, mode)

        out_dir = os.path.join(results_dir, f"{algo}{OUTPUT_SUFFIX}")

        write_curves(out_dir, algo, tasks, div, K)

        print(f"Saved curves to {out_dir}")


# =========================
# RUN
# =========================
process_all(RESULTS_DIR, K, mode=MODE)