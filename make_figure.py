import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def normalize_curve(curve, mode="minmax"):
    curve = np.array(curve, dtype=float)

    if mode == "minmax":
        min_v = np.min(curve)
        max_v = np.max(curve)

        if max_v - min_v == 0:
            return np.zeros_like(curve)

        return (curve - min_v) / (max_v - min_v)

    elif mode == "zscore":
        mean = np.mean(curve)
        std = np.std(curve)

        if std == 0:
            return np.zeros_like(curve)

        return (curve - mean) / std

    else:
        raise ValueError("Unknown normalization mode")
    
def load_algorithm_data(algo_path, column):
    all_runs = []

    for file in os.listdir(algo_path):
        if file.endswith(".csv"):
            file_path = os.path.join(algo_path, file)
            df = pd.read_csv(file_path)

            if column not in df.columns:
                continue

            all_runs.append(df[column].values)

    if not all_runs:
        return None

    # make all runs same length (cut to shortest)
    min_len = min(len(run) for run in all_runs)
    all_runs = [run[:min_len] for run in all_runs]

    # average across runs
    avg = sum(all_runs) / len(all_runs)

    return avg


def plot_results(base_dir, column):
    plt.figure()

    for algo in os.listdir(base_dir):
        algo_path = os.path.join(base_dir, algo)

        if not os.path.isdir(algo_path):
            continue

        avg_curve = load_algorithm_data(algo_path, column)
        #avg_curve = normalize_curve(load_algorithm_data(algo_path, column), mode="zscore")

        if avg_curve is None:
            print(f"[WARNING] {algo} missing column: {column}")
            continue

        plt.plot(avg_curve, label=algo)

    plt.xlabel("Generation")
    plt.ylabel(f"log(fitness)")
    #plt.yscale("log")
    plt.yscale("symlog", linthresh=1e-6)
    plt.title(f"Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    base_dir = "outputs/results/CIMS_CILS_NIMS"  # root folder

    #column = input("Enter column name (e.g., fitness_avg): ")
    column = "fitness_task_0"
    plot_results(base_dir, column)
    column = "fitness_task_1"
    plot_results(base_dir, column)
    column = "fitness_task_2"
    plot_results(base_dir, column)
    column = "fitness_task_3"
    plot_results(base_dir, column)
    column = "fitness_task_4"
    plot_results(base_dir, column)
    column = "fitness_task_5"
    plot_results(base_dir, column)
    column = "diversity"
    plot_results(base_dir, column)