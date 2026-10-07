"""
Replaces Figure 1 (main comparison: SEMFO vs CEA/MFEA/MFEA-II) with a numerical
table, matching Table 3 (ranking)'s style: scriptsize, tight columns, Method with
Best/Avg sub-rows via multirow, best per column in bold. Grouped by benchmark
(S_low/S_high) via an outer multirow, same convention as Table 1 (FES cost) and
Table 1 (tasks) for missing S_high tasks ("----" for T5/T6).

No new experiments -- summarizes existing 30-run CSVs in
general_performance/results/ (S_low, 6 tasks) and func_high_similarity/results/
(S_high, 4 tasks).
"""
import os
import math
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))

METHOD_ORDER = [("CEA", "cea"), ("MFEA", "mfea"), ("MFEA-II", "mfeaii"), ("SEMFO", "semfo")]

BENCHMARKS = [
    ("$S_{\\mathrm{low}}$", "general_performance", 6),
    ("$S_{\\mathrm{high}}$", "func_high_similarity", 4),
]

MAX_K = 6


def final_gen_stats(folder, column):
    vals = []
    for f in os.listdir(folder):
        if not f.endswith(".csv"):
            continue
        df = pd.read_csv(os.path.join(folder, f))
        vals.append(df[column].iloc[-1])
    vals = np.array(vals)
    return vals.mean(), vals.std()


def build(benchmark_folder, k, column_prefix):
    rows = []
    for label, folder_name in METHOD_ORDER:
        folder = os.path.join(BASE, benchmark_folder, "results", folder_name)
        row = {"method": label}
        for t in range(k):
            mean, std = final_gen_stats(folder, f"{column_prefix}_{t}")
            row[f"T{t+1}"] = (mean, std)
        rows.append(row)
    return rows


def sigfig_fixed(value, sig):
    """Round to `sig` significant figures, always rendered as a fixed (non-
    scientific) decimal -- e.g. 2.6e+02 -> "260" instead of "2.6e+02"."""
    if value == 0:
        return "0"
    magnitude = math.floor(math.log10(abs(value)))
    decimals = max(sig - 1 - magnitude, 0)
    return f"{value:.{decimals}f}"


def fmt(mean, std):
    return f"{sigfig_fixed(mean, 3)} $\\pm$ {sigfig_fixed(std, 2)}"


def to_latex():
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Final-generation cost (mean $\pm$ std over 30 runs) for "
                 r"SEMFO vs.\ CEA, MFEA, and MFEA-II on both benchmark settings "
                 r"(Figure~1). ``Best'' is best-individual cost, ``Avg'' is "
                 r"population-average cost. Lower is better; best per task/metric in "
                 r"bold. $S_\mathrm{high}$ only has 4 tasks.}")
    lines.append(r"\label{tab:main_results}")
    lines.append(r"\begin{tabular}{lll" + "c" * MAX_K + "}")
    lines.append(r"\toprule")
    header = ("Benchmark & Method & Metric & "
               + " & ".join(f"T$_{{{t+1}}}$" for t in range(MAX_K)) + r" \\")
    lines.append(header)
    lines.append(r"\midrule")

    for bench_label, folder, k in BENCHMARKS:
        best_rows = build(folder, k, "min_fitness_task")
        avg_rows = build(folder, k, "fitness_task")

        best_per_task = {}
        avg_per_task = {}
        for t in range(k):
            col = f"T{t+1}"
            best_per_task[col] = min(r[col][0] for r in best_rows)
            avg_per_task[col] = min(r[col][0] for r in avg_rows)

        n_method_rows = len(METHOD_ORDER) * 2
        lines.append(
            r"\multirow{%d}{*}{%s}" % (n_method_rows, bench_label)
        )

        for best_row, avg_row in zip(best_rows, avg_rows):
            method = best_row["method"]

            def row_cells(row, best_lookup):
                cells = []
                for t in range(MAX_K):
                    if t >= k:
                        cells.append(r"----")
                        continue
                    col = f"T{t+1}"
                    mean, std = row[col]
                    s = fmt(mean, std)
                    if row[col][0] == best_lookup[col]:
                        s = r"\textbf{%s}" % s
                    cells.append(s)
                return cells

            lines.append(
                " & %s & Best & " % method
                + " & ".join(row_cells(best_row, best_per_task)) + r" \\"
            )
            lines.append(
                " & & Avg & "
                + " & ".join(row_cells(avg_row, avg_per_task)) + r" \\"
            )
            lines.append(r"\addlinespace")
        lines.append(r"\midrule")

    # remove trailing \midrule, replace with \bottomrule
    lines.pop()
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


if __name__ == "__main__":
    tex = to_latex()
    with open(os.path.join(BASE, "main_results_table.tex"), "w") as f:
        f.write(tex + "\n")
    print(tex)
