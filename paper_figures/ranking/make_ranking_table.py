"""
Final-generation numerical table for Section 4.5 (Ranking vs Fitness Proportion),
replacing/complementing Figure 5. No new experiments -- summarizes the existing
30-run CSVs in results/<variant>/.
"""
import os
import math
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, "results")

VARIANTS = [
    ("SEMFO-rank 0.5", "semfo-rank"),
    ("SEMFO-cost 0.03", "semfo-fitness 0.03"),
    ("SEMFO-cost 0.06", "semfo-fitness 0.06"),
    ("SEMFO-cost 0.1", "semfo-fitness 0.1"),
]
K = 6


def sigfig_fixed(value, sig):
    """Round to `sig` significant figures, always rendered as a fixed (non-
    scientific) decimal -- e.g. 2.6e+02 -> "260" instead of "2.6e+02"."""
    if value == 0:
        return "0"
    magnitude = math.floor(math.log10(abs(value)))
    decimals = max(sig - 1 - magnitude, 0)
    return f"{value:.{decimals}f}"


def final_gen_stats(folder, column):
    vals = []
    for f in os.listdir(folder):
        if not f.endswith(".csv"):
            continue
        df = pd.read_csv(os.path.join(folder, f))
        vals.append(df[column].iloc[-1])
    vals = np.array(vals)
    return vals.mean(), vals.std()


def build(column_prefix):
    """column_prefix: 'min_fitness_task' (best) or 'fitness_task' (avg)"""
    rows = []
    for label, folder_name in VARIANTS:
        folder = os.path.join(RESULTS, folder_name)
        row = {"method": label}
        for k in range(K):
            mean, std = final_gen_stats(folder, f"{column_prefix}_{k}")
            row[f"T{k+1}"] = (mean, std)
        rows.append(row)
    return rows


def to_latex_combined(best_rows, avg_rows, caption, label):
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{%s}" % caption)
    lines.append(r"\label{%s}" % label)
    lines.append(r"\begin{tabular}{ll" + "c" * K + "}")
    lines.append(r"\toprule")
    header = "Method & Metric & " + " & ".join(f"T$_{{{k+1}}}$" for k in range(K)) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")

    # best (lowest mean) per task, computed separately for each metric
    def best_per_task(rows):
        out = {}
        for k in range(K):
            col = f"T{k+1}"
            out[col] = min(row[col][0] for row in rows)
        return out

    best_best = best_per_task(best_rows)
    avg_best = best_per_task(avg_rows)

    def fmt_row(row, best_lookup):
        cells = []
        for k in range(K):
            col = f"T{k+1}"
            mean, std = row[col]
            s = f"{sigfig_fixed(mean, 3)} $\\pm$ {sigfig_fixed(std, 2)}"
            if row[col][0] == best_lookup[col]:
                s = r"\textbf{%s}" % s
            cells.append(s)
        return cells

    for best_row, avg_row in zip(best_rows, avg_rows):
        assert best_row["method"] == avg_row["method"]
        method = best_row["method"]
        best_cells = fmt_row(best_row, best_best)
        avg_cells = fmt_row(avg_row, avg_best)
        lines.append(
            r"\multirow{2}{*}{%s} & Best & " % method
            + " & ".join(best_cells) + r" \\"
        )
        lines.append(" & Avg & " + " & ".join(avg_cells) + r" \\")
        lines.append(r"\addlinespace")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


if __name__ == "__main__":
    best_rows = build("min_fitness_task")
    avg_rows = build("fitness_task")

    tex = to_latex_combined(
        best_rows,
        avg_rows,
        caption="Final-generation cost (mean $\\pm$ std over 30 runs) for different "
                "mate-selection threshold strategies on $S_\\mathrm{low}$. ``Best'' is "
                "best-individual cost, ``Avg'' is population-average cost. Lower is "
                "better; best per task in bold (computed separately per metric).",
        label="tab:ranking",
    )

    with open(os.path.join(BASE, "ranking_table.tex"), "w") as f:
        f.write(tex + "\n")

    print(tex)
