"""
Regenerate every existing figure PDF under paper_figures/, in place, using the
rasterized-curve version of plot_results (see make_paper_figure.py). This does
not change what is plotted -- it only shrinks file size by rasterizing the
data curves instead of storing every generation as vector path data.

For each experiment folder that has a results/ subfolder, we look at whatever
output subfolders already exist (e.g. pdf/, or pdf-avg/ + pdf-best/) and infer,
from the existing filenames, which column to replot into each. Folders with no
results/ subfolder (currently just figures/) are skipped since there's no
source data to regenerate from.
"""
import os

from make_paper_figure import plot_results

BASE = os.path.dirname(os.path.abspath(__file__))

# Folders (relative to paper_figures/) whose ORIGINAL committed PDFs had no
# legend, verified by extracting text from the HEAD-committed PDFs. Every
# other folder originally had a legend. Preserve that per-folder split when
# regenerating so file size shrinks but the original look is unchanged.
NO_LEGEND_DIRS = {
    "func_high_similarity/pdf-avg",
    "func_high_similarity/pdf-best",
    "general_performance/pdf-avg",
    "general_performance/pdf-best",
    "task_biased/pdf-avg",
    "task_biased/pdf-best",
    "ranking/pdf",
    "ablation_mating/pdf",
}


def infer_mode(column):
    return None if column == "diversity" else "log"


def regenerate_experiment(exp_dir, exp_name):
    results_dir = os.path.join(exp_dir, "results")
    if not os.path.isdir(results_dir):
        print(f"[SKIP] {exp_dir} (no results/ subfolder)")
        return

    for entry in sorted(os.listdir(exp_dir)):
        out_dir = os.path.join(exp_dir, entry)
        if not os.path.isdir(out_dir) or entry == "results":
            continue

        pdf_files = sorted(f for f in os.listdir(out_dir) if f.endswith(".pdf"))
        if not pdf_files:
            continue

        rel_key = f"{exp_name}/{entry}"
        show_legend = rel_key not in NO_LEGEND_DIRS

        for pdf_file in pdf_files:
            column = pdf_file[:-4]
            mode = infer_mode(column)
            print(f"  regenerating {out_dir}/{pdf_file} (column={column}, mode={mode}, legend={show_legend})")
            plot_results(results_dir, column, mode=mode, shade="variance", output_dir=out_dir, show_legend=show_legend)


def main():
    for entry in sorted(os.listdir(BASE)):
        exp_dir = os.path.join(BASE, entry)
        if not os.path.isdir(exp_dir):
            continue
        print(f"[EXPERIMENT] {entry}")
        regenerate_experiment(exp_dir, entry)


if __name__ == "__main__":
    main()
