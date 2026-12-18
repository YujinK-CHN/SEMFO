"""
Tables for the COD benchmark (30 seeds), written as Markdown:
  Table 1  best cost per task: SEMFO vs CEA, MFEA, MFEA-II
  Table 2  the balance between generalists and specialists
  Table 3  ablation: SEMFO vs specialists only

    python tables.py [output]        default: results/table_cod.md

Reads results/baselines/{cea,mfea,mfeaii}, results/cod/semfo and
results/cod_specialists/semfo (see SRC). Run from the repo folder.
"""
import sys, numpy as np
from scipy.stats import mannwhitneyu, spearmanr
OUT = sys.argv[1] if len(sys.argv) > 1 else 'results/table_cod.md'
SRC = {'cea': 'results/baselines/cea', 'mfea': 'results/baselines/mfea', 'mfeaii': 'results/baselines/mfeaii', 'semfo': 'results/cod/semfo',
       'spec': 'results/cod_specialists/semfo'}
LEVELS = [('shift_0', 'COD-0', '0'), ('shift_0002', 'COD-1', '0.002'), ('shift_001', 'COD-2', '0.01'), ('shift_005', 'COD-3', '0.05'), ('shift_03', 'COD-4', '0.30')]
TASKS = ('Sphere', 'Rosenbrock', 'Ackley', 'Rastrigin', 'Griewank', 'Weierstrass', 'Schwefel')
def load(m, b): return [np.load(f'{SRC[m]}/{b}/seed{s}.npz') for s in range(30)]
def best(m, b): return np.array([z['external_cost'][-1].astype(float).min(0) for z in load(m, b)])
def sci(v):
    if v == 0: return '0'
    e = int(np.floor(np.log10(abs(v)))); return f'{v:.2f}' if -2 <= e < 3 else f'{v / 10**e:.2f}e{e:+d}'.replace('e+', 'e')
def mark(x, y):   # x = other method, y = SEMFO; returns symbol and outcome index for SEMFO (0 better, 1 similar, 2 worse)
    p = 1.0 if np.allclose(x, y) else mannwhitneyu(x, y).pvalue
    if p >= 0.05: return '≈', 1
    return ('+', 2) if np.median(x) < np.median(y) else ('−', 0)
def table(cols, names, title, note):
    out = [f'\n## {title}\n', note + '\n', '| Level | Task | ' + ' | '.join(names) + ' |', '|---|---|' + '---|' * len(cols)]
    wtl = {m: [0, 0, 0] for m in cols if m != 'semfo'}
    for b, lv, _ in LEVELS:
        D = {m: best(m, b) for m in cols}
        for k, n in enumerate(TASKS):
            lo = int(np.argmin([D[m][:, k].mean() for m in cols])); cells = []
            for i, m in enumerate(cols):
                x = D[m][:, k]; c = f'{sci(x.mean())} ({sci(x.std(ddof=1))})'
                if i == lo: c = f'**{c}**'
                if m != 'semfo':
                    s, o = mark(x, D['semfo'][:, k]); wtl[m][o] += 1; c += f' {s}'
                cells.append(c)
            out.append(f'| {lv if k == 0 else ""} | {n} | ' + ' | '.join(cells) + ' |')
    out.append('| **SEMFO better / similar / worse** | | ' + ' | '.join(f'{wtl[m][0]} / {wtl[m][1]} / {wtl[m][2]}' if m != 'semfo' else '–' for m in cols) + ' |')
    return out
MARKS = ('Mark after a method: Mann-Whitney U test against SEMFO (p < 0.05): **+** that method significantly better than SEMFO, '
         '**−** significantly worse, **≈** no significant difference. Last row: tasks where SEMFO is better / similar / worse.')
out = ['# Results on the COD benchmark (30 independent runs)\n',
       'Equal budget for every method (50,000 evaluations per task). Best cost: lowest cost on the task in the final population, '
       'scored in the same way for every method. Values: mean (std). Bold: lowest mean.']
out += table(['cea', 'mfea', 'mfeaii', 'semfo'], ['CEA', 'MFEA', 'MFEA-II', 'SEMFO'], 'Table 1. Best cost per task: SEMFO vs baselines', MARKS)
# Table 2: balance
out += ['\n## Table 2. The balance between generalists and specialists\n',
        'Generalist share: fraction of generalists, averaged over the last quarter of the run (initial share 0.50). Children with a '
        'generalist parent: share of all children over the run (G×G or G×S couples). p: Mann-Whitney U test of the generalist share against COD-0. '
        'Values: mean (std) over 30 runs.\n',
        '| Level | Optimum distance | Generalist share | Children with a generalist parent | p vs COD-0 |',
        '|---|---|---|---|---|']
share = {}
for b, lv, dist in LEVELS:
    Z = load('semfo', b)
    sh = np.array([z['type'].mean(1)[int(.75 * len(z['type'])):].mean() for z in Z]); share[b] = sh
    ch = np.array([z['offspring_by_couple'][-1] for z in Z]).astype(float); g = (ch[:, 0] + ch[:, 1]) / ch.sum(1)
    p = '–' if b == 'shift_0' else (lambda v: '< 0.001' if v < 0.001 else f'{v:.3f}')(mannwhitneyu(share['shift_0'], sh).pvalue)
    out.append(f'| {lv} | {dist} | {sh.mean():.3f} ({sh.std(ddof=1):.3f}) | {g.mean():.3f} ({g.std(ddof=1):.3f}) | {p} |')
x = np.concatenate([[float(d)] * 30 for _, _, d in LEVELS]); y = np.concatenate([share[b] for b, _, _ in LEVELS])
rho, p = spearmanr(x, y)
sm = mannwhitneyu(share['shift_0002'], share['shift_005']).pvalue
out.append(f'\nOptimum distance: RMS distance per variable between the optima of any two tasks (search space width 1). Spearman correlation '
           f'between distance and generalist share over 150 runs: ρ = {rho:.2f} (p = {p:.1e}). COD-1 vs COD-3: p = {sm:.1e}.')
out += table(['spec', 'semfo'], ['Specialists only', 'SEMFO'], 'Table 3. Ablation: do generalists help the specialists?',
             'Specialists only: SEMFO without generalists (initial share 0, no type switching), so specialists mate only within '
             'their task and there is no transfer between tasks. ' + MARKS)
open(OUT, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
