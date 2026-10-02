# Revision Letter Draft — SEMFO

Point-by-point mapping from each reviewer comment to what was actually changed this
session. Draft language for a rebuttal letter is included per point; adapt tone/length
to the venue's format. Items marked **NOT DONE** are honest gaps — don't claim them as
addressed without following through first.

---

## Review 1

### R1.1 — Writing/presentation rigor, standardize experimental settings
**Status: Partially addressed.**
- Added explicit definition of the diversity squash: Section 3.1 now states
  $\bar{s}_t = d_t/(1+d_t)$ with $d_t$ defined, instead of leaving `normalize(...)`
  undefined.
- Added "Shaded regions in all figures denote $\pm1$ standard deviation across the 30
  runs." to Section 4.1 — this was previously unstated anywhere.
- Algorithm 1/2/3 pseudocode corrected for internal consistency (see R2.2 below), which
  also improves overall rigor.

> *Draft response:* "We thank the reviewer for this feedback. We have clarified the
> diversity computation (Section 3.1), explicitly stated the meaning of shaded regions
> in all figures (Section 4.1), and corrected several pseudocode inconsistencies
> identified independently by Reviewer 2 (see our response to R2.2), which we believe
> together improve the rigor and reproducibility of the presentation."

### R1.2 — Bidirectional mating's novelty not sufficiently highlighted
**Status: Addressed.**
- Added to Section 2.3, after the SESiL citation: "Unlike these one-directional
  preference schemes, SEMFO's mating score is asymmetric
  ($S(\mathbf{a}\to\mathbf{b}) \neq S(\mathbf{b}\to\mathbf{a})$) and requires the
  sampled choices to mutually agree, so knowledge transfer is gated by reciprocal
  compatibility rather than one party's unilateral preference."

> *Draft response:* "We have added a direct contrast against the cited adaptive
> mate-choice methods (ad-MOEA, C-TAEA-II) in Section 2.3, clarifying that SEMFO's
> mechanism is distinguished by an asymmetric, directional scoring function combined
> with a mutual-agreement requirement, rather than a one-sided preference rule."

### R1.3 — Only optimization performance reported; convergence/diversity/cost missing
**Status: Addressed.**
- Added Table 2 (function-evaluation cost per generation and total, for both benchmark
  settings), directly reporting computational cost.
- Population diversity was already reported (Figure 4); convergence curves already
  reported (Figure 1). Cross-referenced explicitly in the cost-table caption.

> *Draft response:* "We have added Table 2, reporting function-evaluation cost per
> generation and over the full run for all methods on both benchmark settings.
> Convergence behavior (Figure 1) and population diversity (Figure 4) were already
> reported and are now explicitly cross-referenced alongside this cost analysis."

### R1.4 — Need ablation isolating bidirectional mating's contribution
**Status: Addressed.**
- New ablation: `SEMFO (canonical)`, identical to SEMFO in every respect except mate
  selection is replaced with uniform random pairing (no scoring, no mutual acceptance).
  Same 30-repeat/5000-generation protocol as the main comparison. New Figure 2.
- Result: bidirectional SEMFO converges faster and to a better final value than the
  canonical variant on every task tested.

> *Draft response:* "We have added a targeted ablation (Figure 2, Section 4.2)
> comparing SEMFO against a variant using canonical (uniform random) mate selection in
> place of bidirectional acceptance, with every other component held fixed. The
> bidirectional mechanism shows a clear, consistent advantage across tasks, isolating
> its specific contribution."

---

## Review 2

### R2.1 — Contribution is limited (follows SESiL + standard operators)
**Status: Partially addressed — framing only, not a new mechanism.**
- Added explicit acknowledgment in the intro that SEMFO follows the SESiL mate-choice
  design (already present before this session).
- R1.2's novelty sentence (above) sharpens what specifically differs.
- We have **not** added a new transfer model or evolutionary mechanism — doing so is
  out of scope for a revision and would be over-claiming. The response leans on framing
  the contribution honestly (a validated mechanism + systematic ablation of its core
  claim) rather than disputing the premise.

> *Draft response:* "We acknowledge SEMFO builds on the SESiL mate-choice paradigm, as
> now stated explicitly in Section 1. Our contribution is the combination of this
> mechanism with rank-based skill assignment and the specific mating/survival design
> described in Section 3, validated with a dedicated ablation (Figure 2) isolating the
> bidirectional mechanism's effect — which we believe is a meaningful empirical
> contribution even without a novel transfer model."

### R2.2 — Algorithm description inconsistencies
**Status: Addressed, all three sub-points.**

**(a) Algorithm 1 mode-switch could trigger and immediately switch back.**
Two independent `\If{generalist}...\EndIf` / `\If{specialist}...\EndIf` blocks merged
into a single `\If...\Else...\EndIf`, making the two branches mutually exclusive within
one generation.

**(b) Text uses argmax, Algorithm 2 uses sampling.**
Section 3.2.4 rewritten: `$i_\mathbf{b} = \arg\max P(\cdot\mid\mathbf{a})$` replaced
with sampling notation matching Algorithm 2 exactly
(`$choice(\mathbf{a})\sim P(\cdot\mid\mathbf{a})$`, pair forms iff
`$choice(\mathbf{a})=\mathbf{b}$ and $choice(\mathbf{b})=\mathbf{a}$`).

**(c) Algorithm 3 says "top N", text says "N−K + elites".**
Algorithm 3 rewritten to show the actual two-step selection explicitly: task-wise
elites collected into a *set* $\mathcal{S}$ (deduplicated, so $|\mathcal{S}|\le K$),
then filled by ascending survival score until $|\mathcal{S}|=N$. Section 3.3 updated to
match — no longer asserts a fixed "$N-K$", since that count is only correct when no
individual is elite on more than one task.

> *Draft response:* "We thank the reviewer for catching these three inconsistencies.
> All have been corrected: (a) Algorithm 1's mode-switch logic now uses mutually
> exclusive branches, eliminating the possibility of an immediate switch-back; (b)
> Section 3.2.4 now uses sampling notation consistent with Algorithm 2; (c) Algorithm 3
> and Section 3.3 now both describe the selection procedure identically — elites
> collected as a set, remaining slots filled by score until reaching $N$ — rather than
> the previous mismatched 'top N' vs '$N-K$' descriptions."

### R2.3 — Computational fairness unclear; no per-task FE cost reported
**Status: Addressed.**
- Table 2 added (see R1.3). Also fixed a real inefficiency found while building the
  table: `semfo.py` was re-evaluating unchanged survivors every generation
  (`2NK` evaluations/gen instead of the necessary `NK`); fixed via caching, so the
  reported cost reflects the algorithm's actual intrinsic requirement, not an
  avoidable implementation bug. This doesn't change any reported results — same
  optimization trajectory, just fewer redundant function calls.

> *Draft response:* "We have added Table 2, reporting the exact per-generation and
> total function-evaluation cost for all methods on both benchmark settings. SEMFO's
> intrinsic cost is $K\times$ that of the skill-factor baselines (not $2K\times$,
> after removing a redundant re-evaluation we identified while preparing this table),
> which we now state explicitly as an honest accounting of the mechanism's
> multi-task-aware evaluation requirement."

### R2.4 — Only two six-task synthetic sets; no larger/heterogeneous/real-world tasks
**Status: NOT DONE — out of scope for this revision.**
- The existing recombination of the original 2-task MFEA benchmark problems into two
  6-task sets (with a duplicated task under different random seeds) was already present
  before this session and partially speaks to robustness, but does not add new task
  diversity or real-world applicability.
- No new benchmark integration was attempted. Recommend addressing this as a scope
  limitation in the rebuttal text rather than claiming it's resolved.

> *Draft response (honest, scope-limiting):* "We agree that evaluation on larger,
> heterogeneous, or real-world task sets would strengthen the paper, and we view this
> as important future work. Within the scope of this revision we have focused on
> strengthening the rigor of our existing evaluation (ablation study, cost accounting,
> pseudocode corrections); we did not have the opportunity to integrate new benchmark
> suites in this cycle."

### R2.5 — Only CEA/MFEA/MFEA-II baselines, no other EMTO algorithms
**Status: NOT DONE — recommend rebuttal-text justification, not new experiments.**

> *Draft response (honest, scope-limiting):* "Our baseline selection follows the
> precedent set by MFEA-II [3], which we build directly upon and compare against using
> its own published experimental protocol. We agree that comparison against more recent
> EMTO methods would be valuable and leave this to future work, given the scope and
> timeline of this revision."

### R2.6 — No numerical tables/stats/rankings; task-bias experiment isn't automatic discovery
**Status: Partially addressed — one table done, the main-comparison table still open.**
- Task-bias reframing: added to end of Section 4.3: "This mechanism demonstrates
  explicit, user-controllable transfer bias rather than automatic identification of
  beneficial transfer; the latter — e.g., inferring $\epsilon$ from observed task
  correlation — is left to future work."
- **Done:** Figure 5 (Section 4.5, ranking-vs-cost-threshold ablation) replaced
  entirely with a numerical table — final-generation best-individual and
  population-average cost (mean $\pm$ std over 30 runs), one row pair per method per
  task, best per task/metric in bold (`paper_figures/ranking/ranking_table.tex`,
  generated from the existing 30-run CSVs, no new experiments). The accompanying prose
  now cites concrete numbers instead of pointing at a figure: SEMFO-rank 0.5 matches
  or beats every cost-based threshold on 4 of 6 tasks for both metrics, and the
  best cost threshold is inconsistent across tasks ($\tau=0.06$ best on T$_4$,
  $\tau=0.1$ best on T$_5$) — directly supporting the "cost-based requires fragile
  calibration" argument with data rather than a qualitative read of overlapping curves.
- **Still NOT DONE:** the *main* results table (Figure 1 / `general_performance`
  comparison against CEA/MFEA/MFEA-II) is still only shown as curves. Same bounded
  approach would apply — final-generation mean±std per task per method from existing
  CSVs, no new runs. This is the larger and more central of the two "add a table"
  asks and is still open.

> *Draft response:* "We have reframed the task-bias experiment to explicitly state it
> demonstrates controllable, not automatically discovered, transfer bias (Section 4.3).
> We have also replaced Figure 5 with Table~\ref{tab:ranking}, reporting
> final-generation best-individual and population-average cost (mean $\pm$ std over 30
> runs) for every mate-selection threshold strategy on every task, and revised the
> accompanying text to cite these numbers directly rather than describing the curves
> qualitatively."
>
> *(If the main-comparison table is also added before submission, append:)* "We have
> additionally added Table~Y, reporting the same statistics for the main comparison
> against CEA, MFEA, and MFEA-II (Figure 1), addressing the request for numerical
> results alongside convergence curves throughout the paper."

---

## Summary checklist before submission

| # | Item | Status |
|---|---|---|
| R1.1 | Writing rigor / standardize settings | Partial |
| R1.2 | Sharpen novelty claim | Done |
| R1.3 | Report cost/diversity alongside performance | Done |
| R1.4 | Ablation on bidirectional mating | Done |
| R2.1 | Contribution framing | Partial (framing only) |
| R2.2a | Algorithm 1 mode-switch bug | Done |
| R2.2b | argmax vs sampling | Done |
| R2.2c | Algorithm 3 "top N" vs "N-K" | Done |
| R2.3 | Per-task FE cost | Done |
| R2.4 | Larger/real-world task sets | **Not done** — rebuttal text only |
| R2.5 | More EMTO baselines | **Not done** — rebuttal text only |
| R2.6a | Task-bias reframing | Done |
| R2.6b | Ranking-ablation table (replaces Figure 5) | Done |
| R2.6c | Main-comparison numerical table (Figure 1 stats) | **Not done** — still offered, not generated |
