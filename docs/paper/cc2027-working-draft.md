# CC working draft organization

The working document is paper/FusionScope-CC2027.tex. It contains the main text,
references and appendix in one acmart document. Generated table row files
preserve the result provenance and are read by that document. There is one
current PDF, output/pdf/FusionScope-CC2027.pdf.

The normal research-paper structure is retained for the introduction, method,
benchmark construction and related work. Within an experimental-analysis
paragraph, state the finding, support it with the measurements that matter,
and explain its implication. Detailed matrices and protocols appear in
numbered appendix sections with explicit references from the main text.

The current main text contains two rendered evidence figures: the teaser
and benchmark construction. The task-cap and cost/recovery plots are in the appendix; the main text
retains their quantitative tables. Public effects, coverage and all-budget
results come from the replayed NPBench archives, through cc2027_public_rows.py.
Full diagnostic phase timings move to the appendix to avoid duplicating the
main full-workflow summary and accumulating floats after the conclusion.

The integrated document is a working draft. The venue-facing submission
package must be checked against the conference's then-current page and
supplementary-material rules before submission; producing this combined file
does not imply that an appended PDF is the venue's submission format.

New evidence:
- CC-PART-14: four complete CPU cohorts extend the classifier layout change
  to logits-only ShuffleNetV2 and EfficientNet-B0. The former resolves positive
  gains on both hosts; the latter does not resolve a benefit on either host.
- CC-PART-15: sign-threshold and process-omission checks reuse the eight frozen
  cohorts. They are explicitly descriptive reanalysis, not added experiments.
- CC-PART-16: 16 public S-preset workloads, including six no-target algorithms
  and two host-specific GoFast audit rejections. All counts include these
  outcomes; no numerical entry substitutes for a missing applicable run.
- CC-PART-17: four M-preset Intel cohorts (17 scoped caps), with all four
  native/differential three-build ties preserved. AMD remains unverified.
- CC-PART-18: 48 Intel native builds. GoFast varies in 8/9 local comparisons;
  Jacobi-2D, softmax and covariance are stable in all 27 comparisons.
- CC-PART-19: all 37 remaining native-JAX S entries inventoried on Intel.
  36 validate, 11 expose candidates, 25 have no target and ADI fails reference
  validation. Ten full diagnosis sweeps are now complete, and Stockham FFT is rejected by
  the native-repeat audit. Three new cohorts resolve effects; seven do not.

Layout notes: reduced main-table widths to keep evidence near its discussion;
complete allocation and budget/cost tables remain in the appendix. Automatic
last-page balancing is disabled because the appended float queue caused an
overfull final text box. The main and appendix retain the same acmart class.

Public evidence totals for this iteration: 28 complete S-preset host/workload
sweeps with 71 scoped candidates, plus four Intel M sweeps with 17 candidates.
The timing processes total 160. These are measurements of the public workloads,
not 160 workloads. The complete Intel census spans 53 algorithms/presets at S;
its four M configurations add sizes rather than algorithms.

- CC-PART-20: a fixed 20-input Intel transfer panel (10 natural/dimmed pairs)
  adds 15 fresh processes. Both ShuffleNet interfaces pass on all variants;
  EfficientNet only resolves gains on five. The lifetime table reports a
  same-source rebuild control and is explicitly component accounting.

Latest content update: ten main-text pages, with references and an unrestricted
appendix following. Exact page totals are recorded after final rendering. The teaser and benchmark construction diagrams now replace both placeholders. The task
curve is now in the appendix beside its complete protocol. All 60 distinct
input/interface results fit in one paired-input appendix table, with full
raw timing, native latency and rebuild controls in the replay archive.

Figure completion: paper/cc_figures/teaser.py reads five-process localization
and source-rewrite results directly; its bars start at zero and whiskers show
the complete process range. Benchmark.py reports workload/configuration counts
without treating host/process repeats as new workloads. Both render as PDF
and PNG using the supplied figure style and have been visually checked.

## Integrated evidence update, 2026-11-29

- Added the completed 12-case paired patched-release experiment (120 timing
  processes, 24 audits); full version contrasts appear in the appendix.
- Added the separate parameter-order compiler variant: 60 native builds,
  followed by one GoFast audit and five timing processes. Stockham's remaining
  exact LLVM differences stay rejected; no universal fix is claimed.
- Connected previously generated full ranking-replication and independent
  confirmation tables to the appendix. Added the 24 one-core controls,
  all nine process contrasts for each interaction cohort, and complete
  process-wise native rebuild counts.
- Added a claim-to-evidence index and direct references from the main text.
  Appendix sections flush their own table queue before the next section,
  preventing unrelated tables from collecting at the end of the document.
- CC-PART-23 dynamic-scalar code and protocol are prepared, but this manuscript
  update does not treat that planned panel as completed evidence.

Verified rendering at this checkpoint: 29 pages = 10 main + 1 references +
18 appendix. The appendix is deliberately unrestricted; full-width tables
remain within their own sections. Main text and appendix use the same class
and typography. The main-only PDF is an extraction from the unified source,
not a separately maintained manuscript.

## Figure layout revision, 2026-11-29

Figure 1 now uses a single-column, vertically stacked design in the first
page's right column. The task-cap table in the main text is replaced by a
two-panel curve (MaxAbs window and large Moments); it shows all five paired
process differences as range whiskers and retains native identity points.
The original six-workload, two-host cap matrix remains in the appendix,
including above-native identity controls and code/resolution markers.
No timing or numerical result changes in this layout revision.

Revised export: 10 main pages + 1 references + 19 appendix pages.

Figure 1 layout correction: the two panels are side by side within one
column, with independent vertical axes; titles and callouts were shortened
for legibility. Data and five-process whiskers are unchanged.

Figure 3 layout correction, 2026-11-29: the MaxAbs and large Moments
panels now sit side by side within one column, retaining independent y axes,
all original observations and five-process range whiskers. Both PDF exports
were rebuilt and verified; main text remains ten pages.
