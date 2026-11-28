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

The current main text contains five labeled figure placeholders: teaser,
benchmark construction, MaxAbs dependency view, diagnostic phase costs, and
deployment savings. Their captions specify the intended evidence. They are
not rendered research figures. The existing task-cap and cost/recovery plots
remain in use.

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
