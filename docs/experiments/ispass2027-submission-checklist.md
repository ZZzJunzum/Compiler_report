# ISPASS 2027 submission checklist

Audit started 2026-11-24. The project submits as a performance analysis study. The [official CFP](https://ispass.org/2027/cfp/) gives December 11 for abstract registration and December 18 for the paper, both AoE. The [submission rules](https://ispass.org/2027/submission/) limit all non-reference content to nine pages.

| Priority | Item | Evidence at audit | Acceptance check |
|---|---|---|---|
| Required | Motivation and contribution | The draft starts with an affine chain and focuses on early prototypes. | Lead with an application request, the value and cost of measurements, controlled single-fusion intervention, and a concrete conclusion for using native XLA. |
| Required | Independent complete-model workloads | Full BERT-Tiny and ResNet-18, with two other model families as block-only task-cap holdouts. | Add full pretrained SqueezeNet 1.1 and MobileNetV2 on a public image source. Preserve prediction, compare all exact schedules, and archive input, site and checkpoint provenance. |
| Required | Monitoring relevance and costs | Existing timers wait for device outputs. No host consumer, sampling cadence, or controlled input shift. | Verify that activation summaries respond to a paired low-light input intervention. Measure device-ready and sampled host-consumer paths, request p50/p95, sampled-request p95, and cost relative to prediction alone. |
| Required | Mechanism and transfer | Two Linux CPUs and RTX 5090 already have 11 matched conditions and usable Nsight traces. | Replay new workloads on both CPUs and one allocated company GPU when available. Retain HLO and planned bytes, compare effects within each device and carry forward graph-level traces. |
| Conditional | Method headroom | Frozen task cap failed on both CPUs. Retrospective cap opportunity about 0.9% in the original four-core panel. | Compare fixed exact schedules and their build-plus-call costs on the new full workloads. Treat the observed winner as an optimistic headroom diagnostic, and use fresh fixtures for any later selection test. Retain the earlier 5% improvement and no resolved losses gate for a method claim. |
| Required | Related work and reproducibility | Literature notes and earlier offline replay exist. New matched runs reside in separate sessions. | Cite overlapping profiler and activation monitoring precedents in the paper. Provide one repeatable runner, exact manifests, machine-readable summaries and permission-safe ways to fetch inputs. Verify replay from a fresh output directory. |
| Required | Submission draft and artifact audit | Six-page IEEE anonymous draft exists. | Confirm numbered pages, anonymous sources and artifact instructions, full author lists in references, correct AI-use disclosure, matching results, and rendered PDF. Keep internal host paths out of the paper. |

## New monitoring protocol specified before timing

ISPASS-MON-01 uses the Imagenette 160px validation split. Select eight images per class with pseudorandom seed 24011 over sorted members. Use the first two per class for clean baseline calibration and the other six per class for paired clean and synthetic low-light replay. Apply 55% brightness before the official weight transform. Record original image dataset and model weight digests. Each monitoring point reports an int32 count of strictly positive channels per spatial location. A host consumer sums each map and divides by the number of elements in the source tensor to obtain one active fraction per site. Diagnose the paired telemetry response on held-out images against a threshold equal to the 95th percentile of the calibration clean scores. This is one controlled camera-input fault and has no deployment accuracy claim.

Compare prediction only (V0), separate reductions (S), joint variadic reductions per compatible shape (J), and groups of two per compatible shape (G). Preserve site order and verify all returned maps against the backend diagnostic activations. Compare model logits against torchvision references. Use the same request order, parameter layout and input residency across candidate schedules. Publish model site selection and the number of compatible groups.

The pilot checks four inputs and is excluded from the paper. Formal measurements use three fresh processes, 16 warmups per lane, and 160 timed requests per lane. Measure synchronized device-ready latency for V0, S, J, G and three J aliases. Then replay the same 160-input order for V0, S, J and G with a host consumer on every request, or every tenth request. On sampled-policy unsampled requests, call V0. Host consumption materializes only count maps and includes the reduction to per-site active fractions. Record all timings, p50/p95, separate sampled-request p95, compile cost and allocation reports. Report the median over process-level results. For build-plus-call comparisons, charge each executable required by the policy and report request counts 100, 1,000 and 10,000. A new selector requires evidence on held-out scenarios and the prior gate. Mark any weaker tail repeatability due to small conditional sample sizes.

## Compact-output follow-up

ISPASS-MON-02 retains the original panel and adds a separate run for a narrower output interface. The compact variant returns one int32 total per site. For the specified host score, the total must exactly match the integer sum of the corresponding location map. Prediction and raw maps are still validated on the map variants. The compact variant can compete wherever the host only uses active fractions. Code needing location maps uses the map interface. The follow-up adds per-process compact samples alongside all fixed schedules, records the same cadence and compilation budgets, and includes the complete fresh CPU runs on both servers.

School inputs and company inputs were independently exported from the same archive and publicly pinned weights. Each reference is generated by torchvision on the export machine. The bytes of the actual inference arrays and weights were identical even though the torchvision reference logits were generated with different CPU environments.

## Submission gates

- Reconcile every table and narrative measurement with the summary and original timing records.
- Audit the exported PDF and replay package for names, repository links, host paths, exact header and page numbering, reference author lists, and the generative AI disclosure.
- Register the abstract by December 11 AoE. Confirm the final author list, conflicts, and in-person presenter before uploading the full paper by December 18 AoE.

## Latest verification

- Complete. Intro and abstract now lead with a concrete monitoring request and the scoped XLA intervention.
- Complete. SqueezeNet 1.1 and MobileNetV2 coverage, paired dimming, latency distributions, host sampling, exact outputs and compact alternatives. Both Linux CPU cohorts completed.
- Complete for current claims. Original matched GPU measurements and traces are in the manuscript. Running the expanded image monitor on CUDA awaits a shared GPU slot.
- Executed. Compilation and request costs were measured for all fixed alternatives. The always-observed CPU scenarios stayed below the improvement required to promote an automatic selection method.
- Complete. Replay code regenerates fixtures from public sources. An anonymized timing bundle can independently reconstruct the CPU result tables.
- Remaining for submission. Final author and conflict verification, a last coauthor read, abstract registration, and paper upload. The paper has numbered IEEE pages and a disclosure of substantial AI use.
