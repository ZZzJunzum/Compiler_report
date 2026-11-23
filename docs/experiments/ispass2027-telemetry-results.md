# Inference monitoring results

ISPASS-MON-01 measured full SqueezeNet 1.1 and MobileNetV2 on an AMD Threadripper PRO 9975WX. ISPASS-MON-02 compared the same map schedules with a compact exact total per site. The compact path implements the same active fractions as the host monitor when it consumes full maps. Both use the [frozen monitoring protocol](ispass2027-submission-checklist.md) and the [replay instructions](ispass2027-telemetry-replay.md). We used JAX and jaxlib 0.9.0.1 with resident inputs, 16 warmups per lane, 160 timed requests per lane and three fresh processes per model. A 10% cadence leaves 16 observed requests per process. Conditional tails at this rate have limited sample support. These are serial synchronous requests without arrival queues, networking, image preprocessing, or batching.

The independent validation images form 60 clean and dimmed pairs. Dimming raises the mean absolute deviation from the calibration medians for 48 of 60 SqueezeNet inputs and 45 of 60 MobileNetV2 inputs. The fixed threshold flags 5 dimmed and 1 clean SqueezeNet inputs, and 3 dimmed and 2 clean MobileNetV2 inputs. The AUROC values are 0.735 and 0.594. This direct perturbation measures the response of selected layer statistics to brightness. One perturbation and 60 pairs give limited evidence for detection.

| Model | Map payload | Compact payload | Initial AMD p95 overhead with maps every request | Initial AMD p95 overhead with maps every tenth request |
|---|---:|---:|---:|---:|
| SqueezeNet 1.1 | 51,104 B | 32 B | +5.90% | +1.38% |
| MobileNetV2 | 13,328 B | 32 B | +0.32% | −0.20% |

Payload counts include one int32 value per map location or site. Logits stay resident. On AMD all 160 requests in each fresh process passed the torchvision logits comparison and all variants matched the exact count reference. In the compact session, the compiler emitted eight full-tensor reductions in each compact executable. The joint map variant emitted two variadic reductions over the channel axis. The SqueezeNet compact variant reduced planned temporary allocation from 9,549,408 to 8,847,872 bytes. For MobileNetV2, planned temporary allocation stayed within 1,280 bytes of the joint map variant. This is compiler allocation information. Application payload refers only to the bytes returned for telemetry.

AMD's initial map-only results and its later compact cohort are reported separately. Between cohorts, the p95 of prediction-only MobileNetV2 changed from 30.78 to 41.13 ms on the same machine. We use within-cohort, paired comparisons and show same-executable alias floors. These runs share physical hosts with other workloads. The more stable SqueezeNet p95 result for joint maps delivered on every request was +5.90% in the first cohort and +8.64% in the compact cohort. Sampling every tenth request gave +1.38% and +0.96%, respectively. The compact SqueezeNet variant cost 1.005 times joint at 1,000 always-observed requests including one build. Within the AMD compact cohort, no measured alternative saved 5% at 1,000 requests on either model.

| Host | CPU affinity | Raw session |
|---|---|---|
| School AMD | Cores 20–23 | `/mnt/ssd/fangerqi/compiler_report/reproduction/ispass-20261124-telemetry-school` |
| School AMD | Cores 20–23 | `/mnt/ssd/fangerqi/compiler_report/reproduction/ispass-20261124-compact-school` |
| Company Intel | Cores 24–27 | `/mnt/data2/fangerqi/compiler_report/reproduction/ispass-20261124-compact-company-cpu` |

School fixtures use PyTorch 2.9.1+cpu, torchvision 0.24.1+cpu, Pillow 13.0.0 and NumPy 2.3.5. The company's reference logits come from PyTorch 2.7.1 and torchvision 0.22.1 in CPU mode. The actual image and model arrays match the school arrays byte for byte. Both timed hosts use JAX/JAXLIB 0.9.0.1.

A replay of the AMD raw records from the anonymous archive regenerated both reference summaries. All input orders contained 120 distinct held-out variants, with 40 repeats per sequence. Before timing in each process we validated all 160 inputs, including clean and dimmed calibration inputs. The original AMD p95 changes and the compact follow-up preserve their independent sample sets. Neither the map-only nor the compact cohort checks sensitivity to other types of input shifts or queueing delays.

The Intel replay completed all six processes with zero count mismatches and no prediction validation failures. It reproduced the dimming score ranks and counts above the threshold. The observations on shared hosts support within-device comparisons. Intel SqueezeNet's overhead for always delivering joint maps was +9.80% at p95 using the median paired percentage. Sampling one in ten gave mixed signs across its three processes. Intel MobileNetV2 has a 5.48 ms p95 floor on the device-ready joint alias lanes, so small changes in its host-side tails remain descriptive. On the always-observed host path, the best retrospective 1,000-request ratios across the two CPUs were 0.973 for SqueezeNet and 0.989 for MobileNetV2. The individual schedules did not reach the 5% gate. This comparison uses observed candidates and includes compilation.

[AMD map-only results](../../results/ispass2027/telemetry/school-cpu.json) · [AMD compact results](../../results/ispass2027/telemetry/school-compact.json) · [Intel compact results](../../results/ispass2027/telemetry/company-cpu.json)

The new CUDA replay is awaiting one shared company GPU slot. The manuscript uses the completed BERT and synthetic RTX 5090 traces for its cross-backend claims.
