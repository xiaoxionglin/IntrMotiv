# Teaching the original actor to follow a reward-free planner

Retraining the original decoder and five-action head to imitate the planner produced selective choices over two decisions on held-out DMLab replay. It keeps the inference architecture unchanged. The learned lookup still gives stronger steering on this comparison. Retraining only the five-action output layer produced essentially zero command effect. [Prospective theory and protocol](design.md)

## Controlled grid

The teacher learned action consequences from the original 4,096 reward-free GeoMem transitions per seed. The student saw CA3 history and a goal. Training supplied the teacher's preferred action for each initially absent goal in the training states. Both student variants used the same initial tensors as the earlier grid experiment, same row permutations and same 16-epoch budget. Each freshly reset trial updated the student's recurrent inputs as it moved.

| Controller | Requested goals reached, out of 240 per seed | Mean decisions, misses at 16 | Effect of changing the command on encounter order |
| --- | ---: | ---: | ---: |
| Previous neural first-arrival fit | 240 in all three seeds | 3.04–3.23 | +73.93 to +75.65 pp |
| Learned transition table with planning | 240 in all three seeds | 2.67 | +76.19 pp |
| Imitation by updating the final layer | 24, 37, 44 | 13.60–14.57 | 0.00 to +0.65 pp |
| Imitation by updating decoder and final layer | 240 in all three seeds | 2.67 | +76.19 pp |

All 720 executed full-decoder grid trials followed a shortest route. The prior neural fit used a different loss and optimization schedule. The two student fits isolate which original layers could change under a common budget. [Grid trials summarized by landmark](fit/grid.json) · [Teacher and previous controller](../action_model_grid/README.md)

## Native randomized replay

Both students started with the same trained C05 decoder and action head. The native planning table supplied action labels on the same 13,318 randomized training decisions used to fit that table. The held-out split contains 6,718 randomized first decisions from 37 other episodes, with 104,358 initially absent goal requests. The second choice was recomputed from the genuine successor core. We reused the two-decision intervention estimator, terminal handling, and episode bootstrap for all controllers. This is a comparison on previously examined episodes from one donor and one map.

| Controller | Agreement with teacher on an eligible request | Both teacher actions reproduced when two commands require different choices | Target first by decision two, own vs rival command | Difference, pp (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Frozen planning table | 100% | 100% | 8.04% vs 4.60% | +3.44 [2.56, 4.30] |
| Student updating the final layer | 53.44% | 0.04% | 5.13% vs 5.13% | −0.002 [−0.008, +0.002] |
| Student updating decoder and final layer | 61.17% | 25.32% | 6.00% vs 4.82% | +1.18 [0.40, 2.08] |

For the full decoder student the paired effect difference from the teacher was −2.26 pp [−3.33, −1.22]. Holding the student's first target action fixed, commanding the target again versus the competitor on the second decision gave +0.76 pp [0.09, 1.47]. Thirteen of 16 landmark-specific two-decision differences were positive. The point estimates for DG 1, 11 and 15 were −0.27, −0.08 and −0.45 pp. Per-goal effects have limited two-action overlap and are reported with their uncertainty. The direct one-step comparison under the original decoder and head gave +0.46 pp [0.31, 0.61] for planner imitation, versus +0.12 pp [0.02, 0.21] when trained on observed immediate hits with the same optimization budget. These latter intervals describe each estimate individually. [All effects, agreement, uncertainty and input hashes](fit/native.json) · [Original immediate-hit comparator](../original_head/fit/report.json)

The output-layer student often agreed with the teacher on the common action while almost never reproducing both actions at a genuine command choice. The decoder student recovered part of that distinction. Its result supports a training-only modification for short-range DG steering. Sustained navigation to every reachable landmark and steering to a particular physical field remain open. The decoder student is frozen for a separate matched-start comparison with the existing table and blind control.

We also solved directly for the five-action layer that best fits the teacher's one-hot actions by least squares, keeping the decoder fixed. On the three GeoMem seeds this improved the output-only result to 47, 50 and 48 of 240 goals reached. On held-out native replay its two-decision command effect was −0.00034 pp [−0.00135, +0.00065]. The 645 fitted parameters preserved all 206,897 training action choices of the high-precision solution after conversion to the original actor. For this loss and donor, a more accurate fit of the output layer yields essentially zero native steering. Other objectives on the same features remain possible. [Projection derivation](linear_projection/design.md) · [Native estimates and paired comparisons](linear_projection/fit/native.json)

A second estimator uses all 33,300 decision origins in the same 37 held-out episodes. It reconstructs the original donor's action probabilities at the factual input and incorporates the collector's uniform exploration probability. The estimated two-decision effect was +1.05 pp [0.56, 1.59] for the decoder student and +3.21 pp [2.54, 3.96] for the table. The blind controller scored zero. This reuses the episodes above and improves action coverage. It provides a cross-check within this donor. [Behavior-policy reconstruction and estimates](../behavior_propensity/README.md)

The full native evaluation now has a student-specific decision rule. A positive qualified student pilot opens 1,504 additional closed-loop commands on historical and fresh starts. The analysis reuses the 32 pilot commands and identifies fresh histories drawn from episodes wholly absent from that pilot. Each landmark receives a matched steering estimate, arrival-time bounds including missing requests, and an independent mapped-field assessment. [Native pilot](native/protocol.md) · [Full protocol and submission status](full/protocol.md) · [Prepared release](full/freeze.json)

## Reproduction

Run from the repository root with the project Python environment and the Sample Factory source checkout on the import path. Use a new output directory. Run the grid stage before the native stage. The latter requires the certified replay, its donor snapshot and the exact runtime arithmetic files referenced in the result. The directory contains final state dictionaries for both C05 students. [Training, real grid execution and replay evaluation](fit.py)
