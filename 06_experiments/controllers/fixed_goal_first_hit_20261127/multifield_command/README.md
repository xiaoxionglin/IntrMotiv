# Can the command steer a route to a learned landmark?

**Evidence through November 30, 2026.** On the 12 native starting landmarks with certified paired trajectories, retraining the original action head increased arrival from 407 to 490 of 540 requests. Changing the requested landmark gave no positive average advantage in reaching it before a competing landmark. The remaining four starting landmarks are under recovery. This report treats command-dependent ordering as the primary question and the historical 90% per-goal criterion as a secondary reliability benchmark.

## Matched native interventions

The 100M-frame reward-free C05 checkpoint supplies the same visual representation, CA3 dynamics and starting histories for all three policies. The frozen PPO head is the no-refit baseline. The finite-horizon readout predicts first arrival before a deadline. The stationary readout uses the original decoder and original five-action head to predict discounted first arrival with bounded training targets. All three receive a fixed external DG command and use deterministic action selection.

Sources 0–11 contribute 36 distinct start histories. All 16 identities were requested at each history. Per policy, 36 commands were already satisfied and 540 noninitial commands were executed. There were zero missing or censored outcomes within this subset. The four outstanding starting landmarks account for another 180 noninitial and 12 initial commands per policy, with three histories per starting landmark. All 16 target identities are represented in the available evidence. No untested physical state has an inferred reachability label.

| Frozen policy during evaluation | Requested arrivals by 256 decisions | Matched FIRST difference | Descriptive 95% source-bootstrap interval |
| --- | ---: | ---: | ---: |
| Original PPO | 407/540 (75.4%) | 0.00 pp | [0.00, 0.00] pp |
| Finite-horizon readout | 225/540 (41.7%) | −0.05 pp | [−2.13, 2.04] pp |
| Original head fitted to bounded stationary targets | 490/540 (90.7%) | −2.49 pp | [−5.09, 0.09] pp |

FIRST compares the probability that $g$ appears before $c$ under command $g$ with that probability under command $c$, from the identical physical and recurrent state. Both goals must be absent at issuance. Each policy contributes 7,560 ordered comparisons. The bootstrap resamples the 12 source identities with their histories intact. This describes start variation for a single trained donor and fit. A zero or negative mean can include genuinely different routes. Different commands can also require traversing a common bottleneck. Per-landmark results help distinguish these cases.

| Target DG | Noninitial requests per policy | Hits PPO / finite / stationary | Median decisions on stationary hits | Stationary mean decisions capped at 256, all trials | Stationary FIRST (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 33 | 30 / 33 / 33 | 12 | 24.2 | -0.87 |
| 1 | 33 | 25 / 5 / 31 | 41 | 68.5 | -0.65 |
| 2 | 33 | 28 / 6 / 28 | 51.5 | 99.7 | -6.06 |
| 3 | 33 | 28 / 6 / 31 | 42 | 76.4 | -4.98 |
| 4 | 33 | 4 / 15 / 12 | 71.0 | 195.3 | -5.84 |
| 5 | 33 | 25 / 9 / 33 | 34 | 47.1 | -0.22 |
| 6 | 33 | 27 / 9 / 29 | 23 | 72.6 | -5.63 |
| 7 | 33 | 28 / 8 / 33 | 40 | 53.2 | -5.19 |
| 8 | 33 | 28 / 3 / 32 | 45.0 | 66.7 | +0.43 |
| 9 | 33 | 27 / 30 / 32 | 26.5 | 42.1 | +0.87 |
| 10 | 33 | 16 / 6 / 30 | 37.5 | 87.4 | -3.46 |
| 11 | 33 | 28 / 32 / 33 | 11 | 25.6 | -2.60 |
| 12 | 36 | 27 / 9 / 34 | 38.0 | 67.8 | -2.58 |
| 13 | 36 | 31 / 6 / 34 | 28.5 | 61.3 | -3.57 |
| 14 | 36 | 29 / 13 / 31 | 56 | 109.6 | +2.38 |
| 15 | 36 | 26 / 35 / 34 | 32.5 | 58.7 | -2.18 |

![Requested arrival and matched FIRST for each target DG](figures/partial_sources_0_11/landmark_control.png)

Goal 4 accounts for 21 stationary misses in the available 33 trials. Its full-panel maximum is 24/45. The stationary readout therefore also fails the historical 90%-per-goal criterion, despite averaging above 90% on these starts. The matched ordering result limits the stronger claim of selective navigation. [PPO and finite per-goal times, rates and FIRST](../runtime/partial_native_sources_00_11/results_8963432/main_r1/per_goal.csv) · [Stationary per-goal times, rates and FIRST](../runtime/partial_native_sources_00_11/results_8963432/stationary_projected_r1/per_goal.csv) · [Retrieval and input binding](../runtime/partial_native_sources_00_11/retrieval.json)

A post hoc route-choice check used commands to third identities to establish which orders are physically achievable from each start. Both orders were observed for 3,220/3,780 unordered pairs (85.2%). The remaining 560 had evidence for one order. On the 6,440 directed comparisons with both orders witnessed, mean FIRST was 0.00 pp for PPO, −0.09 pp for the finite readout, and −2.72 pp for the stationary readout. These matched starts admit opposite routes, so inevitability of the ordering cannot explain the weak mean on that subset. [Witness protocol](route_choice_protocol.md) · [All strata and per-goal contrasts](partial_route_choice.json)

## What does a multi-field command specify?

A command for DG identity $g$ rewards the first occurrence of its winner event in any location. With two equally intended fields and the same input command for both, the probability of first arriving in the intended one is at most one half from a matched start. This follows because a single action path has just one first arrival. The guarantee concerns the command's information content even when the agent can localize itself perfectly.

We tested this prediction on GeoMem's seven-site corridor, with the same sensory identity at both endpoints and distinct observations at their approaches. Each seed used the same 4,096 reward-free transitions for all conditions. The five interior starts were paired with both equally likely requested endpoints. The collector and controller use sensory cues and actions. Positions identify outcomes during evaluation. A tabular first-arrival controller learned from exploration chose the next action in all conditions.

| Command supplied | First arrival at either end | Intended end reached first | Left-first probability under left vs right intention | Mean decisions |
| --- | ---: | ---: | ---: | ---: |
| Shared endpoint identity | 10/10 | 5/10 | 0.00 difference | 1.8 |
| Correct adjoining sensory cue | 10/10 | 10/10 | +1.00 difference | 3.0 |
| Independent adjoining cue | 20/20 | 10/20 | 0.00 difference | 3.0 |
| Swapped adjoining cues | 10/10 | 0/10 | −1.00 difference | 3.0 |

All three exploration seeds gave the same results. One informative binary distinction suffices on this task. The two goal fields are recognizable by their preceding sensory observation. Native visual fields can have more than one approach and a less stable relation to context. [Derivation and fixed simulation design](predictions.md) · [All trials and replay hashes](results.json)

## Where do native winner events occur?

Fourteen of sixteen identities have multiple separated components on the independent frozen activity maps at half peak. Activity components describe spatially averaged activation. Winner events are measured from the online DG state on each executed path. Of 490 stationary own-command arrivals, only **13** fell inside any mapped half-peak component of the requested unit. **333** fell in sampled bins outside all its components and **144** in bins unvisited by the reference panel. PPO counts were 22, 252 and 133. Finite-horizon counts were 14, 166 and 45. Consequently, a winner alone gives weak evidence for reaching a specific mapped physical field. Off-footprint winners need explicit accounting before attributing this mismatch to multi-field action conflicts. [Per-command and incidental physical component counts](../runtime/partial_native_sources_00_11/results_8963432/stationary_projected_r1/components.csv) · [Independent field maps and occupancy](../fields_reuse/README.md)

We also tested a minimal richer native interface. An external request specifies a particular component, and a lookup chooses an existing DG command using the fraction of its activity mass in that component on the independent atlas. The lookup is frozen before scoring the main component trajectories. It grants a physical map during construction. All 16 low-level options were already executed from each matched start, so their saved paths give the exact outcomes of this one-option interface, with the original option stopping rule. Nineteen of the 64 assignments select a different command. No action sequences are spliced. [Prespecified rule and uncertainty bounds](native_cue_protocol.md) · [Frozen lookup](native_lookup.json)

For the 14 multi-component goals, the stationary direct command first reached the specified mapped component in 12 of 2,082 balanced-within-goal intentions. The atlas-assisted command did so in 13. Both share unresolved locations. Averaging each goal equally and assigning unknowns consistently gives identification intervals of 0.45–8.05% and 0.48–11.39%, respectively. These intervals concern first winner **inside** the intended component and one stopped option. They do not score all physical crossings of that location. The paired rows and denominators are available for all goals, including the two single-component cases. [Stationary component test](partial_stationary_projected_r1.json) · [PPO and finite-horizon component tests](partial_main_r1.json)

A retrospective check gave an outcome-informed selector the choice of any of the 16 stationary options for each exact start and intention. Across **all** 16 goals it could confirm 60 of 2,151 intentions. Even a favorable joint assignment of unresolved locations allows at most 795/2,151 (37.0%). This upper bound applies to the available single-option paths and the first-winner-in-component criterion. It leaves open action sequences produced by a new policy or a sequence of options. [Oracle bounds and option multiplicities](oracle_stationary_projected_r1_partial/summary.json)

## Readout alternatives and remaining evidence

Subtracting the across-goal mean action value is one way to suppress actions preferred for many goals. On the three saved projected-grid networks this preserved 240/240 arrivals in every seed but decreased FIRST in all three (0.757 to 0.749, 0.748 to 0.740, 0.739 to 0.731). There is no local ordering benefit to justify a native rerun for that rule. [Prediction](centered_action_prediction.md) · [Fixed-weight evidence](centered_action_results.json)

A second local test fitted the same action head to the signed encounter order along factual exploration paths. For a balanced set of target–competitor pairs, mean signed own-command order equals the matched FIRST contrast. Predicting that score under exploration, however, changes the future policy when used greedily. With three matched seeds, reached pairs fell to 228, 226 and 224 of 240 and mean FIRST fell to 0.655, 0.639 and 0.633, respectively. Training used about 5.1M certified labels versus 9.6M in the stationary comparison because the endpoint of a finite observation window is required. The saved readouts reproduce the trials. These results do not support advancing this particular surrogate to native testing. [Derivation and prospective decision](../factual_order/design.md) · [Matched grid results](../factual_order/grid_r1/results.json)

Original source group 12–15 aborted inside native environment setup after 4h08m. Recovery preserves every completed result and runs these four source identities in separate Slurm processes. Certified trial streams are then combined for the same stationary comparison. The operational cost includes repeated discovery, with unchanged scientific starts, actions, deadlines and weights. [Failed job evidence](../runtime/evaluation_sources_03_failure.json) · [Recovery jobs](../runtime/original_source_recovery/submission.json) · [Dependent merge and stationary evaluation](../runtime/virtual_source_recovery/submit_receipt.json) · [Full analysis and retrieval](../runtime/recovered_full_analysis/README.md)
