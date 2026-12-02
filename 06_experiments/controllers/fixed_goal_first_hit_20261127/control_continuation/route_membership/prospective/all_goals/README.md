# Does checking the stored route help the agent reach the requested DG landmark?

The sensory check reached **243 of 250 known-reachable start–goal pairs** in DeepMind Lab. Changing the command increased the chance of encountering the requested DG before a rival by **16.86 percentage points** (95% interval 12.42–21.36). The simpler original route controller already steered toward the requested identity. The check added three net arrivals and 4.37 points of ordering advantage, with both paired intervals spanning zero. Seven reachable requests still failed. [Verified native outcomes](native.json.gz)

## What does access to the requested goal add?

The closest executed control uses the same route library, sensory check and action budget. It cycles through internal targets starting at DG0 and uses a goal-independent fallback. Across nominal requests it reproduced the same actions and observations up to the shared stopping time. This tests the value of the external request against a competent fixed behavior. An independently trained policy with no goal input is a distinct comparison.

Of 250 matched noninitial requests, both policies reached 230, only the goal-aware policy reached 13, only the blind policy reached five, and both missed two. The net arrival gain was 3.2 percentage points (paired 95% interval −0.40 to +6.83). The goal-aware policy saved 9.55 decisions per request [1.24, 18.71], counting misses at 256. On the 230 shared successes it saved 3.03 decisions on average. DG4 accounted for six rescues and two losses. At seeds 72512 and 72514 the blind policy reached DG4 in 29 and 120 decisions while the requested route timed out. At 72513 both timed out.

A retrospective test asked whether the agent should ignore requests for particular DGs. For each identity, choose the policy with lower total time including misses on the two earlier source-balanced panels, keeping the goal-aware policy on ties. Both policies had fifteen noninitial trials per identity on each panel. This selected blind for DG12 and DG15. Applying that fixed selection to the separately recorded interior trajectories reached **241/250** in **59.04** decisions, versus **243/250** in **57.08** with goal-aware selection throughout. The calculation reuses the actual chosen policy's complete trajectory from the same start. It tests a choice made at command issuance. A mid-route handoff would need execution from the actual handoff state. The study design was chosen after inspecting the panels. [Development comparison](../../native.json.gz) · [Replication comparison](../../replication.json.gz) · [Interior trajectories](native.json.gz)

## Which change was tested?

The original controller retrieves a sequence of actions witnessed to reach the requested DG in 66,700 reward-free transitions. It prefers routes with fewer distinct rival DGs before the target. The sensory check adds one decision during route following. When the current and stored observations have comparable DG history, and their distance exceeds that to the 32nd nearest stored observation, the controller retrieves a route again. The bank, sensory features, action set and donor are fixed. Across the 250 noninitial requests, 5,430 of 6,518 continuation checks had comparable observations, 1,426 rejected the continuation and 698 changed the next action. Both route rules have a matched blind version that pursues an internal cycle of goals independent of the command. [Sensory check](../../membership.py) · [Original controller](../../../route_context/prospective/README.md)

Each of 16 reset seeds (72500–72515) supplied one interior start after 16 random actions. We restored the same physical and recurrent state before issuing each of 16 commands. Six of 256 requests per controller were initially satisfied. All 250 remaining requests were issued and observed to a positive target winner or the 256-decision deadline. The panel combines 480 new trajectories with 32 verified trajectories from the earlier DG4 test. All 128 new rollout jobs completed. Blind actions and observations agreed on every shared prefix across nominal commands, including the archived DG4 paths. Each uniform control uses one executed random-action path per start, scored separately for each DG. [Protocol](protocol.md) · [DG4 trials](../README.md) · [Uniform control](../../../route_context/prospective/uniform/README.md) · [Verifier](verify.py)

## Arrival, time and command selectivity

Arrival counts the first positive winner of the requested identity. Mean time assigns 256 decisions to each miss. FIRST measures how much more often the requested identity precedes a rival on its own command than on that rival's command at the identical start. The pooled result gives each eligible start–goal pair equal weight after averaging its eligible rivals. The blind and uniform paths give zero order effect because their actions are independent of the command.

| Controller | Arrivals, all | Mean decisions | FIRST, pp | DG4 arrivals | DG4 mean decisions | DG4 FIRST, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sensory check | 243/250 | 57.08 | 16.86 | 13/16 | 126.88 | 34.17 |
| Sensory check, blind | 235/250 | 66.63 | 0.00 | 9/16 | 173.25 | 0.00 |
| Original route | 240/250 | 61.38 | 12.49 | 9/16 | 139.19 | 31.22 |
| Original route, blind | 228/250 | 67.56 | 0.00 | 5/16 | 205.12 | 0.00 |
| Uniform actions | 130/250 | 162.74 | 0.00 | 13/16 | 113.69 | 0.00 |

The sensory check’s absolute arrival rate was 97.2% [95.24, 98.81], with a mean time of 57.08 decisions [50.60, 63.76]. For DG4 it was 81.25% [62.50, 100.00] and 126.88 decisions [84.25, 172.50]. The comparisons below subtract the indicated control from the sensory-check controller. Brackets give descriptive 95% percentile intervals from 10,000 paired resamples of whole reset seeds (random seed 20261203), keeping all commands from a sampled seed together.

| Requests | Control | Arrival difference, pp | Mean time difference, decisions | FIRST difference, pp |
| --- | --- | ---: | ---: | ---: |
| All DGs | Matched blind | 3.20 [−0.40, 6.83] | −9.55 [−18.71, −1.24] | 16.86 [12.42, 21.36] |
| All DGs | Original route | 1.20 [−1.20, 3.66] | −4.30 [−12.52, 2.94] | 4.37 [−2.00, 12.52] |
| All DGs | Uniform actions | 45.20 [37.85, 52.63] | −105.66 [−119.27, −92.24] | 16.86 [12.42, 21.36] |
| DG4 | Matched blind | 25.00 [−6.25, 56.25] | −46.38 [−113.56, 23.25] | 34.17 [17.77, 51.01] |
| DG4 | Original route | 25.00 [0.00, 50.00] | −12.31 [−75.62, 50.82] | 2.95 [−18.27, 24.02] |
| DG4 | Uniform actions | 0.00 [−25.00, 25.00] | 13.19 [−40.19, 70.50] | 34.17 [17.77, 51.01] |

Across goals, the check recovered eight misses of the original route controller and lost five of its hits. On DG4 it recovered five and lost one. DG4 arrived on 13/16 starts under both the check and uniform actions, with two starts unique to each. Changing the command brought DG4 ahead of its rivals under both goal-aware rules. The incremental DG4 ordering change from the sensory check was 2.95 points [−18.27, 24.02]. [Matched trajectories and scores](native.json.gz)

## Which landmarks were controllable?

Each arrival column counts hits out of the eligible starts shown. The last two columns give landmark-specific FIRST in percentage points. The intervals for the sensory check are pointwise across seeds. All 16 landmarks had positive observed order effects, and 13 of the 16 pointwise intervals excluded zero. The intervals included zero for DG8, DG13 and DG14. Each interval describes a single landmark.

| DG | Eligible starts | Check | Check blind | Original | Original blind | Uniform | Check FIRST [95% interval] | Original FIRST |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 15 | 15 | 15 | 15 | 15 | 15 | 12.9 [5.2, 21.9] | 13.8 |
| 1 | 16 | 16 | 16 | 16 | 16 | 7 | 15.9 [8.3, 23.6] | 12.7 |
| 2 | 16 | 16 | 16 | 16 | 16 | 6 | 15.3 [1.8, 27.8] | 3.1 |
| 3 | 16 | 16 | 16 | 16 | 15 | 7 | 18.8 [8.3, 30.2] | 18.6 |
| 4 | 16 | 13 | 9 | 9 | 5 | 13 | 34.2 [17.8, 51.0] | 31.2 |
| 5 | 16 | 16 | 15 | 15 | 14 | 7 | 20.3 [7.7, 33.3] | 10.7 |
| 6 | 16 | 16 | 16 | 16 | 16 | 3 | 13.8 [2.9, 24.4] | 6.9 |
| 7 | 16 | 15 | 15 | 15 | 14 | 4 | 18.8 [8.8, 29.1] | 11.4 |
| 8 | 16 | 15 | 15 | 16 | 15 | 1 | 9.1 [−0.4, 19.1] | 9.8 |
| 9 | 16 | 16 | 16 | 16 | 16 | 15 | 20.5 [9.9, 32.5] | 23.1 |
| 10 | 15 | 13 | 12 | 15 | 13 | 6 | 19.2 [9.6, 27.6] | 18.0 |
| 11 | 14 | 14 | 14 | 14 | 14 | 14 | 16.5 [8.2, 25.1] | 18.9 |
| 12 | 16 | 16 | 14 | 15 | 14 | 4 | 23.5 [14.9, 32.8] | 13.9 |
| 13 | 16 | 16 | 16 | 16 | 16 | 7 | 9.5 [−4.2, 21.9] | 7.4 |
| 14 | 16 | 16 | 16 | 16 | 15 | 10 | 8.0 [−4.0, 20.4] | −0.4 |
| 15 | 14 | 14 | 14 | 14 | 14 | 11 | 12.7 [0.1, 25.2] | 0.5 |

All seven sensory-check misses exhausted the budget. On the four misses involving DG7, DG8 and DG10, the same controller encountered the missed identity under another command from the identical start. DG8 appeared under DG12 after 12 decisions, DG7 under DG5 after 96, and DG10 under DG12 or DG7 after 44 and 24 at its two missed starts. At the three missed DG4 starts (72512–72514), all 16 sensory-check commands missed DG4. Other executed paths witnessed DG4 from each start. The two sensory-check policies together witnessed 249/250 eligible pairs, with DG4 at 72513 the only gap in this panel. The earlier prospective controls and independent witnesses establish reachability for all 250 pairs. [Native first-winner times](native.json.gz) · [Original panel](../../../route_context/prospective/native.json.gz) · [Additional reachability evidence](../../../route_context/prospective/witness/native.json)

## Does identity control specify a physical destination?

The independent atlas labels spatial components at half the activity peak of each DG. Across all eligible requests, the sensory-check paths entered a mapped component of the requested identity on **42/250** trials, compared with 50/250 for matched blind, 47/250 for the original rule, 52/250 for original blind and 58/250 for uniform. For DG4 these counts were **2/16, 3/16, 3/16, 6/16 and 2/16**, respectively. The sensory-check paths crossed unclassified bins on 186/250 requests, including 151 with no observed mapped entry. For DG4 the equivalent counts were 13/16 and 11/16.

Comparing the order of target and rival *physical component* entries over the shared observation window gave +0.18 points across goals on observed entries. Allowing for unclassified poses gave bounds of −52.39 to +53.43 points. For DG4 the corresponding estimate was −4.14 points, bounded by −61.73 and +57.47. These bounds describe missing spatial labels. No command specified an individual component of a multi-field DG. The demonstrated ability is to steer toward a learned winner identity on this frozen checkpoint and map. The cohort and its DG4 outcomes had already been examined before the remaining rival commands were run, so generalization to fresh starts, donors or maps remains open. [Trajectory records and atlas digest](native.json.gz) · [DG4 component examples](../README.md)

The combined archive has SHA-256 `8814a4f3086d66ae14ecc440462ac8cad6deb34f1baf8c6f7f98af199b815c92`. It records hashes of the source releases, exact-start receipts and prior control archives alongside per-command field and outcome scores. The original verified-panel implementation is preserved at repository commit `2dfeb31f`. The maintained version accepts a source override for the authenticated DG4 paths. [Frozen release manifest](release.sha256) · [Full-panel protocol](protocol.md)
