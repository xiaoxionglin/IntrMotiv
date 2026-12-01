# Why DG4 can win earlier and arrive less often

Changing only the DG4 column to the frozen one-step action choices increased arrivals on **120 independent native DMLab starts** from 37/120 under the original planner and 38/120 under blind to **58/120**. Compared with blind, that was a gain of **16.67 percentage points** (95% paired start interval **5.83 to 27.50**). The new DG4 command also increased requested-before-rival order to **+21.07 points [14.76, 27.38]**, against +6.13 for the original planner. The same change increased arrivals from 20 to 31 on the 60 starts that exposed the original problem.

The repair keeps the existing sensory representation, CA3 trace and five-action table. For DG4 it picks the action with the highest estimated probability of a DG4 win on the next decision and re-evaluates after each observation. For the other 15 requests it uses the original multi-step action. The table still has 4,624 entries. This changes 235 stored actions, all in the DG4 column, and adds zero inference parameters. The choice of horizon for DG4 was informed by earlier runs. [Tested policy table](dg4_one_step_policy.npz) · [Regenerate and inspect the change](apply_table.py)

## How fewer arrivals produced a better order

On the original 60 noninitial starts, the frozen planner reached DG4 on 20 and the goal-blind controller on 25. Nine starts succeeded under both, 11 under the planner alone, 16 under blind alone, and 24 under neither. Thus changing controllers lost five arrivals on balance. The two-sided exact paired test on the 27 discordant starts gives $p=0.44$, so the five-arrival deficit alone gives limited evidence about the population difference.

| Same start, same requested DG4 | Number of starts | Rivals beaten on planner paths | Rivals beaten on blind paths |
| --- | ---: | ---: | ---: |
| Both reached DG4 | 9 | 97 | 58 |
| Only planner reached DG4 | 11 | 112 | 0 |
| Only blind reached DG4 | 16 | 0 | 120 |
| Neither reached DG4 | 24 | 0 | 0 |
| Total | 60 | 209 | 178 |

There were 14 initially absent rivals for each requested DG4. Conditional on DG4 arriving, it beat 209/280 rivals (74.6%) under the planner and 178/350 (50.9%) under blind. The ordering average therefore credits the planner’s successful routes more heavily even though there were fewer of them. The planner gained 39 order comparisons on shared successes and lost eight across the starts where only one controller succeeded. That left it 31/840 comparisons ahead of blind. When the planner was asked for the rival instead, DG4 won only 137 comparisons, another 41 below blind. Those two effects add to the published +72/840, or **+8.57 percentage points**. At 64 decisions the planner led blind 12–9 in DG4 arrivals; at 256 it trailed 20–25. The median time among successes was 43 decisions for the planner and 95 for blind, conditional on different successful starts. Even the realized discounted first-arrival return at the training discount of 0.99 was slightly lower for the planner (0.185 versus 0.200). The discount by itself does not account for the empirical shortfall. [Reproducible matched counts and deadlines](diagnosis.json)

At an equal number of decisions from the same start, the planner encountered 5.2 distinct DG winners on average, compared with 7.6 for blind. On the 24 starts where neither found DG4, each controller ran all 256 decisions. The planner encountered 5.0 distinct winners there versus 8.1 for blind, and covered 6.81 versus 12.02 horizontal world units per decision, excluding relocations above 250 units. Across matched prefixes, left strafes accounted for 41.4% of planner decisions and 1.1% of blind decisions. On the 24 shared misses the corresponding fractions were 45.3% and 0.9%. In the frozen five-action set, actions 0–4 are forward, strafe left, strafe right, turn left while moving forward, and turn right while moving forward. The native source was `sf_working_directories/IntrMotiv/dmlab/dmlab_gym.py` (SHA-256 `f0fda69d579dd8d4dd799dd4f1dd032509d66716157b3c1454f1fc2030600dd4`). On all 60 starts its actions diverged from blind before their common prefix ended. The planner concentrated visits along narrower routes. On some starts those routes reached DG4 ahead of many rivals. On others a broader search happened to find DG4 after passing several rivals. [Duration-matched trajectories and independently mapped field entries](route_old.json)

On those same 60 trials, 18/20 planner DG4 arrivals and 17/25 blind arrivals occurred on paths with no observed entry into a mapped DG4 field. The narrower-route result describes control of the visual DG4 winner. Sparse physical atlas coverage limits conclusions about reaching a particular place.

## What the action model learned

Only 14 of 13,293 randomized training decisions starting outside DG4 entered it on the next step. Four of 6,705 held-out randomized decisions did so. In the archived 32-start panel, changing only the requested-DG4 policy to the one-step choices increased arrivals from 9 to 15 and the hybrid ordering effect from +4.91 to +23.88 points. Using the already-trained decoder for DG4 reached 17 of 32 with +6.03 points of steering. Each comparison uses the original planner paths for all rival commands. These older paths informed the choice of prospective tests. [Training and held-out event counts](replay_support.json) · [Earlier matched-path comparison](archived.json)

Only ten of the 235 entries that change between the planner and the immediate-hit DG4 column have a strict estimated advantage in next-step hits. In the remaining 225, ties are resolved by selecting the lowest-index action. Among the 13,293 eligible randomized training decisions, 7,659 visited a state where this tie rule would change the motor action. In every one of those visits, all five fitted immediate-hit probabilities were zero. A shorter backup horizon therefore changes both how the policy uses observed action effects and how it moves where no action was observed to produce DG4 immediately. [Verified partition of action-table changes](ties.json)

In a small simulated fork, an accurate model of the full state chose the direct action. Merging a promising corridor with a dead end made the planner choose the dead end from the ambiguous fork. The planner reached the target on 20% of starts and beat the rival on 20%. Blind reached it on 35% and beat the rival on none. Changing one action at the fork gave 44% on both endpoints, matching the full-state policy. This is a constructive example of an error in planning from compressed state. It does not identify a particular physical alias as the cause in DMLab. [Executable simulation](toy.py) · [Prospective native design](protocol.md) · [Tie-breaking comparison](tie_protocol.md)

The clamped fork and the archived panel motivated a prospective comparison of changes of different sizes. The one-entry edit changes a turn-left-plus-forward action to a left strafe when the DG is silent and the retained trace winner is DG0. The strict and tie-only edits partition the full one-step column. All three are computed from the same frozen reward-free replay. The decoder alternative reuses the previously distilled weights. Its stronger performance on the development starts informed inclusion.

## Replaying the original failure

Each candidate was run from the exact 60 diagnostic starts. The old planner and blind paths were reused. The order comparison changes the DG4 request and keeps all 14 original rival-command paths for each start. The 16 blind-only starts are the ones where the original planner missed and blind reached DG4.

| DG4 action rule | Arrivals / 60 | Gained / lost vs original planner | Original blind-only starts recovered / 16 | DG4 command effect |
| --- | ---: | ---: | ---: | ---: |
| Original planner | 20 | — | 0 | +8.57 pp |
| Blind | 25 | 16 / 11 | 16 | 0.00 pp |
| One changed entry | 17 | 6 / 9 | 3 | +5.60 pp |
| Ten strict-gain entries | 19 | 8 / 9 | 4 | +7.86 pp |
| 225 changed tie decisions | 24 | 15 / 11 | 7 | +16.90 pp |
| Full one-step DG4 column | 31 | 19 / 8 | 6 | +24.88 pp |
| Existing distilled decoder for DG4 | 40 | 26 / 6 | 9 | +7.38 pp |

The full one-step column recovered 13 starts on which both original policies missed. It also lost eight old planner successes. The decoder recovered 17 joint misses and lost six planner successes. These direct counterfactuals quantify how the policies redistribute successes across starts. A single supervised action change based on one exploratory hit was insufficient. [Original-start recoveries and restricted mean time](revisit_results.json)

## Independent native test

All 120 assigned starts were discovered on distinct seed streams. Each started outside DG4, with eight starts from each of the other 15 DG identities. The old and repaired policies began from the same recurrent state and physical pose and had 256 decisions. An alternate command reached DG4 on 104 starts. On the other 16, an actual DG4 command provided the reachability witness. No request or target–rival order remained censored. Each missed request counts as 256 decisions in the means.

| DG4 action rule | Arrivals / 120 | Mean decisions | DG4 command effect in points (95% interval) |
| --- | ---: | ---: | ---: |
| Goal-blind | 38 | 199.8 | +0.00 [+0.00, +0.00] |
| Original planner | 37 | 209.3 | +6.13 [+0.18, +12.14] |
| One changed action | 35 | 207.1 | +6.31 [+0.24, +12.62] |
| Ten strict-gain entries | 30 | 214.6 | +2.80 [-2.68, +8.57] |
| 225 changed tie decisions | 44 | 188.4 | +13.63 [+7.32, +20.12] |
| Full one-step DG4 column | 58 | 166.6 | +21.07 [+14.76, +27.38] |
| Existing decoder for DG4 | 66 | 174.8 | +2.92 [-1.73, +7.68] |

The full one-step column gained 39 DG4 arrivals the original planner missed and lost 18 of its successes. Against blind the corresponding counts were 37 gained and 17 lost. The paired arrival gains were +17.50 points [5.83, 28.33] versus the planner and +16.67 [5.83, 27.50] versus blind. The one-sided exact paired comparison requiring improvement against both baselines gave $p=0.018$ after Holm adjustment across the five candidate repairs. Commanding DG4 put it ahead of rivals **17.86 points more often than on the blind route** [10.18, 25.83]. Intervals resample the eight independent starts within each source identity, retaining the complete command panel for each sampled start. [Complete contrasts, times and per-landmark scores](results.json)

![DG4 cumulative arrivals from both native panels](arrival_by_decision.png)

Each step is the fraction of all starts with a first DG4 winner by that decision. The denominator includes every timeout. The earlier panel shows the exact replays of the 60 diagnostic starts. The fresh panel uses the 120 independent starts. Interval estimates at the deadline are given above. [Vector figure](arrival_by_decision.svg) · [Plot source](plot.py)

**Why both parts of the change matter.** Keeping the original planner's choice on tied immediate values yielded 30/120 arrivals. Changing only those ties yielded 44/120. Changing both yielded 58/120. The paired interaction on the arrival scale was +17.50 points [2.50, 32.50]. On matched prefixes against the original planner, the repaired controller actually strafed left on 74.4% of its decisions and encountered 4.69 distinct DG winners versus 5.14 for the planner. A reduction in strafing or a general increase in wandering cannot explain its improvement. What transferred was the combination of specific DG4 choices where the model had an immediate preference and the forward default where its hit data did not distinguish actions. The precise latent-state or physical reason each branch worked remains unidentified.

The decoder reached DG4 most frequently (66/120) but its command-order interval included zero. On its matched paths it encountered 11.73 distinct DG winners versus 5.33 for the planner, consistent with rapid, broad coverage. Only the full direct column improved the arrival count over both baselines on **both** panels and showed a clearly positive fresh ordering effect. No smaller tested edit did so. Other subsets of the 235 entries have not been exhausted. The result is specific to this frozen detector and donor.

**Other goals and physical fields.** Each of the other 15 commands uses exactly the same executed route as before. Each had 112 noninitial requests in the new panel. Changing the DG4 rival route shifted their average ordering effects by −0.19 to +1.28 points, and all 15 retained positive pointwise lower intervals. For physical DG4 fields the repaired policy visited a mapped component on 17/120 paths, as did the original planner. Blind did so on 29/120. Of the 58 repaired winner arrivals, 45 had no observed visit to a mapped component. The gain is specific to requesting the learned DG4 identity. [Paired route measures and atlas coverage](route_new.json)

## Reproduction

The first two technical preflights exposed a missing fit-era decoder-certificate helper before any command outcomes were written. Reusing the pinned helper from the previous verified study allowed the student to pass its 256-action parity fixture. The accepted primary and ablation jobs, original-start replays and final field analysis all exited successfully. Raw trajectories remain on NEMO2. The compact archives retain matched event times, the verified model and start bindings, and scheduler receipts. [Completion and provenance](completion.json) · [Fresh outcomes](outcomes.json.gz) · [Original-start counterfactuals](revisit.json.gz) · [Field and action data](paths_new.json.gz)

To reproduce the core estimates, run `score.py outcomes.json.gz` and `revisit_score.py revisit.json.gz` from this folder. To reconstruct the supplied native-sized table, run `apply_table.py direct output.npz` and load its `planned_action` array with the existing `ActionTable` interface. All new DMLab execution ran on allocated NEMO2 nodes.
