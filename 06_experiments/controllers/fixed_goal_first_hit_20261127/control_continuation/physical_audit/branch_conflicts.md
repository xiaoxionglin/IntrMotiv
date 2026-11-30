# Can the same landmark and destination call for different actions?

Yes, for a one-decision arrival at DG11. Two historical DMLab resets gave the planner the same current DG4 and the same empty trace context. At one reset only turning while moving forward reached DG11. At the other, moving straight or strafing reached DG11. Testing all five actions leaves no choice that succeeds at both. A second pair with source DG14 also required different moves, and the trace distinguished those starts.

| Start history | Straight forward (0) | Strafe (1) | Strafe (2) | Forward with turn −20 (3) | Forward with turn +20 (4) |
| --- | --- | --- | --- | --- | --- |
| DG4, seed 41000 | Silent | Silent | Silent | **DG11** | Silent |
| DG4, seed 41001 | **DG11** | DG0 | **DG11** | Silent | DG0 |
| DG14, seed 41000 | Silent | DG0 | DG15 | DG0 | **DG11** |
| DG14, seed 41002 | **DG11** | **DG11** | DG14 | **DG11** | DG9 |

The original archive supplied actions 0, 3 and 4. NEMO2 job 8969559 reconstructed each start from its saved seed and action prefix, repeated one successful action per start, then executed each missing strafe at each start. All four controls reproduced the original successor DG vector and six-dimensional pose exactly. All eight new branches yielded observed successors. [Native branch packet](../historical_branches/native_result/results.json) · [Registered intervention](../historical_branches/protocol.md)

## What the controller can infer

For two equally weighted deterministic starts, let $H_i(a)$ indicate that action $a$ reaches the target on the next decision at start $i$. A policy receiving the same input at both starts can attain at most $\max_a (H_1(a)+H_2(a))/2$. A stochastic policy averages these same action scores. The disjoint successful sets measured in the DG4 pair give a ceiling of one half. With an informative cue and the right action mapping, both hits are attainable. This result concerns a single decision on these selected starts. Later observations can distinguish routes.

The DG4 resets shared the same recurrent state before viewing the scene, and neither had a preceding motor action. Their initial camera images differed. DG4 was the only active DG in either observation, with amplitudes 34.356 and 33.186. The existing actor receives the amplitude difference. Both the planner and the actor trained to imitate it chose strafe 2 twice, reaching DG11 on one of the two attempts. Whether the magnitude difference predicts which action works at other starts is an empirical question.

The DG14 starts had different trace contexts, DG6 and DG0 respectively. The immediate and planning tables chose actions 3 and 0, reaching DG11 only at the second start. The actor trained to imitate the planner chose 4 and 3 and reached DG11 in both cases. This second pair illustrates error in action choice even where the planner already has distinguishable inputs. The actor choices were evaluated on the authenticated original pre-action cores against the measured native outcomes. [Frozen actor scores](../historical_branches/student.json) · [Frozen table choices](../historical_prefix/first_actions.csv)

## How often could the panel resolve the question?

The three historical controllers supplied 45 noninitial command paths per start, covering 163 of 240 possible first-action branches across 48 starts. The new native probes bring coverage to 171 of 240. Each source identity supplies three pairs of histories and 15 initially absent targets, giving 720 pair–target cases. The table retains every case, including those where the successful action cannot be inferred.

| One-decision question | Historical actions | With the eight new branches |
| --- | ---: | ---: |
| A common action was observed to reach the target at both starts | 2 | 2 |
| Both starts can reach it, but require different actions | 0 | 2 |
| All five actions miss at one or both starts | 30 | 110 |
| A common successful action remains unresolved | 688 | 606 |
| Total | 720 | 720 |

The two confirmed conflicts were selected from the historical evidence. Their frequency cannot estimate aliasing prevalence. Of the 48 starting positions, three lay inside an independently mapped field of their active DG, 32 were in surveyed bins outside its mapped fields, and 13 lay in unassessed bins. All four tested positions were outside the source DG's mapped fields. No two start histories occupied distinct known components of the same DG. [Historical inputs and classifications](branch_conflicts.json)

The independent atlas also places all 20 one-step endpoints in surveyed bins outside DG11's mapped half-peak fields. All seven moves that triggered DG11 translated the agent in XY. Their endpoint bins had only one to eight observations in the atlas. These branches establish control over a detector event. They supply no observed arrival at a mapped DG11 destination, and the sparse mapping leaves the underlying physical fields uncertain. [All 20 endpoint records and updated per-target classifications](complete_branches.json) · [Reproduction from the authenticated native packet and atlas](complete_branches.py)
