# Can the same landmark and destination call for different actions?

Two real DMLab examples show that the ordering of candidate actions can reverse when the current DG winner and the requested DG are the same. Both examples concern reaching DG11 on the next decision. They come from retrospective action branches at exact C05 starts. A winner is a detector event. The source poses for both examples lie outside the source unit's mapped half-peak regions.

| Start history | Straight forward (0) | Forward with turn −20 (3) | Forward with turn +20 (4) | Missing strafes |
| --- | --- | --- | --- | --- |
| DG4, seed 41000 | Silent | **DG11** | Silent | 1, 2 |
| DG4, seed 41001 | **DG11** | Silent | DG0 | 1, 2 |
| DG14, seed 41000 | Silent | DG0 | **DG11** | 1, 2 |
| DG14, seed 41002 | **DG11** | **DG11** | DG9 | 1, 2 |

The DG4 pair began at reset. Their recurrent states before viewing the scene were identical, neither start had a previous action, and both gave the planner exactly the same state code. Their initial camera images differed. DG4 was the only active DG in either observation, with amplitudes 34.356 and 33.186. Its identity and CA3 trace label discard that amplitude distinction. Among the recorded actions, turning forward produced DG11 at the first start while straight forward produced it at the second. The planner chooses strafe 2 at both starts. Its success there cannot be inferred from any historical command. The original actor receives a richer input that can distinguish these observations. These two histories alone cannot establish a generalizable action rule.

On the DG14 pair the table distinguished the starts using trace contexts DG6 and DG0. It chose action 3 at the first start, which produced DG0, and action 0 at the second, which produced DG11. A distinguishable state does not suffice if the learned action preference is inaccurate. Both the immediate and planned policies made these choices. [Frozen action choices for all starts and requests](../historical_prefix/first_actions.csv)

## What the archive identifies

The three prior controllers supplied 45 noninitial command paths per start. Across 48 starts these cover 163 of 240 possible first-action interventions. When two commands used the same primitive action at the same start, their measured first-step pose and DG winner agreed in every case. The independent first-event tables also reproduced every noninitial one-step winner.

For each source DG, compare each of its three pairs of start histories on each of the 15 initially absent target identities. This gives 720 start-pair–target cases, including 45 for each target. A common successful action was witnessed in two cases. The two tabled cases showed opposite preferences on observed actions, with additional actions untested. In 30 cases every primitive at one start missed that target on the first decision. The remaining 688 cases, including the two reversals, leave the existence of a common successful action unresolved. Only four cases had a witnessed one-decision hit from both histories. Longer routes can exist even when every first action misses a target.

To establish that two different actions are *necessary* for a one-decision hit, each start must admit at least one successful action, and each of the five actions must be known to fail at one start or the other. A single untried common action could change that conclusion. The prospective branch check executes both missing strafes at each of the four tabled starts, plus one recorded successful action per start to certify the replay. It can resolve this particular ambiguity without selecting a new model or consuming the fresh validation starts.

For two equally weighted deterministic starts with identical policy input, let $H_i(a)$ indicate that action $a$ reaches the target in one decision at start $i$. The best policy using the shared input attains $\max_a (H_1(a)+H_2(a))/2$. Randomizing produces a weighted average of the same action scores. If both starts have a hit but their successful actions are disjoint, the ceiling is one half. If any action succeeds at both, it is one. A policy with an informative cue distinguishing the two starts can reach one in either case if it learns the correct choices. This calculation concerns the first action only. Later observations can distinguish trajectories and support a longer route.

Of the 48 historical starts, three were inside an independently mapped field of their active DG, 32 were outside its mapped fields in a surveyed bin, and 13 lay in unassessed bins. No pair started in two distinct known components of the same DG. The action reversals therefore establish dependence on the underlying history or view. Their attribution to multi-field structure remains untested by this panel. [All starts, per-target counts, action outcomes and input hashes](branch_conflicts.json) · [Scoring implementation](branch_conflicts.py)
