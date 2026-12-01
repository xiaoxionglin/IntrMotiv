# Training the early action on arrival or encounter order

On unfamiliar starts in native DMLab, fitting the first 64 actions directly to encounter order reached 223/240 requests by decision 256, the same count as the existing planner followed by route recall. Reaching a target took 17 additional decisions on average, and steering was weaker. This result leaves the existing planner as the better supported early controller on this panel.

## What happened when the agent chose every move

We restored 16 previously tested unfamiliar starts, issued all 16 commands at each, and excluded the already active identity at each start. The 240 remaining requests give exactly 15 tests per goal. Each new table chose a primitive action after each observation for 64 decisions. All three goal-conditioned methods then used the same route-recall rule. This comparison uses one frozen network and map, with previously examined starts. A miss at the deadline counts as 256 decisions. All outcomes were observed. [Native outcomes and execution receipts](native.json.gz) · [Matched planner and blind paths](../directed_then_recall/native.json.gz) · [Reproduce scores and per-goal counts](native_score.py)

| Early controller | Arrived by 64 | Order at 64, pp | Arrived by 256 | Order at 256, pp | Mean decisions | DG4 by 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing planner | 119/240 | +12.59 | 223/240 | +11.61 | 79.72 | 7/15 |
| Table trained on reaching the goal | 78/240 | +2.80 | 225/240 | +5.80 | 92.26 | 9/15 |
| Table trained on goal before rival | 77/240 | +4.46 | 223/240 | +5.95 | 96.74 | 4/15 |
| Goal-blind controller throughout | 123/240 | 0.00 | 215/240 | 0.00 | 79.71 | 6/15 |

Order is the change in the probability of encountering the requested identity before a rival when switching the command from the rival to the target at the same start. The order-trained table produced a positive effect compared with blind, +5.95 percentage points (paired 95% interval +0.89 to +10.89). Against the existing planner the difference was −5.65 points [−15.00, +3.54], with a time penalty of +17.03 decisions [+3.83, +30.12]. Only the comparison between the two new tables isolates the training score. Their ordering difference was +0.15 points [−5.54, +5.57]. The planner comparison also changes how subsequent actions enter the action estimate.

DG4 illustrates why the deadline matters. By decision 64 the order-trained table had reached DG4 from three starts and the existing planner from two. Over the remaining 192 decisions the same recall rule added just one DG4 success to the former and five to the latter. The early controller determines where recall begins. Across all goals the order-trained table had ten or more successes out of fifteen for every identity except DG4. It reached DG2 and DG3 on every request even though their command-order effects were zero and −0.95 points, respectively. [Per-start command records](native.json.gz)

## Movement and physical fields

As an exploratory check, we cut the three goal-conditioned paths for each request at the earliest of their three stopping times or decision 64. This gave 8,470 matched decisions per policy. The order-trained table repeated the preceding primitive on 73.3% of adjacent action pairs, compared with 75.1% for the arrival-trained table and 54.6% for the planner. The mean number of distinct DG winners seen on these equal-duration paths was 3.71, 3.80 and 4.95, respectively. The order-trained controller kept the same horizontal position on only 3.5% of decisions. Frequent literal stalling therefore cannot explain the overall shortfall.

The fifteen DG4 requests showed a different pattern. The mean number of distinct winners on the order-trained paths was 5.07 versus 4.00 for the planner, and the respective action-repeat rates were 75.0% and 78.3%. These records locate the loss in later DG4 arrivals, but the behavioral averages do not identify which early actions caused those losses. [Common-duration measurements](motion.json.gz) · [Trajectory receipt and start checks](motion.py)

Across complete paths, the order-trained, arrival-trained and planner controllers traversed 155, 154 and 151 distinct directed DG transitions. They entered an independently mapped field of the requested identity on 64, 55 and 55 of 240 paths, and crossed unsurveyed bins on 217, 212 and 207. Reachability in this study means triggering any field of the requested identity. Selection of a particular physical field remains unresolved. [Atlas and transition records](native.json.gz)

## One-action test using reward-free exploration

The controller keeps the original DG winner and CA3 trace as its state. For each requested identity it selects the primitive whose observed 16-decision continuation had the highest average training score. One table rewards reaching the identity. The other gives positive credit for encountering it before a rival and negative credit when the rival appears first. Both use the same five actions, state backoff, fixed exploration data and deterministic readout. [Derivation, forced-detour example and evaluation protocol](protocol.md)

On two toy tours that visited both goals in opposite orders, arrival training chose the same action for either command. Training on encounter order chose the tour that reached the requested goal first for both commands. When the only route to a goal passed through its rival, order training instead chose to stall. This is a reason to measure actual arrival alongside ordering. [Executable examples and replay fit](probe.py)

| Early action chosen by | Requested DG arrival within 16 | Requested-before-rival effect, percentage points |
| --- | ---: | ---: |
| Existing corrected planner | 32.65% | +2.68 [2.04, 3.35] |
| Train on arrival | 33.04% | +3.12 [2.40, 3.90] |
| Train on encounter order | 32.71% | +3.33 [2.58, 4.16] |

Only the first action is intervened on in these estimates. Subsequent actions follow the original collector. Training used 13,315 uniform randomized action origins across 75 episodes. Three additional randomized origins lacked a complete final observation window. The evaluation included all 104,358 eligible requests at 6,718 randomized origins across 37 different episodes. Order training changed 20.75% of requested actions relative to arrival training. Its paired gain in order was +0.21 points [−0.11, +0.52], with an arrival change of −0.33 points [−0.68, +0.04]. The order difference against the existing planner was +0.65 [−0.13, +1.46]. The 95% intervals resample complete episodes. This replay split had been examined in earlier studies. [Estimates, target breakdown and input hashes](results.json) · [Frozen actions](actions.npz)

Both tables prescribe action 2 to reach DG11 from either of the previously examined DG4 reset histories sharing state 84. On those exact native interventions it succeeded at one start and failed at the other. At the two DG14 approaches, where the trace states differ, both prescribed actions that succeeded. Changing the training score can alter the ranking within a state; identically encoded approaches still receive the same action. [Complete primitive intervention panel](../historical_branches/README.md)
