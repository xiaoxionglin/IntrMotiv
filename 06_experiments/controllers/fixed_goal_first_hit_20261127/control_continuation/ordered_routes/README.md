# Does prioritizing encounter order help when choosing a stored route?

The ordinary lookup picks the shortest recorded suffix that reaches the requested identity. The new lookup first minimizes the number of other, still unseen DG identities that appear before the target, then uses the original tie-breakers. It compares only suffixes that contain the requested goal. Choosing a route that delays all outcomes cannot improve its rank. The policy receives no additional sensory inputs or neural parameters. In the toy fork both rules reached every goal. Minimizing intervening rivals raised the matched ordering effect from +33.3 to +100 points. Once the rival had already appeared, both rules picked the short route. [Derivation and frozen unfamiliar-start protocol](protocol.md) · [Executed toy paths](toy.json)

## Exact-start calibration and execution

Across all 16 familiar starts, the new rule reached **240/240** requested DG identities and increased the command-order effect from **+40.77 to +45.48 percentage points**. The paired gain was +4.70 points [2.92, 6.79], with uncertainty from resampling the 16 complete start panels. Mean time rose from 44.94 to 52.58 decisions, a difference of +7.65 [4.44, 11.35]. The matched goal-blind tape reached 213/240 and had zero ordering effect. All sixteen goals retained positive ordering effects, from +28.57 points for DG11 to +64.29 for DG4. DG4 arrived on all 15 requests.

The two rules picked different tapes on 40 requests. Re-execution from the exact native starts reproduced every selected action and DG winner up to arrival. The other 200 requests selected an identical previously executed tape and prefix, independently checked against calibration. The new paths reached the target as the first new identity on 41/240 requests versus 38/240 for shortest routes. They entered a mapped field of the requested identity on 48/240 paths versus 43, crossed unsurveyed bins on 150 versus 157, and used 121 versus 124 distinct DG transitions. These results establish a tradeoff between speed and encounter order from recognized starts. [Verified native outcomes](verified.json.gz) · [Calibration choices](familiar.json.gz) · [Exact path verifier](verify_familiar.py)

## Approximate retrieval from unfamiliar starts

The retrieval library contains 66,700 reward-free exploration transitions. From each of four unrelated development starts we issued all 16 commands. Among the 60 noninitial requests, prioritizing order reached **59/60** versus **58/60** with shortest-route retrieval, and increased the command-order estimate from **+4.29 to +5.36 points**. The remaining miss was DG4 (3/4 versus 2/4). Mean time fell from 45.37 to 43.38 decisions. Per-start ordering was −7.14, +26.67, +2.86 and −0.95 points. Goal selection varied substantially by start. These paths entered a mapped field of the requested identity on 14/60 trials versus 13, crossed unsurveyed bins on 43 versus 45, and traversed 106 versus 103 distinct DG transitions. [Executed unfamiliar-start pilot](native.json.gz)

## Sixteen other unfamiliar starts

The pilot met the expansion condition set before its outcomes were collected. On 16 different starts, full-time route retrieval with the new ranking reached **231/240**. Fourteen identities reached 15/15, DG8 reached 14/15 and DG4 reached 7/15. Changing the command increased the chance of beating a rival by **11.04 percentage points** [6.52, 15.03], with positive estimates for all 16 DG identities. These are paired 95% intervals resampling complete starts. This panel has one start per source identity, a single donor and a single map. It was used for earlier controllers and was outside the exploration library. [Registered comparison](expanded_protocol.md) · [Native trajectories, field scores and execution receipts](expanded.json.gz) · [Reproduce summaries](scores.py)

| Policy at the same starts | Arrived by 256 | Mean decisions including misses | Command-order effect | DG4 |
| --- | ---: | ---: | ---: | ---: |
| Full-time recall, fewest intervening rivals | 231/240 | 49.43 | +11.04 pp | 7/15 |
| Full-time recall, shortest route | 229/240 | 54.33 | +7.35 pp | 8/15 |
| Full-time recall, matched goal-blind cycle | 228/240 | 63.72 | 0.00 pp | 6/15 |
| Existing planner for 64 decisions then recall | 223/240 | 79.72 | +11.61 pp | 7/15 |

Changing only the ranking improved order by **+3.69 points [0.74, 6.76]** over shortest-route retrieval. Their arrival difference was +0.83 points [−1.67, +3.75]. Compared with the matched blind cycle, the new rule saved 14.28 decisions per request [6.53, 21.29], with an arrival advantage of +1.25 points [−0.42, +2.92]. The original planner-then-recall controller took 30.28 more decisions [19.85, 41.48] while its ordering effect differed by only 0.57 points. All 16 command paths in each blind panel matched on shared action, pose and DG prefixes. Full-time rank-aware, shortest and blind recall entered an independently mapped field of the requested identity on 55, 55 and 54 paths, crossed unsurveyed bins on 218, 221 and 220, and traversed 140, 141 and 111 distinct DG transitions.

DG4 still accounts for eight of the nine misses. The rank-aware rule reached DG4 on five starts by decision 64 versus two with shortest-route retrieval. After that deadline they added two and six successes, respectively. Their DG4 ordering effects were +17.14 and +6.19 points. On the eight rank-aware misses, 1,789 of 2,048 actions came from retrieved routes and 259 came from the fallback. The controller tried to retrieve 1,173 times. Usually it had a candidate route; the candidate's success in exploration did not carry over to the live approach. Since every selected suffix predicted DG4 by the deadline, all 914 selections on these eight timeouts ultimately disagreed with the observed winner sequence. A later exact replay found that 105 selections repeated a previously failed route from the same observable origin. [Failed-route intervention](../route_feedback/README.md) Four starts missed DG4 under all three full-time variants.

| DG | Rank-aware arrivals | Shortest arrivals | Blind arrivals | Rank-aware command order |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 15/15 | 15/15 | 15/15 | +11.43 pp |
| 1 | 15/15 | 15/15 | 15/15 | +8.57 pp |
| 2 | 15/15 | 13/15 | 15/15 | +14.29 pp |
| 3 | 15/15 | 15/15 | 15/15 | +15.24 pp |
| 4 | 7/15 | 8/15 | 6/15 | +17.14 pp |
| 5 | 15/15 | 15/15 | 14/15 | +4.29 pp |
| 6 | 15/15 | 15/15 | 15/15 | +4.29 pp |
| 7 | 15/15 | 14/15 | 15/15 | +6.19 pp |
| 8 | 14/15 | 14/15 | 14/15 | +14.29 pp |
| 9 | 15/15 | 15/15 | 15/15 | +16.67 pp |
| 10 | 15/15 | 15/15 | 15/15 | +8.57 pp |
| 11 | 15/15 | 15/15 | 15/15 | +17.14 pp |
| 12 | 15/15 | 15/15 | 15/15 | +9.05 pp |
| 13 | 15/15 | 15/15 | 14/15 | +6.19 pp |
| 14 | 15/15 | 15/15 | 15/15 | +4.29 pp |
| 15 | 15/15 | 15/15 | 15/15 | +19.05 pp |
