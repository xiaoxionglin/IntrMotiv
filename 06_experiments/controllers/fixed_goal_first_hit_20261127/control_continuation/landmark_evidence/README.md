# Deliberate route selection across all sixteen DG identities

After four independent goal-blind exploration tapes from each of sixteen exact starts, the frozen controller reached every one of the 240 noninitial goal requests. All sixteen identities were requested from fifteen other starts each. DG4 was reached on all fifteen, with a +53.33 percentage-point requested-before-rival effect. Across all goals the effect was +37.80 points (95% start-bootstrap interval +34.46 to +41.07). Per-goal effects ranged from +21.90 to +53.33 points. All comparisons use the same physical start and action budget for each change of command. [Complete outcomes, field audit and receipts](native.json.gz)

| Panel and controller | Arrivals by 256 decisions | Mean decisions, misses at 256 | Requested-before-rival change |
| --- | ---: | ---: | ---: |
| Sixteen familiar starts, route memory and fallback | 240/240 | 53.13 | +37.80 pp |
| Same starts, corrected planner | 168/240 | 110.00 | +16.87 pp |
| Same starts, original blind policy | 126/240 | 142.03 | 0.00 pp |
| Four unfamiliar starts, raw DG scores and fallback | 56/60 | 87.75 | +8.33 pp |
| Same unfamiliar starts, rectified DG scores and fallback | 57/60 | 71.62 | +12.62 pp |
| Same unfamiliar starts, corrected planner | 38/60 | 120.83 | +18.81 pp |

The agent collected 16,384 reward-free transitions at the familiar starts. Five start–goal pairs were absent from the entire four-tape bank at their corresponding start. The agent reached all five using the fallback. The other 235 paths used recorded actions throughout, totaling 12,140 of 12,751 query decisions. On unfamiliar starts none of 5,265 query decisions used exact recall. In the sensory comparison the raw-score model scored 4/4 versus 2/4 on the controlled ambiguous fork. In the four-start native pilot the raw-score model took 16.13 more decisions on average and showed a 4.29-point smaller ordering advantage than the matched rectified model. There is no empirical reason here to add the raw-score model to the familiar-start solution. [Frozen comparison](readout_protocol.md) · [Toy evidence](toy.json)

The familiar-start agent reached the target as its first new DG on 32/240 queries. The median route crossed four other identities before reaching its target. The original blind policy reached the target first on 16/240. The route memory gave control over destination and relative order, while intermediate landmarks were common. Familiar paths entered an independently mapped field of their requested identity on 46/240 trials and included unsurveyed spatial bins on 157/240. Their winner sequences contained 119 distinct directed transitions. These results concern a learned visual identity, which can occur in several places.

All results use one frozen C05 donor and map. The original controls already existed for these starts. Calibration and query rollouts are distinct, with deliberate reuse of start pose and recurrent state in the familiar condition. A new [route-only comparison with a matched broad-coverage blind tape](../anchor_routes/README.md) removes the sensory model and approximate retrieval.

## Each requested landmark

The familiar column uses the four-tape bank and fallback at blocks 32–47. The unfamiliar column uses the directed planner followed by approximate recall on different starts, blocks 16–31. Both include one start at every source identity. Differences between columns combine the change in start distribution, experience and controller.

| Requested identity | Familiar arrivals | Familiar order advantage | Unfamiliar arrivals | Unfamiliar order advantage |
| --- | ---: | ---: | ---: | ---: |
| DG0 | 15/15 | +21.9 pp | 15/15 | +6.2 pp |
| DG1 | 15/15 | +38.1 pp | 15/15 | +18.6 pp |
| DG2 | 15/15 | +31.9 pp | 14/15 | -1.9 pp |
| DG3 | 15/15 | +38.1 pp | 15/15 | +20.0 pp |
| DG4 | 15/15 | +53.3 pp | 7/15 | +12.4 pp |
| DG5 | 15/15 | +38.6 pp | 15/15 | +19.5 pp |
| DG6 | 15/15 | +41.9 pp | 15/15 | +16.7 pp |
| DG7 | 15/15 | +45.7 pp | 14/15 | -3.8 pp |
| DG8 | 15/15 | +38.1 pp | 14/15 | +15.2 pp |
| DG9 | 15/15 | +30.0 pp | 15/15 | +19.5 pp |
| DG10 | 15/15 | +36.2 pp | 14/15 | +16.7 pp |
| DG11 | 15/15 | +22.9 pp | 15/15 | +9.0 pp |
| DG12 | 15/15 | +42.9 pp | 13/15 | +5.2 pp |
| DG13 | 15/15 | +38.6 pp | 12/15 | +5.2 pp |
| DG14 | 15/15 | +48.6 pp | 15/15 | +11.0 pp |
| DG15 | 15/15 | +38.1 pp | 15/15 | +16.2 pp |


## One uncommanded move after a familiar start

The 64 goal-blind tapes covered 43 of the 80 possible start–first-action pairs. The other 37 origin states were unassessed. Of the 43 observed pairs, 25 had a silent DG after the first move, so all sixteen commands were eligible there. The recorded suffixes supply 562/670 goal arrivals under shortest-witness selection and 534/670 under the broadest blind tape. The ordering advantage, weighting all directed goal–rival pairs, was +15.35 percentage points.

At 19 observed origins there was only one matching continuation. Choosing the goal there yielded 224/294 recorded arrivals, exactly the same encounter order and times as the blind tape. At the 24 origins with multiple matching continuations the corresponding figures were 338/376 versus 310/376 and +27.19 points of order advantage. In 11 of the 43 cases different first actions yielded identical sensory and CA3 keys, so a recorded suffix may have originated from a different approach. These are replay predictions on actual exploration tapes. [Complete denominator and witnessed paths](interior.json.gz) · [Frozen calculation](interior_protocol.md) · [Actual opposite-turn test](../interior_execution/protocol.md)


A census of all 255 interior positions on each of the 64 tapes found 16,298 distinct histories, defined by the exact reset and actions already executed. Only 18 histories had two different recorded forward continuations (40 of 16,320 time-point visits). No pair of tapes from the same reset shared an action prefix of eight or more moves. Therefore almost every interior position had only a single grounded continuation in this bank. An agent could still return to a junction or infer a new route. This census measures how much choice exact forward replay supplies without either ability. [All-position census and denominators](route_coverage.json) · [Verification code](route_coverage.py)
