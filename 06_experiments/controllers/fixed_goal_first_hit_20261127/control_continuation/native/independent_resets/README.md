# Can a frozen planner steer toward each DG landmark?

Yes, on this C05 donor. From 64 independent native DMLab starts, changing the requested identity increased the chance of encountering it before a rival by **15.33 percentage points** (95% start-bootstrap interval **13.07 to 17.57**). The effect had the same positive direction for every one of the 16 landmarks on this panel and both earlier panels. DG4 remained the hardest to reach on command. The experiment measures control of a learned DG winner. Returning to a particular physical field remains an open problem.

## The change to action selection

Keep the existing visual encoder, learned dentate gyrus (DG) landmarks and CA3 trace. During reward-free exploration, record the consequence of each randomly assigned motor action. Use 13,318 randomized training transitions to estimate which state follows each action. The state contains the current winner and the nearest distinct positive winner in the CA3 trace. When a detailed state lacks examples of all five actions, the fit pools by current winner and then, if necessary, across training states.

For each requested identity, compute the action with the highest estimated discounted value of first reaching that identity. Reaching it pays once and ends the calculation for that goal. Otherwise the value comes from the best action at the successor, discounted by 0.99. This computation runs offline. At execution each decision reads **one of 4,624 action entries** (289 state codes × 16 requests). The codes include a value for silence or absent context. The same model and decision rule serve all 16 goals. The 4 × 4 GeoMem grid gave shortest paths for all 240 nontrivial requests in each of three seeds. In native DMLab an immediate-hit table and a neural actor trained to imitate the planner both steered less selectively. This is the smallest change among the tested designs that consistently steered toward all 16 DG identities. [Theory and small simulations](../../action_model_grid/README.md) · [Native controller comparison](../full_results/README.md)

## Independent native result

Each start supplied all 16 commands for the frozen planner and for its goal-blind comparator. The physical and recurrent state were identical at command issuance. The comparator always selected the action favored by the most goal commands in its current state. Its actions, poses and DG observations agreed on every shared prefix across commands. Excluding the already-satisfied command on each start left 960 requests per controller and 13,440 identified target–rival comparisons. The deadline was 256 decisions. All 960 requests were issued. Every miss ran to the deadline.

| Controller | Arrivals | Misses | Mean decisions including misses | Requested-before-rival effect |
| --- | ---: | ---: | ---: | ---: |
| Frozen planner | 678/960 (70.6%) | 282 | 110.33 | +15.33 points |
| Goal-blind controller | 531/960 (55.3%) | 429 | 136.32 | 0.00 points |

The planner reached 246 targets the blind controller missed and missed 99 that the blind controller reached. A different command reached the target from 915 of the 960 starts paired with a requested goal. Sixteen more pairs had an arrival only on their own command under at least one policy. For 29 pairs, reachability from that start remained unverified. All pairs contribute to the reported results.

In the table below, the command effect compares the probability that the target appears before a particular rival under the target command versus under the rival command, averaged over rivals. Intervals resample independent starts within source DG, preserving all commands and both policies for a start. They are pointwise. Each target has 60 initially absent requests.

| Requested DG | Planner arrivals / 60 | Blind arrivals / 60 | Command effect, points | 95% interval, points |
| --- | ---: | ---: | ---: | ---: |
| 0 | 60 | 60 | +11.55 | +8.10 to +15.12 |
| 1 | 49 | 21 | +25.00 | +19.17 to +30.95 |
| 2 | 34 | 16 | +12.26 | +5.12 to +19.52 |
| 3 | 39 | 21 | +22.14 | +16.07 to +28.21 |
| 4 | 20 | 25 | +8.57 | -0.36 to +17.74 |
| 5 | 44 | 32 | +19.76 | +11.90 to +27.38 |
| 6 | 29 | 21 | +8.21 | +1.07 to +15.48 |
| 7 | 48 | 34 | +17.86 | +10.48 to +24.64 |
| 8 | 37 | 21 | +17.14 | +11.19 to +23.33 |
| 9 | 52 | 51 | +16.07 | +9.29 to +22.98 |
| 10 | 36 | 25 | +17.14 | +10.48 to +23.93 |
| 11 | 54 | 57 | +7.26 | +1.07 to +13.10 |
| 12 | 35 | 34 | +12.50 | +6.43 to +18.69 |
| 13 | 45 | 25 | +21.07 | +14.29 to +27.74 |
| 14 | 45 | 40 | +14.17 | +6.43 to +21.55 |
| 15 | 51 | 48 | +14.64 | +8.33 to +20.83 |

Commanding the target increased target-before-rival order by **11.35 points** relative to the blind route. Commanding the rival reduced it by a further **3.98 points**. All 16 target commands had positive estimates against the blind route on the first comparison. For DG4 the two contributions were +3.69 and +4.88 points. It was possible to improve ordering yet lower overall arrival by the deadline, as happened for DG4 (20 versus 25 arrivals) and DG11 (54 versus 57). [Per-target times, misses, reachability and both contrasts](per_landmark.csv)

DG4 was the sole target whose interval crossed zero in this replication. As a secondary check, we combined the two held-out estimates for every landmark, weighting by eligible requests in each panel. The bootstrap resampled five whole discovery seeds in the earlier panel and four independent starts per source DG in this replication. The sample-size weights stayed fixed. All 16 combined pointwise intervals were above zero. DG4 had the weakest combined estimate, **+7.30 points [0.58, 14.34]** across 92 requests. This synthesis was calculated after observing the replication. It describes steering on the tested donor and distribution of starts. [Both held-out estimates and combined intervals](held_out_panels.csv)

## Physical interpretation

Every one of the 678 successful planner paths included XY translation. Only 214/960 planner paths visited a surveyed half-peak component for the requested DG, including 34 that started inside. Of the 678 winner arrivals, 527 had no observed visit to a mapped target component. Unsurveyed bins leave the physical target-before-rival contrast between −51.14 and +51.84 points. The target command brought the closest observed approach 2.98 world units nearer on average (source-cluster interval −1.73 to +7.45). The earlier held-out panel gave a farther approach. A DG request can consistently specify any activation of an identity with several fields. It contains no information about which particular field the user intends. [Frozen-atlas results](fields.json.gz) · [Native paths and transition graphs](../path_analysis/README.md)

## Reproduction

The model and the reset protocol were frozen before command outcomes were observed. One initial preflight finished its trajectories and then failed to import a scoring helper. The repaired worker verified those same trajectories and reused them. All 64 final workers and the scorer exited successfully. The archived event times reproduce the NEMO2 ordering results exactly on the desktop. To regenerate the tables, run `summarize.py` with the repository root on `PYTHONPATH`, then `held_out_panels.py`. The latter also checks both component estimates against their respective original scorers. [Protocol](protocol.md) · [First submission](submission.json) · [Final manifests, jobs, seeds and checksums](completion.json) · [Command event times](outcomes.json.gz) · [Native ordering results](order.json)
