# Can checking a stored route against the current observation improve DG4 arrival?

Checking the next stored action against the current sensory observation raised DG4 arrivals from **9/16 to 13/16** on the same starts. It recovered five earlier misses and lost one earlier hit. The blind controller also gained four arrivals, from **5/16 to 9/16**. Thus the goal-aware advantage over its matched blind control was four arrivals under either rule. All sixteen destinations were known to be reachable from their respective starts. [Verified native outcomes and paired comparisons](native.json.gz)

## Arrival and travel time

All four controllers received 16 noninitial DG4 requests. Each miss exhausted the 256-decision budget. The mean includes every request and assigns 256 decisions to those misses. The median conditions on the requests that succeeded.

| Route rule and command | DG4 arrivals | Median decisions on hits | Mean decisions across all requests | Paths visiting a mapped DG4 field | Paths crossing unsurveyed bins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sensory check, requested DG4 | 13/16 | 80 | 126.88 | 2/16 | 13/16 |
| Sensory check, blind cycle | 9/16 | 108 | 173.25 | 3/16 | 16/16 |
| Original rule, requested DG4 | 9/16 | 49 | 139.19 | 3/16 | 9/16 |
| Original rule, blind cycle | 5/16 | 88 | 205.13 | 6/16 | 16/16 |

Comparisons pair the same reset seed across controllers. Each row gives the gains and losses of the first controller relative to the second. Intervals are descriptive 95% percentile intervals from 10,000 resamples of the 16 seeds, retaining all four trajectories from each sampled seed. A negative time difference means fewer decisions across requests.

| First controller compared with second | Newly reached | Previously reached, now missed | Arrival difference, percentage points [95% interval] | Mean time difference, decisions [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Sensory check vs original, both requested DG4 | 5 | 1 | +25.00 [0.00, +50.00] | −12.31 [−76.00, +51.00] |
| Sensory check, requested DG4 vs its blind cycle | 6 | 2 | +25.00 [−6.25, +56.25] | −46.38 [−115.44, +22.06] |
| Sensory check vs original, both blind | 6 | 2 | +25.00 [−6.25, +56.25] | −31.88 [−79.81, +17.44] |
| Original rule, requested DG4 vs its blind cycle | 6 | 2 | +25.00 [−6.25, +56.25] | −65.94 [−130.69, +1.94] |
| Sensory check, requested DG4 vs original blind | 8 | 0 | +50.00 [+25.00, +75.00] | −78.25 [−142.25, −13.75] |

The paired arrival interval for adding the sensory check to the goal-aware rule reaches zero. The equal improvement in both blind and goal-aware arms leaves the observed change in their arrival advantage at **0 percentage points** (descriptive paired 95% interval −43.75 to +43.75). The DG4-only panel does not measure how changing the requested identity alters landmark encounter order. [Paired records, counters and uncertainty](native.json.gz) · [Earlier all-goal comparisons](../../route_context/prospective/README.md)

## Which starts changed?

The table gives the decision of the first DG4 winner after issuance. **Miss** marks a complete 256-decision timeout. The sensory check succeeded from seed 72515 in 80 decisions, where both original controllers timed out. Its blind cycle also reached DG4 there in 72 decisions. The new goal-aware controller missed at seeds 72512, 72513 and 72514. All three have DG4 witnesses in the original all-goal panel.

| Seed | Sensory check, DG4 | Sensory check, blind | Original, DG4 | Original, blind |
| --- | ---: | ---: | ---: | ---: |
| 72500 | 41 | 188 | Miss | Miss |
| 72501 | 16 | Miss | 16 | Miss |
| 72502 | 11 | Miss | 30 | Miss |
| 72503 | 150 | 21 | 29 | 21 |
| 72504 | 25 | Miss | 54 | Miss |
| 72505 | 229 | Miss | 79 | 132 |
| 72506 | 184 | Miss | Miss | 88 |
| 72507 | 46 | 34 | Miss | 34 |
| 72508 | 232 | 164 | 49 | 191 |
| 72509 | 106 | 108 | Miss | Miss |
| 72510 | 54 | Miss | 80 | Miss |
| 72511 | 88 | 244 | 56 | Miss |
| 72512 | Miss | 29 | Miss | Miss |
| 72513 | Miss | Miss | Miss | Miss |
| 72514 | Miss | 120 | 42 | Miss |
| 72515 | 80 | 72 | Miss | Miss |

## Where did DG4 respond?

The new goal-aware paths entered two of DG4’s three mapped half-peak components. Seed 72506 entered component 2 at decision 26 and first produced a DG4 winner at decision 184. Seed 72508 entered component 3 at decision 169 and produced a DG4 winner at 232. Eleven other paths had no observed component entry and included unsurveyed poses, leaving physical membership unresolved there. Three paths (72501, 72502 and 72504) produced a DG4 winner while every recorded pose lay in a surveyed bin outside the mapped footprint. Across all sixteen goal-aware paths, 436 of 2,046 recorded poses were in unsurveyed bins. A DG4 winner and a visit to a particular physical component therefore answer different navigation questions. [First component entries and pose coverage](native.json.gz) · [Independent field atlas](../../../fields_reuse/README.md)

Across the new goal-aware paths, 690 of 841 continuation checks had a comparable sensory neighborhood. The stored step fell outside that neighborhood 216 times, and the fresh lookup changed the next action 150 times. The membership blind cycle recorded 1,022 comparable checks, 183 outside-neighborhood cases and 96 changed actions. The verifier compared the goals, actions and sensory observations against the original paths through every identical action prefix. One of 16 goal-aware paths and two of 16 blind paths remained identical throughout. [Physical and sensory checks](verify.py) · [Frozen source and job receipts](native.json.gz)

## Why these sixteen starts?

Every ordinary reset on this map activated DG4. To test navigation to DG4, each of sixteen prespecified seeds first supplied 16 uniformly sampled actions, with no goal requested. At the resulting observations, ten starts had no DG winner, two had DG11, two had DG15, one had DG0 and one had DG10. Each start therefore required a new DG4 arrival.

All sixteen starts have an executed route to DG4 within the 256-decision budget. The earlier prospective panel supplied witnesses for fifteen. From the remaining start, seed 72515, eight later goal-free paths each reached DG4 in 64–207 decisions. These witness paths supplied no training data or actions to the evaluated controllers. [Earlier command panel](../../route_context/prospective/README.md) · [Goal-free reachability witnesses](../../route_context/prospective/witness/native.json)

## What changes during navigation?

The original controller retrieves a route to the requested identity from 66,700 reward-free transitions and follows its actions while successive DG winners match. The new controller also checks the next stored step against its current sensory observation. When the stored step and the current observation share the same discrete history group, the controller compares their distance with the distance to the 32nd nearest stored observation. If the stored step falls outside that neighborhood, it looks up a route again. The rule, sensory features, route bank and fallback actions were frozen before these trials. Each rule also has a blind control that follows an internal cycle of goals independent of the requested identity. [Membership rule](../membership.py) · [Prospective protocol](protocol.md)

The comparison pairs four paths at each seed, all beginning at the same physical observation and recurrent state. Only the two membership paths require new native executions. The two original paths come from the earlier all-goal panel. Arrival is the first positive DG4 winner after the command. Physical entry is the first observed visit to a half-peak activity component of DG4 in the independent atlas. The DG4-only comparison measures arrivals and travel times. The earlier all-goal panel supplies the command-swapped arrival-order measurement for the original controller. [Earlier trajectory archive](../../route_context/prospective/native.json.gz) · [Exact-start and physical verifier](verify.py)

The subsequent [all-command comparison](all_goals/README.md) filled the 15 missing rival commands at each of these same starts and verified blind-path equality across the complete panel. Its estimate for DG4 requested-before-rival order was +34.17 percentage points [17.77, 51.01].
