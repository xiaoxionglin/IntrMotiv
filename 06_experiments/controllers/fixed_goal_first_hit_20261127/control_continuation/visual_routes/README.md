# Recognizing a stored route from an unfamiliar approach

On two unfamiliar-start panels, the controller steered toward the requested DG using stored motor sequences. Adding the 16 frozen pre-threshold DG scores to its route lookup gained one arrival in 240 over bypass alone on each panel. Its DG4 gain on the first panel reversed on the second. The earlier, larger exploration bank retained the best arrival total, 234/240 on each panel. The smaller tape-only controllers produced stronger command ordering. The choice of sensory key and the choice of exploration experience have separate matched comparisons below.

## What changed in the controller

At a new start, a DG winner may identify several places where the same motor action has different consequences. The route controller already screens exploration records by DG winner and trace, and uses the previous state and action when that history is available. It then finds up to 32 neighboring observations and picks a witnessed path to the command with the fewest previously unseen rival identities, breaking ties by time to the goal, sensory distance and replay index. Once underway, an unexpected winner triggers another lookup. We changed only the distance used to find and rank those neighbors.

The three libraries use identical motor sequences from four goal-free tapes at each of 16 discovery resets. The first uses the existing depth and other bypass readings. The second adds the frozen DG outputs after thresholding. The third adds all 16 DG scores before thresholding, including information discarded when selecting a winner. Ten of the 13 bypass channels varied in the discovery tapes. Each sensory block contributes its mean squared standardized distance. A fourth controller uses the pre-threshold library while cycling through a fixed sequence of surrogate goals. All arms share the C05 checkpoint, 16 DG target identities, five actions and 256-decision deadline. When route lookup fails, each goal-aware arm uses the fallback action for that state and command. The blind arm takes the most common fallback action across the 16 commands at that state. [Frozen native protocol](native_protocol.md) · [Bank construction](fit_protocol.md) · [Signed fit receipt](receipt.json)

In the fork simulation the same winner and depth required opposite turns on two approaches. A stable pre-threshold cue identified the correct turn on 16/16 held-out requests, compared with 8/16 for the bypass, thresholded scores or the blind policy. With an independent cue the pre-threshold policy also reached 8/16. Reversing the cue at evaluation gave 0/16. The benefit depends on which visual similarities predict the effect of an action across starts. [Derivation](theory.md) · [Toy results](toy.json)

## Native command control at unfamiliar starts

The first panel used 16 held-out resets on the same map. Each policy received all 256 requests. Sixteen already held at the start, leaving 240, with no censored trial. The order effect measures the change in the chance of encountering the requested identity before a rival when only the command changes at the same start. The blind paths agreed in actions, position, rotation and DG winners through their common stopping times.

| Library and command rule | Arrivals | DG4 | Mean decisions including misses | Command-order effect | Paths entering a mapped target field | Paths crossing unsurveyed bins | Distinct DG transitions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bypass, 16,384 rows | 215/240 | 10/15 | 77.12 | +26.52 pp | 49 | 195 | 147 |
| Bypass and post-threshold DG | 208/240 | 10/15 | 82.65 | +22.23 pp | 53 | 193 | 150 |
| Bypass and pre-threshold DG | 216/240 | 11/15 | 79.83 | +25.12 pp | 55 | 195 | 154 |
| Same pre-threshold bank, blind | 198/240 | 10/15 | 108.43 | 0.00 pp | 74 | 214 | 121 |
| Earlier bypass bank, 66,700 rows | 234/240 | 10/15 | 50.25 | +15.60 pp | 56 | 211 | 133 |

The pre-threshold controller improved arrival over its matched blind control by +7.50 percentage points (paired start-bootstrap 95% interval +1.25 to +14.17) and order by +25.12 points (+17.80 to +32.38). Compared with the same-size bypass bank, its arrival gain was one request, +0.42 points (−5.42 to +5.83), and its order effect changed by −1.40 points (−6.96 to +3.90). All 24 misses had an executed reachability witness at the same start across the compared controllers. The pre-threshold controller reached 18 fewer requested goals than the larger-bank controller, while its order effect was 9.52 points higher (+4.32 to +14.40). The one-request gains overall and for DG4 met the predeclared rule for repeating the comparison. [Scored outcomes for all 1,024 commands and scheduler accounting](native.json.gz) · [Larger bank on the same starts](../route_feedback/exploration_bank/native.json.gz)

### Replication on different starts

All four controllers repeated the same 256 requests at blocks 48–63, which are disjoint from the development and discovery resets. Each arm had 240 noninitial requests, 16 initially satisfied and zero censored. The starts had previously been tested with other controllers. Goal-blind actions and observed prefixes again matched exactly across requests.

| Library and command rule | Arrivals | DG4 | Mean decisions including misses | Command-order effect | Mapped target field | Unsurveyed bins | Distinct DG transitions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bypass, 16,384 rows | 214/240 | 14/15 | 83.04 | +21.79 pp | 61 | 178 | 154 |
| Bypass and post-threshold DG | 219/240 | 10/15 | 78.91 | +23.01 pp | 64 | 169 | 153 |
| Bypass and pre-threshold DG | 215/240 | 10/15 | 88.12 | +21.28 pp | 59 | 179 | 158 |
| Same pre-threshold bank, blind | 191/240 | 10/15 | 107.72 | 0.00 pp | 66 | 197 | 105 |
| Earlier bypass bank, 66,700 rows | 234/240 | 11/15 | 48.91 | +12.92 pp | 59 | 182 | 137 |

With pre-threshold scores, issuing the intended command raised arrivals over blind by +10.00 points (95% interval +4.58 to +15.00), improved order by +21.28 (+15.00 to +27.32), and saved 19.60 decisions (+3.57 to +35.94). The order estimate was positive for every identity and the individual interval excluded zero for 15 of 16. DG4 was the exception. Both raw and blind reached it on 10/15 requests. The raw controller's DG4 order estimate was +13.81 points (−5.24 to +33.33). All 25 missed requests were previously reached from the identical starts with exact route recall. [Replication evidence](replication.json.gz) · [Reachability witnesses](../anchor_routes/native.json.gz)

The pre-threshold controller used the goal-indexed fallback on 785 of 19,160 decisions (4.10%) on development and 701 of 21,149 (3.31%) on replication. The command swaps measure steering by route retrieval and fallback together. The three goal-aware feature arms used the identical fallback rule.

Compared directly with bypass alone, the pre-threshold key gained one arrival again (+0.42 points, −4.17 to +4.58) and changed order by −0.51 points (−3.75 to +3.04). For DG4 it lost four arrivals (−26.67 points, −53.33 to 0.00). The post-threshold controller reached four more goals than the pre-threshold controller on replication after reaching eight fewer on development. The richer key thus supplies little evidence of a general improvement on unfamiliar approaches. For the larger bank, both the amount and composition of exploration differ from this tape-only library. [Replication declaration](fresh_panel.json) · [Earlier larger-bank comparison](../route_feedback/exploration_bank/README.md)

| DG | Development pre-threshold hits | Replication pre-threshold hits | Replication bypass hits | Replication post-threshold hits | Replication blind hits | Replication pre-threshold order (95% interval), pp |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | +12.38 [3.81, 20.48] |
| 1 | 14/15 | 11/15 | 9/15 | 14/15 | 15/15 | +17.62 [2.38, 32.38] |
| 2 | 13/15 | 12/15 | 11/15 | 12/15 | 11/15 | +23.81 [8.57, 37.62] |
| 3 | 15/15 | 14/15 | 14/15 | 14/15 | 14/15 | +30.00 [13.81, 45.71] |
| 4 | 11/15 | 10/15 | 14/15 | 10/15 | 10/15 | +13.81 [-5.24, 33.33] |
| 5 | 15/15 | 14/15 | 14/15 | 15/15 | 13/15 | +25.24 [10.95, 38.57] |
| 6 | 15/15 | 13/15 | 13/15 | 12/15 | 6/15 | +26.67 [11.43, 41.43] |
| 7 | 13/15 | 15/15 | 15/15 | 14/15 | 12/15 | +14.76 [0.48, 29.52] |
| 8 | 13/15 | 13/15 | 14/15 | 13/15 | 6/15 | +29.52 [18.57, 40.48] |
| 9 | 14/15 | 15/15 | 15/15 | 15/15 | 15/15 | +27.14 [17.14, 36.19] |
| 10 | 12/15 | 12/15 | 12/15 | 14/15 | 9/15 | +12.38 [1.90, 22.86] |
| 11 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | +18.10 [8.10, 28.10] |
| 12 | 12/15 | 13/15 | 12/15 | 14/15 | 11/15 | +22.38 [5.24, 40.00] |
| 13 | 13/15 | 15/15 | 14/15 | 15/15 | 11/15 | +30.48 [20.00, 40.48] |
| 14 | 11/15 | 13/15 | 12/15 | 12/15 | 13/15 | +18.10 [1.90, 34.29] |
| 15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | +18.10 [7.62, 28.57] |

## Can these observations predict the next winner after the same action?

We left one discovery reset out at a time, fit each distance on the other 15 resets, and predicted the observed action's successor using one neighbor from a different reset. We required the same current DG/trace code and action. Where available, we also matched the preceding state and action. Of 16,384 transitions, 16,040 had a match, including 12,869 with matched history. The search used only pre-action information. This diagnostic assesses one-step motor transfer under the discovery policy. The native controller retrieves up to 32 neighbors and selects whole routes using the command.

| Held-out transitions with a matching example | Bypass | Post-threshold | Pre-threshold |
| --- | ---: | ---: | ---: |
| All supported actions (16,040/16,384) | 9,312 correct (58.05%) | 9,264 (57.76%) | 9,332 (58.18%) |
| Actual winner changes (6,846/7,005) | 2,742 (40.05%) | 2,734 (39.94%) | 2,755 (40.24%) |
| Actual entries into DG4 (67/68) | 0 | 0 | 0 |

Adding the pre-threshold scores changed overall accuracy by +0.12 percentage points relative to bypass (paired reset-bootstrap 95% interval −0.72 to +1.01). In particular, even when the retrieved example matched the observed action and discrete state, its successor did not predict any of the 67 supported entrances to DG4. This identifies a limit of nearest-example motor prediction and leaves open whether a sequence of observations can reveal the approach. [Predictions and per-reset totals](successor.json.gz) · [Prediction source](predict_successor.py)

## Reproduction

The signed [fit sources](fit.sha256) include the [original derivation](fit_theory.md) under the staged name `theory.md`. The expanded derivation accompanies the native release. The [development declaration](panel.json), [execution manifest](release.sha256) and [analysis manifest](analysis.sha256) bind the staged files, including the three native libraries. In the NEMO2 analysis allocation, `visual_route_fit_20261201_r1` holds the signed banks and `visual_routes_20261201_r1` holds the command trials and full trajectories. The pose-based field scorer uses the same independent atlas as the earlier route tests. A DG hit means the requested unit won on a visited observation. Independent atlas entries record visits to mapped physical fields, and unknown-bin counts describe where physical coverage was incomplete.

The [paired scorer](../route_feedback/score.py) accepts the complete native packet and the earlier replacement-bank packet. For development, use candidate `visualroute_raw`, controls `visualroute_rectified visualroute_bypass visualroute_blind bank_replacement`, and blocks `16 32`. For replication, use `visualfresh` and `bankfresh` as the respective name prefixes and blocks `48 64`. The [prediction manifest](prediction.sha256) identifies the diagnostic source and its tape loader. The native `visual_successors_20261201_r1/outputs/rows.npz` file retains each held-out action, the three predictions and their source rows.
