# Using recent action history to retrieve a route from an unfamiliar start

The strongest unfamiliar-start controller reached 234/240 noninitial requests on each of two panels. All twelve misses had a same-start reachability witness. Blind recall rescued four of the six development misses but lost 16 goals the controller had reached. On the other panel it rescued three and lost seven. At the final 64 decisions the original controller still rescued four of ten unresolved development requests and three of nine on the other panel. Those trials establish that alternative paths existed. They do not measure the effect of switching policies partway through a trajectory. [Matched-start diagnosis](diagnosis.json) · [Earlier controller](../route_feedback/exploration_bank/README.md)

## What changed when retrieving a route

The existing lookup groups stored routes by the current DG and trace state, the preceding state and the last action. We kept the 66,700 reward-free transitions, sensory features, route ranking and deadline fixed. At each new lookup, the candidate first tries to match up to four preceding state-action pairs. A history longer than one edge must recur in at least two recorded episode segments. If that group has no eligible route among its 32 nearest sensory observations, the controller tries a shorter history. Both controllers begin a new command with empty route history. [Implementation](context.py) · [Registered design](protocol.md)

In the small fork, two earlier approaches were indistinguishable by the last edge yet needed opposite turns. Longer history reached 4/4 requests versus 2/4 with one edge when it distinguished those approaches. When a repeated cue reversed its relation to the required action at evaluation, the one-edge policy reached 4/4 and the longer policy reached 0/4. The recurrence requirement rejected a misleading history that appeared on only one tape. Repeated observations alone cannot guarantee that the same action will produce the same result at a new start. [Derivation and executed toy](theory.md)

## Do longer histories predict what the same action will do?

We tested each of the 16,384 added exploration actions using a recorded example from outside its reset. Each fold excluded all four tapes from that reset. Both predictors matched the current state and observed action, then chose the nearest example in bypass-sensor space. One allowed histories up to one edge and the other up to four, with the same distinct-segment restriction as the controller. Sensory scaling came from the original replay. This diagnostic tests transfer of one observed action. The closed-loop agent instead chooses a whole sequence leading to its requested DG.

| Held-out observed transitions | Supported | One-edge prediction correct | Longer prediction correct | Paired accuracy change, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| All | 16,313/16,384 | 9,400 (57.62%) | 9,053 (55.50%) | −2.13 [−3.01, −1.12] |
| Actual DG winner changes | 6,976/7,005 | 2,839 (40.70%) | 2,607 (37.37%) | −3.33 [−4.18, −2.46] |
| Actual DG4 entries | 68/68 | 0 | 0 | 0.00 |

The longer predictor used at least two edges on 8,549 of 16,313 supported actions. Extra context was frequently available but made factual successor prediction worse on average. Intervals resample whole held-out resets. [Signed bank and per-reset results](prediction.json.gz) · [Prediction audit](predict.py)

## Executed commands in DMLab

| Route lookup | Arrivals by 256 | DG4 | Mean decisions including misses | Command-order effect | Mapped target field entries | Paths in unsurveyed bins | Distinct DG transitions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One-edge, goal-aware | 234/240 | 10/15 | 50.25 | +15.60 pp | 56 | 211 | 133 |
| Up to four edges, goal-aware | 231/240 | 8/15 | 51.37 | +14.61 pp | 50 | 213 | 136 |
| Longer-history bank, goal-blind cycle | 222/240 | 6/15 | 69.39 | 0.00 pp | 57 | 198 | 109 |
| One-edge bank, goal-blind cycle | 222/240 | 7/15 | 68.04 | 0.00 pp | 60 | 208 | 119 |

Longer history rescued five previous misses and lost eight previous successes. Four rescues and six losses were DG4 requests. Its paired arrival change against one edge was −1.25 percentage points (95% start-bootstrap interval −4.58 to +2.08), and its order effect changed by −0.98 points (−7.08 to +5.57). Compared with its own blind control it improved arrival by +3.75 points (+1.25 to +6.67) and order by +14.61 (+9.37 to +19.64). The longer history steered the agent but failed the preregistered promotion rule. The independent random-reset and motor-approach evaluation therefore uses the established one-edge controller and its blind counterpart. [512 newly issued commands and accounting](native.json.gz) · [Archived one-edge controls](../route_feedback/exploration_bank/native.json.gz) · [Independent panel declaration](prospective/panel.json)

During the longer-history goal-aware trials, 3,991 of 6,733 successful lookups used two or more preceding edges. The agent used its fallback for 110 of 12,329 decisions. In the bank, 5,869 length-four contexts appeared in at least two recorded segments and 42,841 appeared in only one. The native result therefore includes frequent use of the proposed mechanism.

Each arm received 256 commands at the same 16 start states. Sixteen commands were satisfied at issuance and all 240 other requests had observed outcomes. The goal-aware longer controller missed seven DG4 requests and one each for DG8 and DG13. Physical coverage uses the same independent atlas as the earlier studies. [Execution manifest](release.sha256) · [Analysis manifest](analysis.sha256)

To reproduce the sealed development sources, take the route worker from commit `aa0bfd42` and the shared collector and physical script from `d2dc4339`. Apply the [two-file source patch](analysis_sources.patch) to those two files with `patch -p1`. The resulting bytes match the analysis manifest. The later prospective evaluation has its own manifests and uses the worker with explicit start-provider support.
