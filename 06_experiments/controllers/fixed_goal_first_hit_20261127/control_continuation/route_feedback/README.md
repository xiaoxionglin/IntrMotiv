# What went wrong when a stored route failed to transfer?

On the original ordered-recall controller's eight DG4 misses, all eight targets were reachable within the deadline. In each case another executed controller reached DG4 after being given that command from the very same reset. Seven of the failed paths encountered all fifteen other DGs. Across those eight misses, 914 retrievals selected a stored sequence, 259 used the fallback, and 1,789 actions came from memory. Each of the 914 selected sequences predicted DG4 by the remaining deadline. Each therefore had a winner mismatch before or at its endpoint. This conclusion is conditional on the observed timeout. It says nothing about whether memorizing that mismatch will help on the next retrieval. [Derivation and registered test](protocol.md) · [Per-start witnesses](diagnose.py)

## Repeated failures explained part of the behavior

We replayed all 15 initially absent DG4 requests with an observer that recorded the origin and library index of failed routes. All 15 native action, pose and DG sequences reproduced the original controller exactly. On the eight misses, **105 of the 914 selections** returned to an already failed route from the same observable origin and command. The rest were first attempts at that origin–route combination. The observer registered 913 mismatches before the next action was chosen, including 55 on the predicted endpoint step. One remaining mismatch fell on the final action and had no subsequent decision. [Verified native outcomes and counters](native.json.gz)

We then gave the agent a per-request memory of failed routes. If its preferred route had already failed from this observable origin, it tried the next admissible route and used the original fallback when necessary. In a toy with a stable hidden motor mapping this raised arrivals from 2/4 to 4/4. When failure changed the hidden mapping, the same rule reduced arrivals from 4/4 to 2/4. The sensory key alone cannot tell these situations apart. In the held-out one-action replay check, after a matched first move, remembering a mismatch changed 38/1,316 next actions for DG4. [Toy cases](toy.json) · [Held-out replay check](replay.json) · [Controller](feedback.py)

| Native controller on 16 unfamiliar starts | All arrivals | DG4 | Mean decisions including misses | Command-order advantage |
| --- | ---: | ---: | ---: | ---: |
| Ordered route recall | 231/240 | 7/15 | 49.43 | +11.04 pp |
| Skip previously failed routes | 232/240 | 7/15 | 45.86 | +11.34 pp |
| Original matched goal-blind cycle | 228/240 | 6/15 | 63.72 | 0.00 pp |

The modified controller eliminated all exact failed-route retries on its DG4 paths. It rescued two original misses and lost two original successes. Five starts reached DG4 under both and six under neither. DG4 order increased from +17.14 to +20.00 percentage points, with paired change +2.86 [−2.86, +10.48]. DG4 arrival was unchanged, with a paired interval of −26.67 to +26.67 points. All fifteen other identities reached 15/15. Across all commands the ordering change was +0.30 points [−3.15, +3.72]. These are 95% intervals resampling complete starts. The prespecified DG4 improvement condition for an independent replication was unmet. [Matched scoring](score.py)

The feedback paths entered an independently mapped field of the requested identity on 56/240 requests, crossed unsurveyed bins on 219, and traversed 137 distinct DG transitions. For DG4, mapped entry remained 6/15. These are learned-identity outcomes from a single donor and map. [Earlier matched atlas and controls](../ordered_routes/README.md)

## What the replay says about alternatives

Exact same-state sensor matches to an immediate DG4 witness flagged 803 held-out randomized opportunities. In the 145 where the suggested action was actually executed, none entered DG4. All four observed randomized DG4 entries were outside the trigger. A separate ranking experiment made the retrieved first successor much more predictable, increasing one-action agreement from 40.46% to 72.31%. It favored routes predicting an unchanged winner and reduced actual 16-step arrival under subsequent collector actions from 32.23% to 28.40%. Neither proxy established an improvement in repeated goal-directed action. [Immediate witnesses and their support](affordance/README.md) · [Successor validation and controls](../successor_validity/README.md)
