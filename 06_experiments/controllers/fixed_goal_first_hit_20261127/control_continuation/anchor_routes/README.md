# Choosing a witnessed route after reward-free exploration

The controller records which actions took it from a recognizable start to each DG winner. Once the goal is given, it retrieves the shortest sequence it actually observed for that goal. The recognizer uses the frozen CA3 and sensory vector. The route table stores actions and expected DG winners. There is no neural fitting. A user can request any DG identity; this version needs previous exploration at the query origin. [Frozen native protocol](protocol.md) · [Controller](routes.py)

## Native result

From 16 separately explored starts, the route table reached **240/240** requested DG identities within 256 decisions. The matched blind controller reached **213/240** using the same exploration library. DG4 was reached on **15/15** requests with selection versus **8/15** on the blind route. Changing the command improved requested-before-rival order by **40.77 percentage points** [37.62, 44.11], and by **62.86 points for DG4**. All sixteen goals and all sixteen starts had positive ordering effects. Intervals resample complete start panels 20,000 times and are conditional on this donor and map. [Verified native outcomes and scheduler receipts](native.json.gz)

| Policy at the same starts | Arrivals by 256 | Mean decisions including misses | Median decisions including misses | Requested DG first among new identities |
| --- | ---: | ---: | ---: | ---: |
| Select the shortest witnessed route to the requested DG | 240/240 | 44.94 | 24 | 38/240 |
| Replay the tape with greatest DG coverage for every command | 213/240 | 94.68 | 59 | 16/240 |

The goal input saved 49.74 decisions on average [39.68, 60.83] and raised arrival by 11.25 points [8.33, 14.58] against the matched blind control. The chosen policy reproduced the recorded actions and DG winner sequence on all 240 noninitial paths, including the final step. The blind checks verified all 240 prefixes as well. Each policy also received 16 already-present requests, recorded separately. The original corrected planner reached 169/240 on these same starts.

Exploration required 71 goal-blind tapes, four to seven per start, totaling 18,176 decisions plus 5,605 decisions to restore exploration prefixes. All 240 noninitial source–goal pairs were witnessed before any query. The policy used no query-time reset. Its lookup key was the pre-command CA3 and sensory vector. The native selector stored 10,785 primitive actions across its 240 shortest prefixes. The broader repeatable-start experiment that supplied a learned fallback also reached 240/240 on a different group of starts. [Earlier panel](../landmark_evidence/README.md)

A winner was enough to end a query. An independently mapped physical field for the requested DG was entered on 43/240 selected paths versus 71/240 blind paths; respectively 157 and 197 paths visited unsurveyed bins. The shorter selected paths contained 124 distinct directed winner transitions versus 126 for blind. For DG4 specifically, the selected routes reached the winner on 15/15 trials in a mean of 44.8 decisions, yet none of those 15 paths entered a mapped DG4 component. The broad blind tour reached the winner on 8/15 and entered a mapped DG4 component on 8/15, with mean time 199.5 counting misses. These data establish selection of a learned visual identity. They leave the choice of a particular physical field unresolved.

## Why exploration needs different routes

In the seven-position ring with two hidden motor mappings, stopping exploration as soon as every goal had been seen yielded 84/84 arrivals and zero command-order benefit. The same tape provided the path to every goal. Collecting at least four independent tapes gave the agent alternatives. It still reached 84/84, and changing the command improved requested-before-rival order by 52.38 percentage points. A blind tape reached 84/84 with zero order effect. Merging opposite approaches under one origin key reduced the effect to 5.24 points. [Executable toy](toy.py) · [Toy outcomes](toy.json)

## All sixteen commands

| Requested landmark | Selected arrival | Blind arrival | Selected command-order advantage |
| --- | ---: | ---: | ---: |
| DG0 | 15/15 | 15/15 | +34.76 pp |
| DG1 | 15/15 | 14/15 | +39.52 pp |
| DG2 | 15/15 | 12/15 | +37.14 pp |
| DG3 | 15/15 | 15/15 | +40.95 pp |
| DG4 | 15/15 | 8/15 | +62.86 pp |
| DG5 | 15/15 | 13/15 | +37.62 pp |
| DG6 | 15/15 | 12/15 | +41.90 pp |
| DG7 | 15/15 | 15/15 | +45.24 pp |
| DG8 | 15/15 | 12/15 | +40.95 pp |
| DG9 | 15/15 | 15/15 | +39.05 pp |
| DG10 | 15/15 | 10/15 | +34.76 pp |
| DG11 | 15/15 | 15/15 | +27.14 pp |
| DG12 | 15/15 | 14/15 | +43.33 pp |
| DG13 | 15/15 | 15/15 | +32.38 pp |
| DG14 | 15/15 | 13/15 | +47.14 pp |
| DG15 | 15/15 | 15/15 | +47.62 pp |
