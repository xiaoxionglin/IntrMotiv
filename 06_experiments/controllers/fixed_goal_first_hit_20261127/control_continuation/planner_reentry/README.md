# Returning to the planner during an unfamiliar route

Giving the planner a second 64-decision turn raised the command-order advantage from **11.61 to 12.95 percentage points**, while arrivals fell from **223/240 to 221/240**. DG4 improved from 7/15 to 10/15, rescuing five former misses and losing two former successes. DG2 fell from 14/15 to 11/15. On these starts the change supplies a small steering gain and leaves several goals with weaker arrival. [Executed comparison and provenance](native.json.gz)

The policy planned for 64 decisions, recalled exploratory actions for 64, then planned for 64 and recalled for the final 64. It reused the same frozen detector, action table, exploratory routes, input features, action set and deadline. In the toy, recall escaped an aliased dead end, after which returning to the planner selected either requested exit (2/2 versus 0/2). The native trials used the same single C05 donor and 16 start blocks that motivated the test, with no additional reward-free collection or fitting. [Derivation and frozen comparison](protocol.md) · [Toy implementation](toy.py)

| Policy | Arrival by 256 | Mean decisions including misses | Requested-before-rival change | DG4 arrival |
| --- | ---: | ---: | ---: | ---: |
| Original planner followed by continuous recall | 223/240 | 79.72 | +11.61 pp | 7/15 |
| Return to the planner at decision 129 | 221/240 | 82.60 | +12.95 pp | 10/15 |
| Same schedule, blind to the request | 214/240 | 80.15 | 0.00 pp | 8/15 |

The new goal-aware policy gained nine arrivals and lost eleven relative to continuous recall. Its paired arrival difference was −0.83 points [−3.75, +2.08], mean time increased by 2.88 decisions [0.59, 5.12], and requested-before-rival order improved by 1.34 points [0.06, 2.62]. Against its matched blind version, the arrival advantage was +2.92 points [−5.42, 13.75]. Intervals resample the 16 complete start panels. Goal-specific numbers are exploratory. DG2 and DG7 retained negative ordering effects.

**What can a late switch change?** If every outstanding goal could be reached on decision 129, the overall ordering advantage would reach at most 19.29 points on these fixed prefixes. This optimistic bound assigns the chosen target first place in every remaining unresolved comparison. Any rival observed earlier has already determined that pair's order. DG7's ceiling was only +5.24 points. A larger improvement for that goal requires changing decisions before the switch. [Scoring and prefix-bound calculation](score_result.py)

The original 512 paths included 32 initially satisfied commands. Of these 512, 412 stopped by decision 128 and were imported from their signed native records. All 55 remaining goal-aware and 45 remaining blind paths were rerun under the new rule. Their first 128 actions and all recorded DG and pose samples through the switch matched the original paths exactly. All blind commands followed a common path up to their respective stops. There were no unresolved outcomes. Native atlas scoring found mapped entries on 58/240 goal-aware paths (55/240 with continuous recall) and 67/240 blind paths. Goal-aware paths covered 152 distinct directed winner transitions and 207/240 crossed unsurveyed bins. DG4's 15 requests included six paths with a mapped entry and all 15 crossed unsurveyed bins. [Verification code](export.py)

## Every requested identity

| DG | Return-to-planner arrivals | Matched blind arrivals | Return-to-planner ordering effect |
| --- | ---: | ---: | ---: |
| 0 | 15/15 | 15/15 | +6.19 pp |
| 1 | 14/15 | 13/15 | +20.00 pp |
| 2 | 11/15 | 13/15 | -1.43 pp |
| 3 | 15/15 | 14/15 | +23.33 pp |
| 4 | 10/15 | 8/15 | +21.90 pp |
| 5 | 15/15 | 14/15 | +21.90 pp |
| 6 | 14/15 | 12/15 | +13.33 pp |
| 7 | 13/15 | 14/15 | -3.81 pp |
| 8 | 15/15 | 12/15 | +18.10 pp |
| 9 | 15/15 | 15/15 | +19.52 pp |
| 10 | 14/15 | 13/15 | +16.19 pp |
| 11 | 15/15 | 15/15 | +9.05 pp |
| 12 | 14/15 | 14/15 | +12.38 pp |
| 13 | 11/15 | 14/15 | +5.24 pp |
| 14 | 15/15 | 13/15 | +9.52 pp |
| 15 | 15/15 | 15/15 | +15.71 pp |
