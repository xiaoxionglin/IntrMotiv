# How often does a random walk reach the requested DG?

Across the same 32 DMLab origins, the goal-aware controller reached the requested landmark on **476/490** noninitial requests (97%). A controller that followed stored routes while ignoring the request reached **461/490** (94%). Uniformly random movement encountered **252/490** (51%). Stored routes therefore account for much of the high arrival rate. Changing the requested landmark also changed which landmark the goal-aware controller reached first. **DG4 after movement was the important exception for arrival.** Uniform movement reached it on 13/16 starts, compared with 9/16 when requested and 5/16 under the blind route controller. [Native uniform paths](native.json) · [Archived command trials](../native.json.gz)

## Arrival, time and steering from matched starts

The ordered controller selects a stored route to the requested DG. The blind controller uses the same bank and follows an internal cycle of goals. Uniform movement draws each primitive action independently from the same five actions. Each comparison uses the same 16 reset seeds. Each seed contributes its ordinary reset and the interior start reached after a fixed prefix of 16 random actions. [Route controllers and prospective cohort](../README.md) · [Uniform-action protocol](protocol.md)

| Start | Noninitial pairs | Arrivals ordered / blind / uniform | Mean decisions ordered / blind / uniform | Ordered minus uniform arrival, pp [95% interval] | Blind minus uniform arrival, pp [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary reset | 240 | 236 / 233 / 122 | 50.7 / 62.3 / 156.2 | +47.50 [+40.83, +54.17] | +46.25 [+39.17, +52.92] |
| After 16 random actions | 250 | 240 / 228 / 130 | 61.4 / 67.6 / 162.7 | +44.00 [+36.80, +51.82] | +39.20 [+31.87, +47.18] |

Times include every miss at the 256-decision deadline. Compared with uniform movement, ordered routes saved a mean **105.45** decisions at reset [87.57, 121.47] and **101.36** after the prefix [86.62, 114.98]. Blind routes saved 93.84 [78.04, 108.86] and 95.19 [77.08, 111.14], respectively. Across matched reset requests, 117 arrived only with the ordered controller and three only with uniform movement. After the prefix, these counts were 117 and seven. [Paired scoring code](compare.py) · [Uniform outcomes](native.json)

To detect steering, switch the requested goal on a restored start and ask how often the switch makes its DG beat a rival. The ordered controller's command-order effect was **+10.45 percentage points** at reset [+5.48, +15.42] and **+12.49** after the prefix [+5.73, +18.43]. The blind paths agreed across command labels on every observed common prefix, giving zero effect. A uniform path is shared across labels by construction, so its order effect is also zero. [Matched command trajectories](../native.json.gz) · [Order and interval calculation](compare.py)

## Which landmarks were common under random movement?

Each entry gives arrivals in the order **ordered / blind / uniform**. Eligibility excludes a request if its DG was already active at issuance. Every ordinary reset began in DG4, so none tested movement to DG4. Six interior starts already activated another DG. [Matched outcome archives](native.json) · [Original command panel](../native.json.gz)

| DG | Reset eligible | Reset arrivals | Interior eligible | Interior arrivals |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 16 | 15 / 16 / 16 | 15 | 15 / 15 / 15 |
| 1 | 16 | 16 / 16 / 5 | 16 | 16 / 16 / 7 |
| 2 | 16 | 16 / 15 / 6 | 16 | 16 / 16 / 6 |
| 3 | 16 | 15 / 16 / 6 | 16 | 16 / 15 / 7 |
| 4 | 0 | — | 16 | 9 / 5 / 13 |
| 5 | 16 | 16 / 15 / 6 | 16 | 15 / 14 / 7 |
| 6 | 16 | 16 / 16 / 6 | 16 | 16 / 16 / 3 |
| 7 | 16 | 16 / 16 / 8 | 16 | 15 / 14 / 4 |
| 8 | 16 | 16 / 16 / 3 | 16 | 16 / 15 / 1 |
| 9 | 16 | 16 / 16 / 15 | 16 | 16 / 16 / 15 |
| 10 | 16 | 16 / 15 / 2 | 15 | 15 / 13 / 6 |
| 11 | 16 | 16 / 16 / 16 | 14 | 14 / 14 / 14 |
| 12 | 16 | 15 / 15 / 3 | 16 | 15 / 14 / 4 |
| 13 | 16 | 16 / 14 / 5 | 16 | 16 / 16 / 7 |
| 14 | 16 | 16 / 16 / 9 | 16 | 16 / 15 / 10 |
| 15 | 16 | 15 / 15 / 16 | 14 | 14 / 14 / 11 |

DG0 and DG11 appeared on every eligible random path. DG8 appeared on only one of 16 interior random paths, while the ordered controller reached it on all 16. These base rates change the interpretation of a high arrival count for an individual identity. [Uniform observations](native.json)

For **interior DG4**, ordered and uniform movement both arrived on eight seeds. Ordered alone arrived on one and uniform alone on five. Both missed on two. The ordered-minus-uniform arrival difference was −25.0 percentage points [−50.0, 0.0]. Mean times including misses were 139.19 decisions ordered, 205.13 blind and 113.69 uniform. The ordered-minus-uniform time difference was +25.50 decisions [−26.31, +77.88]. Switching the request still gave DG4 a +31.22-point order effect [+11.19, +50.95]. The switch moved DG4 earlier relative to competing landmarks, while five of its reachable starts were served by uniform movement alone in this particular comparison. This result pertains to the frozen ordered controller. [DG4 trajectories](../native.json.gz) · [Uniform paths](native.json)

## Physical fields and observed transitions

| Start | Entered a mapped target component, ordered / blind / uniform | Passed through unsurveyed bins, ordered / blind / uniform | Distinct directed winner transitions, ordered / blind / uniform |
| --- | ---: | ---: | ---: |
| Ordinary reset | 40 / 57 / 59 of 240 | 164 / 191 / 175 of 240 | 142 / 108 / 92 |
| After 16 random actions | 47 / 52 / 58 of 250 | 191 / 201 / 135 of 250 | 138 / 109 / 87 |

Atlas entries and exposure to unsurveyed bins are scored up to the requested winner or deadline, including the initial observation. Many such paths cross unsurveyed regions, where target-field occupancy is unknown. The ordered controller had the highest DG arrival rate but the lowest recorded target-component entry at both depths. Navigation to a chosen physical component of a multi-field DG remains unverified. The transition counts include silence as a state and summarize distinct observed edges. Each uniform group contributed 16 full 256-action paths, while each controller contributed 256 command trials per depth with target-dependent stopping. This difference in sampling limits comparisons of graph size. [Independent physical scoring](audit.py) · [Controller field audit](../README.md#physical-fields-and-trajectories)

## Sampling and reproducibility

This post hoc comparison reused the original prospective commands on one frozen checkpoint and map. The uniform reference added **32 actual paths** (8,192 actions). Scoring the first positive DG winner for each of 16 identities along each path yielded 512 projected outcomes. The goal-aware and blind arms each supplied 512 separately issued commands. All origins were restored and all uniform paths ran to the deadline. Excluding 22 initially satisfied requests left the same 490 eligible pairs in every arm. Seed 72515 received its own new stream independent of the earlier eight-tape reachability check. [Uniform protocol](protocol.md) · [Separate reachability check](../witness/native.json)

Intervals are 95% percentiles from 10,000 paired bootstrap draws over the 16 whole reset seeds (bootstrap seed 20261203), preserving the two depths, all DGs and all arms within each draw. With one new random path per origin, these intervals describe variation across the sampled seeds and their paths. Repeated-stream variability at a single origin remains unmeasured by this panel. Reproduce the comparisons with `python compare.py` from this directory. The script authenticates the archived command packet and matches every start receipt and signature. [Scoring code](compare.py) · [Signed native release](release.sha256) · [Verified outcome packet](native.json)
