# Goal requests at ordinary resets and after sixteen random actions

On new reset seeds, changing the requested DG steered the agent toward that identity in both start conditions. After 16 random actions, it also increased the overall chance of arrival by the deadline. DG4 remained the hardest goal after movement. It arrived on **9/16** requests, versus **5/16** when the controller ignored the command. At reset, DG4 was already active on every trial. [Certified native outcomes, field audit and receipts](native.json.gz)

| Start at command | Ordered route arrivals | Blind route arrivals | Mean decisions, ordered / blind | Paired arrival gain, percentage points (95% interval) | Command-order advantage, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary reset | 236/240 | 233/240 | 50.73 / 62.34 | +1.25 [−1.67, +5.00] | +10.45 [+5.48, +15.57] |
| After 16 random actions | 240/250 | 228/250 | 61.38 / 67.56 | +4.80 [+1.19, +8.54] | +12.49 [+5.66, +18.48] |

Across each set of 16 seeds, the blind controller followed identical actions and observations on every shared prefix across commands. Its order advantage was zero in both conditions. At reset the goal-aware controller gained seven arrivals and lost four relative to blind. After the random actions it gained seventeen and lost five. Every assigned start was attained, every command was issued, and all misses exhausted the 256-decision deadline. The two policies produced 1,024 command trajectories including initially satisfied requests. [Native records and per-seed scores](native.json.gz)

A separately sampled uniform random walk reached 122/240 eligible identities at reset and 130/250 after the 16-action prefix. DG4 was unusual: random walking reached it on 13/16 interior paths, versus 9/16 under the original goal-directed controller. The follow-up sensory check reached 13/16 there as well. [Uniform-action benchmark](uniform/README.md) · [Sensory-check test from the same interiors](../../route_membership/prospective/README.md)

## What the two start conditions measure

For each of 16 new environment seeds (72500–72515), the agent received every DG command directly at reset and again after a prespecified sequence of 16 uniformly sampled primitive actions. The sequence was drawn before observing the environment. The two starts share a reset seed. Neither start was screened for a particular winner, so the design also includes observations where all DG units are silent. All commands received a budget of 256 decisions after issuance. [Prospective protocol](protocol.md) · [Start acquisition](starts.py)

At reset, all 16 observations activated DG4, despite having 16 distinct physical poses and observation/recurrent signatures. This yielded 240 commands requiring movement and 16 DG4 requests already satisfied. There was no opportunity to test navigation *to* DG4 from these reset observations. After the 16 actions, ten observations were silent, two activated DG11, two activated DG15, one activated DG0, and one activated DG10. These 16 interior poses and signatures were also distinct. The interiors supplied 250 noninitial requests, including all 16 requests for DG4.

The controller uses the frozen seed-99 C05 detector and a bank of 66,700 reward-free transitions. It retrieves a route witnessed to reach the requested DG, prioritizing routes with fewer previously unseen rivals before the target. Retrieval uses the current DG and trace state, a sensory observation, and at most one preceding post-command state and action. The matched blind controller uses the same bank and follows an internal cycle of targets independent of the command. The physical and recurrent state are restored before each trial, and each set of blind trajectories is checked for identical actions, poses and DG observations along its common prefix. [Frozen controller panel](panel.json) · [Native actor](act.py) · [Trajectory and field verification](verify.py)

Arrival means that the requested DG becomes the positive winner at least once by the deadline. The order effect measures how much more often it beats a rival when requested than when the rival is requested from the same start. Times include misses at the full deadline. The independent physical atlas counts entry into any mapped component of the requested identity, and records passage through unsurveyed regions separately. Both start conditions concern a single frozen checkpoint and map. Sampling intervals resample complete reset seeds within each condition.

## Which destinations were reached?

Each cell gives goal-aware arrivals, blind arrivals and the number of eligible starts. The order columns give the goal-specific change in percentage points when the request is switched. The sole destination without a same-start reachability witness was DG4 after the random prefix from seed 72515. Every other eligible start–goal pair appeared on at least one executed trajectory across the two policies and all commands. This gives **240/240** witnessed noninitial pairs at reset and **249/250** after the prefix. All remaining misses were failures to reach destinations known to be accessible. After the panel was locked, eight independent uniform-action paths from that exact seed-72515 interior each reached DG4, in 64–207 decisions. This establishes that all **250/250** noninitial interior pairs were reachable, while preserving the original controller outcomes and the **249/250** witnesses available in the prospective panel. [Additional goal-free trajectories](witness/native.json) [Per-start coverage and goal-specific outcomes](native.json.gz)

| DG | Reset ordered / blind / eligible | Reset order | After 16 actions ordered / blind / eligible | After 16 actions order |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 15 / 16 / 16 | −0.4 | 15 / 15 / 15 | +13.8 |
| 1 | 16 / 16 / 16 | +8.9 | 16 / 16 / 16 | +12.7 |
| 2 | 16 / 15 / 16 | +8.5 | 16 / 16 / 16 | +3.1 |
| 3 | 15 / 16 / 16 | +8.5 | 16 / 15 / 16 | +18.6 |
| 4 | 0 eligible (16 already present) | — | 9 / 5 / 16 | +31.2 |
| 5 | 16 / 15 / 16 | +9.4 | 15 / 14 / 16 | +10.7 |
| 6 | 16 / 16 / 16 | +10.3 | 16 / 16 / 16 | +6.9 |
| 7 | 16 / 16 / 16 | +9.8 | 15 / 14 / 16 | +11.4 |
| 8 | 16 / 16 / 16 | +8.5 | 16 / 15 / 16 | +9.8 |
| 9 | 16 / 16 / 16 | +11.2 | 16 / 16 / 16 | +23.1 |
| 10 | 16 / 15 / 16 | +19.2 | 15 / 13 / 15 | +18.0 |
| 11 | 16 / 16 / 16 | +12.5 | 14 / 14 / 14 | +18.9 |
| 12 | 15 / 15 / 16 | +12.9 | 15 / 14 / 16 | +13.9 |
| 13 | 16 / 14 / 16 | +10.7 | 16 / 16 / 16 | +7.4 |
| 14 | 16 / 16 / 16 | +6.7 | 16 / 15 / 16 | −0.4 |
| 15 | 15 / 15 / 16 | +20.1 | 14 / 14 / 14 | +0.5 |

For DG4 after the prefix, the paired arrival gain was +25.0 percentage points [−6.25, +56.25]. Its command-order advantage was +31.22 points [+11.37, +50.54]. Both intervals resample the same 16 seeds (10,000 draws, seed 261218). Asking for DG4 reliably changed its order on this panel. The interval for the gain in eventual arrivals spans zero. [First-hit times for all rival commands](native.json.gz)

## Physical fields and trajectories

The goal-aware reset paths entered a mapped component of the requested DG on **40/240** trials, versus **57/240** blind. After the prefix, the counts were **47/250** and **52/250**. At reset, 164 ordered paths and 191 blind paths entered unsurveyed bins. After the prefix, 191 ordered and 201 blind paths did so. The spatial FIRST measure asks whether the matched paths entered a mapped target component before a mapped rival component over the duration both paths were observed. On recorded field visits its command effect was +0.06 percentage points at reset and −0.13 after the prefix, with zero for blind in both conditions. Allowing for unknown field visits bounds the effect between −45.45 and +45.39 points at reset and between −53.87 and +54.20 points after the prefix. The observed paths traversed 142 versus 108 distinct directed winner transitions at reset and 138 versus 109 after the prefix, counting transitions to and from silence. These data establish command-dependent navigation to DG identities. Choosing a particular physical component remains unverified. [Physical trajectory scores and atlas provenance](native.json.gz)

The [original prospective release](release.sha256) used the verifier preserved in Git commit `2dfeb31f`. The maintained verifier later gained an optional per-command source argument for the [sensory-check comparison](../../route_membership/prospective/all_goals/README.md). That comparison reverified each reused DG4 trajectory against its original source, start and receipt.
