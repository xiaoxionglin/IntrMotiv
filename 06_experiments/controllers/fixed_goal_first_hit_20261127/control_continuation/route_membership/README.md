# When should the agent stop following a recorded route?

Checking the current sensory neighborhood reached **235/240** requested DG identities on each of two DMLab panels. Continuing the stored route reached **234/240** on each. On the replication panel, the new rule reached **DG4 on 13/15** starts, versus **11/15** for the original rule and **6/15** for its matched blind control. The requested goal preceded a rival 14.43 percentage points more often when its command was issued instead of the rival's (95% start-bootstrap interval +9.05 to +20.15). The blind effect was zero. This demonstrates steering toward learned DG identities on these starts. The small gain over the existing goal-aware controller remains uncertain. [Development outcomes](native.json.gz) · [Replication outcomes](replication.json.gz)

On a third panel consisting of the 16 unselected random-move interiors, this rule reached **243/250** versus **235/250** for its matched blind control. The requested-before-rival advantage was **+16.86 points** [12.42, 21.36]. Asking for DG4 increased its order by **+34.17 points** [17.77, 51.01]. Its 13/16 arrivals matched uniform walking. [Complete unscreened interior test](prospective/all_goals/README.md)

The original controller follows a recorded sequence of actions until the observed DG winner differs from the one recorded during exploration. The proposed change uses a second signal already available to the agent. If the winner still agrees, it asks whether the next stored step would still qualify as one of the 32 nearest sensory matches for the current state and recent action history. If the distance exceeds that neighborhood's radius, the agent looks up a route again. Equal distances keep the current route. When the discrete history has no comparable row, the agent retains its usual winner check. This adds no fitted parameter or sensory channel. [Controller](membership.py) · [Frozen comparison](protocol.md)

## Development DMLab panel

All sixteen commands were issued from each of sixteen previously examined starts on the frozen C05 donor and map. The sixteen commands already satisfied at time zero are counted separately for each controller, leaving 240 commands requiring movement. Every such trial had an observed arrival or a complete 256-decision timeout. The order effect measures how much more often a DG preceded a rival when their commands were swapped at the same start. Each blind controller followed identical actions, poses and DG observations under different nominal commands through their shared prefix.

| Lookup and command | Arrivals | DG4 | Mean decisions including misses | Command-order effect | Mapped target field entries | Paths in unsurveyed bins | Distinct DG transitions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stored route, chosen goal | 234/240 | 10/15 | 50.25 | +15.60 pp | 56 | 211 | 133 |
| Neighborhood check, chosen goal | 235/240 | 11/15 | 53.39 | +15.77 pp | 47 | 206 | 131 |
| Stored route, blind cycle | 222/240 | 7/15 | 68.04 | 0.00 pp | 60 | 208 | 119 |
| Neighborhood check, blind cycle | 215/240 | 5/15 | 75.95 | 0.00 pp | 63 | 217 | 117 |

The new goal-aware controller reached four requests the original missed and lost three the original reached. For DG4 the corresponding counts were three and two. Arrival improved by 0.42 percentage points across goals (paired 95% start-bootstrap interval −1.25 to +2.08) and by 6.67 points for DG4 (−20.00 to +33.33). The change in all-goal ordering was +0.18 points (−3.15 to +3.63). DG4 still missed at four starts. DG13 missed at one. Both controllers hit all fifteen requests for each of the other fourteen identities. The mapped-field column counts a visit to any previously mapped half-peak field of the requested identity. The winner test also recognizes that identity in unsurveyed regions. [New paths, physical audit and scheduler receipts](native.json.gz) · [Matched original outcomes](../route_feedback/exploration_bank/native.json.gz)

On the new goal-aware paths, 4,960 of 5,846 continuation checks had a comparable discrete group. Of those, 1,215 fell outside the sensory radius. The resulting fresh lookup changed the next action on 505 occasions. The other 886 checks lacked a comparable group. On the blind paths, 7,038 of 8,383 checks were comparable, 1,592 were outside, and 801 changed the next action. These counters include repeated decisions on the same trajectory and measure exposure to the intervention. [Controller counters](native.json.gz)

## Replication on sixteen different starts

The development result met the registered criterion for repeating the comparison on blocks 48–63. Each controller again had 256 issued requests, including sixteen initially satisfied, and 240 noninitial requests with known outcomes.

| Lookup and command | Arrivals | DG4 | Mean decisions including misses | Command-order effect | Mapped target field entries | Paths in unsurveyed bins | Distinct DG transitions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stored route, chosen goal | 234/240 | 11/15 | 48.91 | +12.92 pp | 59 | 182 | 137 |
| Neighborhood check, chosen goal | 235/240 | 13/15 | 48.68 | +14.43 pp | 53 | 173 | 139 |
| Stored route, blind cycle | 230/240 | 9/15 | 65.35 | 0.00 pp | 57 | 193 | 110 |
| Neighborhood check, blind cycle | 227/240 | 6/15 | 60.03 | 0.00 pp | 59 | 194 | 117 |

The new goal-aware controller gained five arrivals and lost four on the same starts. Its paired arrival change was +0.42 points (95% interval −2.50 to +2.92) and its order change was +1.52 points (−2.53 to +5.42). For DG4 it gained three arrivals and lost one, a +13.33-point change (−13.33 to +40.00). Asking for DG4 increased its chance of preceding a rival by 37.14 points (+21.90 to +51.90) within the new controller. DG4 paths reached a mapped DG4 field on 3/15 trials, compared with 5/15 for the original goal-aware controller, and 11/15 crossed unsurveyed bins under each rule. A recognized DG identity can have several fields. [New native outcomes](replication.json.gz) · [Original matched outcomes](../route_feedback/exploration_bank/replication.json.gz)

All five remaining misses had previously executed routes from exactly the same physical starts. DG4 missed at blocks 50 and 57. DG12 missed at 55, DG1 at 57, and DG10 at 59. An exact-start controller given reward-free exploration from those starts had reached the five requests in 71, 6, 10, 100 and 243 decisions respectively. This establishes reachability for those five failures. The new controller also recovered the original DG13 miss at block 58 and the original DG1 miss at block 59. [Exact-start reachability witnesses](../anchor_routes/native.json.gz)

Of 5,326 continuation checks under the new goal-aware controller, 4,509 had a comparable group, 1,061 fell outside its radius and 474 changed the next action. The blind controller recorded 6,073 checks, 5,050 comparable groups, 1,045 outside and 469 changed actions. Across both native panels, the neighborhood check reached 24/30 DG4 requests versus 21/30 for the original goal-aware rule. Gains and losses across matched requests leave uncertainty about the size of the benefit on other starts or maps. [Replication counters and job receipts](replication.json.gz)

The development run script and shared collector and physical analysis match Git commit `2418654e`. Replication sets the first block to 48 and extends the accepted study path and analysis group for those jobs. The membership rule, bank, goal detector and budget are identical across panels. [Development release](release.sha256) · [Development analysis](analysis.sha256) · [Replication release](replication_release.sha256) · [Replication analysis](replication_analysis.sha256)

## When can changing the action help?

In a two-turn toy, the first move led to the same visible landmark under either of two hidden motor mappings. When the sensory change at the fork also signaled a reversal of the motor mapping, looking up a route again rescued all four requests. When only the sensory cue changed, the same intervention lost all four. Accurate detection of a changed observation can therefore produce an incorrect action. Each cell below contains arrivals out of four followed by the command's effect on target-before-rival order, in percentage points. [Derivation](theory.md) · [Executed toy](toy.json)

| Observation at the fork | Continue the stored route | Check its sensory neighborhood | Matched blind check |
| --- | ---: | ---: | ---: |
| Cue and motor mapping stable | 4/4, +100 | 4/4, +100 | 2/4, 0 |
| Cue and motor mapping both change | 0/4, −100 | 4/4, +100 | 2/4, 0 |
| Cue changes while motor mapping stays stable | 4/4, +100 | 0/4, −100 | 2/4, 0 |

## Do sensory deviations predict a wrong next winner?

The held-out DMLab replay supplied 1,367 origins at which two consecutive actions were randomized and both outcomes were observed before a terminal. We replayed each noninitial command through the first action and kept it when that action matched the recording, the predicted first winner agreed, and the route still had a step to execute. The resulting 1,577 command-specific continuation opportunities came from 339 distinct origins across the replay. One origin can contribute to several commands. The diagnostic used the original 66,700-row library. The subsequent native comparison used its same-size replacement, which includes more DG4 entries. [Replay audit and hashes](drift.json) · [Bank composition](../route_feedback/exploration_bank/bank.json)

| Next stored row versus live observation | Continuation opportunities | Matched second actions | Distinct origins of matched actions | Wrong next winner |
| --- | ---: | ---: | ---: | ---: |
| Same discrete history, inside sensory radius | 1,123 | 179 | 67 | 89/179 (49.7%) |
| Same discrete history, outside sensory radius | 244 | 65 | 31 | 55/65 (84.6%) |
| Different discrete group | 210 | 42 | 17 | 7/42 (16.7%) |

The outside-minus-inside difference was +34.9 percentage points, with a 95% episode-bootstrap interval of +15.0 to +52.7 across 37 held-out episodes. DG4 contributed only three scored outside cases and ten inside cases. Looking up the route again changed the proposed action on 81 of the 244 outside opportunities. Where the recorded second action agreed with continuing, 18/65 encountered the requested DG within sixteen subsequent decisions. Where it agreed with the fresh lookup, 21/60 did. Each group had one unresolved future, and the groups contain partly overlapping observations. Subsequent actions came from the exploration policy. Goal arrival under repeated use of the new controller requires a native trial. [Diagnostic implementation](drift_audit.py)
