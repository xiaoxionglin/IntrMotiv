# Observed DG transitions and movement under native commands

On the two screened fresh starts, every noninitial target was observed somewhere among the 15 command-conditioned trajectories under each of the three goal-dependent policies. Giving the target's own command produced 19 of 30 hits for the one-step table, 21 for the planner and 27 for the distilled student. The command-blind policy observed only 13 of these 30 source/target combinations. It reached all 13 on their own command. The matched command-intervention test remains the measure of steering. These counts describe exposure and arrival on the stopped paths. [Table pilot](table_fresh_pilot/summary.json) · [Student pilot](student_fresh_pilot/summary.json)

| Fresh pilot policy | Own hits / issued | Target observed under another command | Distinct adjacent DG-to-DG edges | Silent / observed samples | Visited bins / 361 | Moved in XY on timeout | Median bins per timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Command-blind | 13 / 30 | 13 / 30 | 14 | 2,207 / 4,609 | 43 | 17 / 17 | 20 |
| One-step table | 19 / 30 | 29 / 30 | 50 | 1,505 / 4,557 | 251 | 11 / 11 | 25 |
| Planned table | 21 / 30 | 30 / 30 | 55 | 1,878 / 4,055 | 248 | 9 / 9 | 27 |
| Distilled original head | 27 / 30 | 30 / 30 | 65 | 1,126 / 2,311 | 246 | 3 / 3 | 59 |

All deadline failures changed XY position. The student timed out three times after traversing 41 to 63 bins at the interquartile endpoints. Different routes and stopping times contribute different numbers of samples. The blind controller also repeats a shared path until its requested hit or deadline, so its observation counts include repeated exposure. Each pilot comprises two grounded source histories, 30 initially absent requests, two initially satisfied requests and no censored endpoints.

At observed hit endpoints, the independent C05 half-peak atlas placed 0/13 blind, 0/19 one-step, 3/21 planned and 0/27 student trajectories inside their target's mapped components. Known outside counts were 9, 13, 12 and 23 respectively. The remaining 4, 6, 6 and 4 endpoints had unknown field membership. These endpoint measurements complement the trajectory-prefix field-entry and closest-approach comparisons. [Independent field protocol](../../physical_audit/README.md)

## Counting contract

The analyzer authenticates each command's complete 16-target packet, donor weights and exact-start receipt. It checks the start's seed, primitive prefix, physical position, rotation and the matched initial DG. It calls the canonical trajectory parser to recalculate every DG event and validate action/time alignment, uses the same 19-by-19 spatial binning, and loads the independently pinned C05 field atlas. Each noninitial command contributes its actual stopped trajectory once. Initially satisfied and unavailable histories have explicit counts and do not enter occupancy or graph exposure. Fresh full-cohort output includes the panel whose starting seeds differ from both pilot seeds.

The NPZ files contain the 17-by-17 counts of observed adjacent winner pairs (DG 0–15 and silent index 16), 17 winner occupancies, 19-by-19 physical observation counts with $[y,x]$ axes, and 16-by-16 matrices with source rows and target columns. Source/target entries count declared and issued histories, own hits, and histories with a witnessed target on any command or on a different command from that identical start. Absence of a witness leaves reachability unidentified. Graph edges concatenate within each trajectory only. Observed self-transitions and transitions through silence remain separate from changes between distinct DG winners. Unknown terminal successors do not create edges. [Table matrices](table_fresh_pilot/counts.npz) · [Student matrices](student_fresh_pilot/counts.npz)

For each policy and outcome, the output includes path length, excursion, net displacement, unique spatial bins, distinct DG winners, exact pose stasis, rotation without translation, and single-action counts. Length excludes canonically identified relocations greater than 250 world units. The factual DG graph retains the observed transitions at those discontinuities. [Analyzer](analyze.py) · [Focused tests](test_paths.py)
