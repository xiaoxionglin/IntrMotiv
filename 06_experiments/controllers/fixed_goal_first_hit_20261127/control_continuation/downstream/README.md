# Does a learned DG request improve physical pickup on the exploration map?

The [frozen visual controller transfer panels](belief_transfer_protocol.md) compare a manager trained on actual reward pickups with reward-independent dispatch of the same worker. The [exact-entry pickup reconstruction](belief_transfer_protocol.md#recover-the-pickup-endpoint-from-the-interrupted-runs) gives 9/192 held-out pickups with the manager and 11/192 with blind dispatch. It combines verified native event logs with completed tail trials. The full trajectory replay audit is pending. The [earlier whole-cell panel](belief_transfer_protocol.md#whole-cell-transfer-result) had 8/192 and 6/192, respectively.

**Matched command follow-up.** The command selected by testing all 16 DGs reached the physical reward on 0/48 fresh resets. Across all commands, at least one reached the reward on 11/48 confirmation starts. [Intervention, matched DG encounters, and physical pickup results](command_panel.md)

**Single-switch follow-up.** Switching to DG8 at decision 64 increased later DG8 encounters from 6/29 to 21/29 on eligible starts. None of the 12 tested switches recovered a reward pickup from a start where every sustained request had failed. [Paired switching results](switch_protocol.md)

The frozen membership controller and its goal-blind counterpart each reached the native location-3 reward on 3 of 96 held-out resets (3.1%). Two resets succeeded under both, one only under the requested-DG policy, one only under the blind policy, and 92 under neither. The paired difference was zero percentage points. With only two discordant trials, the experiment has little precision for comparing these policies (two-sided exact paired test, p = 1).

| Independent manager seed | Training pickups, requested / blind (64 each) | DG selected by requested-DG manager | Held-out pickups, requested / blind (32 each) |
|---|---:|---:|---:|
| 1 | 3 / 4 | 4 | 1 / 1 |
| 2 | 3 / 1 | 11 | 2 / 1 |
| 3 | 2 / 6 | 15 | 0 / 1 |

All three managers selected a single identity throughout evaluation. Each had only two or three positive training trials spread across 16 possible commands. Sparse physical feedback and the one-request-per-reset restriction are concrete limitations. This result cannot distinguish a weak manager estimate from a weak relationship between the available DG identities and the reward site, or assign causality to multifield coding or occupancy shift.

Each arm received 24,576 training decisions and 12,288 evaluation decisions across three manager seeds. We verified identical initial images, poses and orientations across all 288 paired resets and checked the donor actor hash before and after each run. The signed route bank and corrected action table stayed fixed. Pickup was the environment's raw +10 terminal reward. A DG activation, a timeout and a pickup in a subsequent autoreset episode all count as misses for the original reset. Slurm preflight 8983612 used fresh environment instances. Production jobs 8983617–8983622 reused one environment instance per run with independently seeded resets.

The [protocol](protocol.md) gives the estimator, comparator and budget. Extract the [native trial records](native_rows.tar.gz) into an empty directory and run `python score.py DIRECTORY` to reproduce the [paired comparison](score.py). Bulk output is under `first_hit_control_20261127/downstream_loc3_20261202_r1` in the active NEMO2 analysis workspace.
