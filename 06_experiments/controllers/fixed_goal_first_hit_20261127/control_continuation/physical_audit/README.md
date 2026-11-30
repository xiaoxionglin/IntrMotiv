# Does a command steer the agent to a place?

Issue a goal and a competitor from identical physical and recurrent histories. Reuse the original C05 half-peak activity atlas determined from the independent 10,001-observation panel. For every requested DG identity, accept any of its mapped components. A controller that selectively exposes a visual cue by changing heading can steer DG winners without travelling toward their mapped regions.

## Measures fixed before new native execution

- **Physical entry.** Apply the original physical-crossing scorer to the two paths. Only observed poses count. Retain starting inside, overlap, unvisited bins, missing poses, physical terminals and missing requests. Compare which mapped footprint appeared first before the shorter of the two path end times. Report partial-identification bounds, source-cluster intervals, both absent at the start, every target, and complete denominators. Unassessed bins have unknown physical membership. A sample at time zero is never evidence of travel. [Existing protocol](../../multifield_command/physical_crossings/design.md)
- **Physical approach.** At that same common time limit, calculate the closest approach so far to the target's pre-existing mapped footprint in raw XY world units. Distance is Euclidean point-to-rectangle over all occupied bins containing any component of that target. Report the competitor-command distance minus the target-command distance, including zero for identical paths or for starts inside the mapped target. This describes proximity to the recorded footprint. Walls, unobserved fields and teleportations can affect it. Report the paired mean with counts of observed/missing pairs, conservative map-entry bounds for the separate entry measure, and a sensitivity subset with neither footprint occupied initially and no observed jump above the established 250-unit convention within the shared interval.
- **Turning and translation.** For each noninitial winner hit, check whether XY remained exactly constant throughout the sampled path while yaw changed, then check the less restrictive case where only the last observed step had unchanged XY and changed yaw. Use the wrapped change in yaw (degrees). A head turn after an earlier walk is a different category from a whole route spent turning at the same position. Report exact stillness separately and describe very small translations through the continuous maximum XY displacement from the start in raw world units. A pure-yaw visual hit is valid detector control. A travel claim additionally requires translation toward the mapped field or observed noninitial entry. Decision-time poses can miss between-sample movement.

The pilot uses fresh starts at sources 0 and 8, one repeat each. Its 30 noninitial requests and 420 directed order comparisons per policy are a qualification panel. Analyze all 16 sources and three repeats separately in the historical and independent cohorts when the full packets are available. Distinct commands can stop at different times, so all route comparisons use equal within-pair opportunity. Report effects for the one-step, planned and command-blind policies separately. Two pilot sources, one learned donor and one fit limit inference. Positive winner FIRST alone leaves physical steering unresolved.

The saved 100k randomized exploration transitions contain core vectors, actions, DG and terminal flags but no XY/yaw arrays. Existing evaluation first-event tables have starting and winner poses for the previous policies. They permit exact last-step movement classification only when the winner occurred at the first decision. For longer paths, endpoint coincidence cannot rule out an excursion. Packet-based scoring uses the full decision-time path.

## Historical first-decision arrivals

All 13 first-decision PPO hits, all seven finite-horizon hits, and all 13 stationary hits had different XY endpoints from their start. No first-decision hit was confirmed in a mapped target field. At the winner, the respective counts in surveyed bins outside the target footprint were 8, 6 and 10. The remaining 5, 1 and 3 endpoints were in unassessed bins. This small subset does not establish the motion leading to later hits. The native motor interface couples turns with forward movement, and a collision can suppress translation. [Historical result and source hashes](historical.json) · [Action interface](../../../../../hpc_runs/first_hit_control/native_smoke.py)

Native tests completed all five first actions at four historical starts. The two DG4 resets gave the planner identical inputs yet required different actions to reach DG11 within one decision. The two DG14 starts had distinguishable trace contexts and also required different actions. Only three of the 48 starts occupied a mapped component of their active landmark, and none of the start pairs spanned two known components of the same DG. [Verified outcomes, one-step ceiling and physical limits](branch_conflicts.md)

## Running a sealed pilot or full cohort

Use the repository's desktop Python for offline scoring. No local DMLab import or installation is required. Set `physical_source` to the extracted native release or its NEMO workspace path, and `physical_atlas` to the independently pinned original common-panel `place_fields.npz`. Retain the sealed starts and all command receipts. The scorer reads each trajectory once for this analysis and requires every declared packet, including explicit missing-start records. It verifies the packet and atlas hashes. [Packet worker](../native/worker.py) · [Audit implementation](score.py)

```bash
study=06_experiments/controllers/fixed_goal_first_hit_20261127
PYTHONPATH=. /home/xiaoxiong/miniforge3/envs/SF_git/bin/python \
  "$study/control_continuation/physical_audit/score.py" --root "$physical_source" \
  --field-audit "$study/runtime/field_reuse_audit.json" --field-npz "$physical_atlas" \
  --cohort fresh --phase pilot --output /tmp/intrmotiv-physical-pilot.json
```

The full invocation uses `--phase full` with either `--cohort original` or `--cohort fresh` and a fresh output path. For the full native cohort, stage `score.py`, `test_score.py`, `run_nemo.sh` and their `sha256sum` manifest (`files.sha256`) in a separate analysis directory under the allocated study workspace. The [CPU job](run_nemo.sh) loads the original verified trace and crossing releases, checks the focused regression, and consumes the native packet directory passed as its third argument.
