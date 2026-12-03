# Physical reward transfer with the frozen visual controller

Test whether a manager can learn to exploit a frozen visual controller on the same DMLab map. The primary panel uses the [exact-entry controller](../occurrence_routes/theory.md#confirm-the-unchanged-endpoint-controller-on-new-resets), which labels each archived transition with its physical endpoint and plans for earlier arrival before the rival field. The earlier whole-cell panel uses the original deadline planner. The C05 seed-99 checkpoint, frozen visual features, reward-free transition graph, belief update, command planner and DG-conditioned fallback come from the [physical-occurrence experiment](../occurrence_routes/theory.md#completed-native-physical-occurrence-panel). The execution policy uses visual observations and its previous action. Privileged training pose is used in the existing archive graph. Runtime pose is recorded for audit.

The manager can select any of the 16 DG identities. Each identity selects occurrence 0 in the prespecified reward-free panel. That convention gives one command per DG without handing the manager a field selector or knowledge of the reward site. The manager issues one command at reset and holds it for the trial. It tries every identity once, then samples independent Beta posteriors from that identity's initial-episode pickup outcomes. During held-out evaluation it chooses the highest posterior mean. It receives no state, coordinate, goal-distance or landmark-hit feedback.

The blind arm uses the exact same frozen worker with a reward-independent internal schedule. Before either phase, each block of 16 commands is a seeded random permutation of the 16 identities. The blind worker therefore retains the visual graph, planning, and action capabilities of the tested controller, but downstream reward never influences its dispatch. The contrast estimates the benefit of learning what to request over uniform dispatch. It does not compare the architecture to end-to-end reward-trained RL.

Three manager seeds (1–3) each have 128 training and 64 disjoint held-out resets, paired by seed, pose, orientation and camera bytes. Each reset spends 128 primitive decisions with action repeat eight. Per arm this is 49,152 training decisions and 24,576 held-out decisions, or 384 training and 192 held-out resets. Both arms continue until the decision budget is spent after early termination, with normal recurrent and belief reset on autoreset. They score only the initial episode. The raw +10 terminal pickup is the endpoint at location 3. The rewarded Lua source differs from the original base map only in the pickup quantity. Region entry, DG activation and later autoreset pickups are diagnostics or excluded.

The no-reward parity job checks exact action, DG winner, pose and fallback traces for both archived occurrences of DG4 and DG13 from reset 847000. The rewarded smoke tests then verify budget and matching starts. The aggregate enforces complete denominators, manager replay, blind scheduling, matched starts and trajectory identity when arms happened to issue the same request. It reports paired physical outcomes and variation across fitted seed pairs, training pickups and issued commands, plus canonical-region arrival, occupancy coverage and graph-fallback diagnostics. Existing field and graph evidence is in the [controller study](../occurrence_routes/theory.md).

## Exact-entry panel

This panel uses the same reset seeds, location-3 Lua level, manager, blind dispatch schedule, and action budgets as the whole-cell panel. Only the worker version changes between panels. Both arms within this panel share the same exact-entry worker. The manager learns a single DG choice for this reward site under the training reset distribution. The test measures reuse of the frozen worker when the reward is introduced on the familiar map.

NEMO2 workspace directory `first_hit_control_20261127/downstream_endpoint_loc3_20261203_r1` contains the exact job arguments and manifests. The release manifest SHA-256 is `b391cc958852c68b74bbd50a48221945a411e690da6b7b1b5e47477365fa8611`. The panel manifest SHA-256 is `dc43d9fb764dc477077268e195bba933041292f5dd3a913f832bdeae833a40d2`.

| Stage | Job IDs |
|---|---|
| Archived exact-entry trajectory parity | 8994955 |
| Matched rewarded smoke | 8994956 |
| Production | 8994957–8994962 |
| Paired scoring | 8994963 |

Parity job 8994955 reproduced all 128 decisions on each of the four archived DG4 and DG13 occurrence trajectories, including the action, winner, pose and fallback traces. Rewarded gate 8994956 verified three matched resets and 384 decisions per arm with the same checkpoint and rewarded level hashes as the whole-cell panel. All six production jobs started after the gate passed. Each arm has a four-hour scheduler limit based on the earlier whole-cell runtimes. The interaction budget is identical across arms and panels.

Blind seed-3 job 8994962 aborted inside DMLab with a buffer-overflow error before writing its result. The first recovery jobs 8995706–8995713 exited at argument parsing because the sealed production runner lacked range selection. The range-capable runner in `blind_recovery_r2` changes only trial slicing and output names. Jobs 8995736–8995743 replay the same 192 scheduled trials in eight ranges of 24. Job 8995744 validates and assembles these ranges, and the original scorer 8994963 now waits for this assembly and the remaining production jobs. The recovery release manifest SHA-256 is `8d784205d2ee297d5dbb82e5f943ac898230c78aac34c21bdba256c1d0376448`. The executed recovery increases compute cost. Each trial counts once toward the fixed interaction budget.

Manager jobs 8994957 and 8994959 also aborted with native buffer-overflow exit 134 late in evaluation, before either wrote its results. The four complete arms, including the reassembled blind seed 3, are preserved. Recovery jobs 8995897 and 8995898 repeat manager seeds 1 and 2 under the same controller, reset schedule and action budget. Each trial commits atomically. Every 24 resets a fresh process reconstructs the manager's posterior and random-number stream by replaying the committed choices and outcomes before resuming native interaction. The scorer checks the manager choice on every reset and now waits for both recovery jobs. The manager recovery release manifest SHA-256 is `25ba6856c5e6cd36a6925c7e42ae1934eef9bc4ee1ea0e0fe46df8ffac61c86a`.

The interim paired audit for seed 3 passed all start, budget, schedule and reward checks. The manager saw three training pickups, selected DG7 and picked up the reward on 1/64 held-out resets. Blind dispatch saw three training pickups and picked up the reward on 4/64 held-out resets. This is one of the three prescribed pairs. The panel estimate requires the two restarted managers and the full paired scorer.

### Recover the pickup endpoint from the interrupted runs

The [pickup recovery scorer](score_pickup_recovery.py) extracts the raw +10 event only within the first episode of each completed trial. It reproduced every outcome from 768 preserved complete trials and matched the interrupted jobs' cumulative pickup checks. It discards the last trial in each interrupted job. This recovers 51 held-out trials for manager seed 1 and 61 for seed 2. Both trained posteriors have a unique maximizer, DG9. Across those prefixes and the complete seed-3 pair, both arms collected the reward on 9 of 176 matched held-out starts. The blinded comparison uses the same reset indices.

Jobs 8995971 and 8995972 complete the remaining 13 and 3 starts using the frozen worker with the reconstructed DG9 choice. Job 8995973 checks their original blind camera hashes, positions, orientations, reset indices, budgets and worker metadata. The pickup recovery manifest SHA-256 is `ced3f24622e5ff1a2cb8d9ef70c3eca74d5cc724a564348899875e2de27af42c`. The interrupted trajectory files are unavailable, so the log reconstruction cannot independently verify those prefixes' camera hashes and poses. The full manager reruns remain on the original paired-score dependency.

The completed pickup reconstruction gives **9/192 manager pickups (4.69%) and 11/192 blind pickups (5.73%)**. Seven starts succeeded only with the manager, nine only with blind dispatch, and two in both arms. The difference was −1.04 percentage points. A paired bootstrap stratified by fitted manager seed gives a 95% interval of −5.21 to +3.13 percentage points, conditional on these three fitted managers and the recovered pickup records. [Reconstructed held-out outcomes](endpoint_pickup_recovery_results.json)

| Manager seed | Manager training pickups | Selected DG | Held-out manager pickups | Held-out blind pickups |
|---|---:|---|---:|---:|
| 1 | 6 | DG9 | 3/64 | 3/64 |
| 2 | 2 | DG9 | 5/64 | 4/64 |
| 3 | 3 | DG7 | 1/64 | 4/64 |

This same-map test gives no evidence that one learned DG request improves physical pickup over reward-independent dispatch of the same frozen worker at this budget. Each manager saw two to six positive training outcomes across 16 commands. The comparison leaves open whether the manager needed more pickup feedback or whether the available sustained requests rarely reached the reward site.

## Earlier whole-cell panel

The R1 replay (8992921) diverged on the second occurrence when reusing one DMLab object for the same reset seed. No R1 production runs were released. The archived evaluator recreates its DMLab object for each replay. R2 created a fresh object for each parity trial (8992934) and reproduced all four reference trajectories. R3 applies the same contract to every trial. Its parity job 8992938 reproduced the full 128 decisions of each reference trajectory.

R3 uses NEMO2 workspace directory `first_hit_control_20261127/downstream_belief_loc3_20261203_r3`. The workspace records the immutable source digests in `release.sha256`, analysis digests in `panel.sha256`, and exact scheduler arguments in `transfer_jobs.tsv`. The release manifest SHA-256 is `c0032a8cbc12dfce0c44bc2363982841ca23c782b88d02c0ce5ec6a209c6e8bf`.

| Stage | Job IDs |
|---|---|
| Archived-worker parity | 8992938 |
| Matched rewarded smoke | 8992941 |
| Production | 8992942, 8992943, 8993458, 8992945, 8992946, 8992947 |
| Paired scoring | 8992948 |

Job 8992941 passed all three paired rewarded smoke resets, with 384 decisions per arm. The verified checkpoint and rewarded level hashes were `f35464c7e058df3ac51b676d5560470aa3cddd3c57f02ed1c0012a5fbcfaed38` and `5528d7750b90f4252c6082f92fc7561a1b816c67a15fffd9aceac15d9d257369`.

The original manager seed-2 run (8992944) required about 52 seconds per reset on its allocated CPU node. Its projected runtime exceeded the 150-minute limit. Slurm denied an in-place limit increase. The replacement 8993458 uses the same signed worker, seeds, and decision budget with a 210-minute limit. It depends on the original job ending and the scoring job now waits for the replacement.

The original blind seed-1 job 8992943 aborted in native DMLab with a buffer-overflow error at 2:21:09. The other five arm files completed. The blind schedule is fixed before rollout and each native trial recreates its environment and reinitializes the worker state. Jobs 8995040–8995043 repeat the affected 192 trials in four independent ranges of 48, using the same seeds, commands, checkpoint, and budget. Assembly job 8995044 verifies complete coverage, exact command and reset schedules, and shared worker metadata before publishing the replacement arm. Scoring job 8992948 now depends on that assembly. The recovery manifest SHA-256 is `3dfb7baecb38608e4208d3c9182c89d58d3254d259e7b530e3ee102d5b4f0a32`.

### Whole-cell transfer result

Scorer 8992948 authenticated all 384 training and 192 held-out resets per arm. The manager collected the raw reward on 8/192 held-out resets (4.17%) and blind dispatch on 6/192 (3.13%). The paired difference was 1.04 percentage points, with six manager-only and four blind-only pickups. The 95% paired bootstrap interval conditional on these three fitted managers was −2.08 to +4.17 percentage points. The held-out split gives no clear pickup benefit for this frozen worker and manager. [Paired pickup and trajectory summaries](whole_cell_transfer_results.json)

The three managers saw 3, 7 and 4 training pickups and selected DG10, DG13 and DG13, respectively. Their held-out pickups were 3, 0 and 5, compared with 1, 2 and 3 for the matched blind arms. The manager entered its commanded 200-unit DG region on 54/192 trials and blind dispatch on 66/192. Measured occupancy and landmark entry describe where the workers traveled. Actual reward pickup remains the transfer endpoint.
