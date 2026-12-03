# Addressing occurrences of a learned DG landmark

A winner label can occur at several physical destinations. If two requested destinations produce the same input to the controller, the action distribution cannot depend on which was requested. From a matched start, when success requires reaching one of two disjoint destinations first, a policy with the shared input has mean first-choice accuracy at most one half across the two requests. An endpoint observation can split the request while leaving the DG and motor representation frozen.

An occurrence-conditioned route stores the original sequence of actions and attaches a target match to its observed successor. The smallest candidate changes the stored success event from “winner is the requested DG” to “winner and endpoint observation match the request.” The existing first-hit route rule then retrieves among suffixes supported by that match. A match needs to generalize across views at the same place and reject observations at different places. Otherwise tightening the condition can merely trade false matches for missing routes.

First measure addressability against physical poses on the original 64 reward-free exploration tapes. Recover poses from exact replay and verify the frozen observable fingerprint at all 257 samples per tape. Do not select or record endpoints using the downstream reward. Use DG entry events as endpoint queries and references. Hold out each entire start block, including all four tapes. Within the query's winner, compare an identity-only picker drawn uniformly from reference events, nearest recorded bypass observation, nearest bypass plus raw DG logits, and a privileged position picker as a coverage ceiling. Scale features using only reference blocks and equalize the bypass and raw-logit groups. Measure same-place retrieval within 100 and 200 native world units and report missing candidate support with denominators per DG. Poses are available only for scoring and the privileged reference. These retrieval measures qualify a possible command representation. Executed physical first arrival needs a separate native test.

## Provenance

Pose recovery replays the original goal-free action tapes from their certified pre-action states. Native preflight 8987431 covers block 32. The 15 production jobs 8987432–8987446 are gated on its success. The dataset is staged under `occurrence_bank_20261203_r1` in the active NEMO2 analysis allocation. The [route table adapter](target.py) substitutes one occurrence-conditioned first-hit column while preserving the original rival columns and episode boundaries. The [toy test](test_target.py) verifies the changed destination using the production first-hit recurrence.

## Physical command pairs for native evaluation

The [panel selector](panel.py) enumerates a paired request for every DG with sufficient observed support, rather than selecting DGs based on downstream success. Each target is an observed entry exemplar. For the two requests of a DG, each 200-unit neighborhood must contain entries from at least two independent exploration start blocks and the centers must be more than 400 units apart. Among eligible pairs maximize the smaller support count, then their sum. Break ties in recorded order. Retain every DG in the manifest, including those without an eligible pair.

Use physical position only to enroll and score the disjoint destinations. The sensor-conditioned worker receives the pre-recorded observation exemplar for the requested destination. A position-conditioned archive filter provides a diagnostic upper reference for the effect of improved endpoint labeling in the same route library. Issue both requests from independently restored unscreened starts. For each request, score arrival at either physical region and which occurs first, with both regions initially absent as the primary ordering cohort. Compare with the identity-only worker under the exact same DG command and route bank. This tests whether changing the occurrence input changes where the agent goes even though the DG identity is fixed. Arrival under either request remains a separate outcome from the paired steering effect.

## Matched execution implementation

The [native executor](act.py) uses the same 16,384 tape transitions and membership controller in all arms. The identity arm is executed once per start and DG since its input is identical for both occurrences. The sensory arm compares successor observations against the two stored exemplars using standardized bypass and raw DG channels. It assigns unequal distances to the nearer exemplar and treats ties as unassigned. This initial classifier has no distance rejection, so unrelated observations can still get a label. The physical diagnostic assigns the target using recorded successor proximity within 200 world units. Positions do not enter either the live state key or the sensory endpoint classifier. Both endpoint arms modify only one column of the route's first-hit table. All arms retain the same corrected fallback and 128-decision deadline. A matched comparison checks the full initial observation and recurrent state before any action.

The NEMO2 analysis job 8987468 depends on successful completion of the 16 pose recovery jobs. It authenticates and scores the tapes, then publishes the goal-pair manifest. The execution implementation requires that manifest before its own native preflight. Unknown terminal successors are omitted from measured arrivals.

The execution preflight 8987484 is queued behind the analysis job. It uses the lowest indexed enrolled DG and the first prespecified unscreened reset. The [full-panel scorer](score_execution.py) requires a verified packet for every enrolled DG and reset. It aggregates intended-first, rival-first, and eventual target arrival separately. It resamples whole reset seeds for the pooled uncertainty interval. The identity baseline uses a single executed trajectory and applies both occurrence labels analytically, giving zero paired first-region effect by construction.

## Archive-only control using rectified DG scores

NEMO2 analysis 8987510 completed on 32 authenticated uniform exploration tapes from 16 independent reset seeds. Both tapes from the query seed were held out. The 1,989 noninitial DG entries all had a same-winner reference in another seed. Across all entries, nearest rectified DG scores retrieved a location within 200 world units on 94/1,989 queries (4.7%), versus 5.3% expected from uniformly choosing a same-winner reference. A same-winner reference existed within that distance for 1,841/1,989 queries (92.6%), as measured with privileged positions. At radius 100, the corresponding percentages were 2.8%, 2.7%, and 84.3%. The position reference shows support in this archive, while the rectified DG vector did not reliably identify the nearby occurrence with this retrieval rule. DG0 contributes 1,024 entries, so the pooled result is weighted toward it. The [per-DG output](archived_rectified.json) reports every denominator. This archive lacks the bypass and raw-logit observations under test in the primary panel.

The original replay's node n3102 reported `MIXED+COMPLETING+NOT_RESPONDING` and Slurm could not retrieve its counters. The [registered recovery](recover_node.sh) excludes that node and is conditional on the original preflight failing. It preserves any sealed tapes, then runs analysis and a single execution preflight. The recovery uses jobs 8987492–8987509. The original and recovery pipelines cannot both release their replay stages.

## Archive-only test of short observation and action history

NEMO2 analysis 8987517 used the same 32 authenticated uniform tapes and held out both tapes from each reset seed. The comparison used the 1,860 DG entry queries with at least 16 recorded prior decisions and a same-DG reference in another seed. The history arm appends rectified scores at lags 1, 2, 4, 8, and 16. The motor arm also appends the one-hot earlier actions at those lags. All features precede the query action. Candidate references, scaling splits, and physical thresholds are matched across arms.

| Endpoint observation | Within 100 units | Within 200 units |
|---|---:|---:|
| Uniform same-DG reference, expected | 2.7% | 5.2% |
| Current rectified DG | 3.2% | 5.3% |
| Current and earlier DG observations | 3.8% | 5.9% |
| Current and earlier DG observations plus earlier actions | 4.2% | 6.6% |
| Privileged position reference | 84.8% | 92.3% |

Adding this short history raised the 200-unit count from 99 to 123. A nearby example was available for 1,717 of the same queries. These are descriptive estimates from one frozen donor and its uniform behavior data. This test leaves raw visual features and learned temporal embeddings untested. [Per-DG history results](archived_history.json)

## Archive-only test of ordered events over 64 decisions

NEMO2 analysis 8987523 compared all representations on the same 1,474 queries with a complete 64-decision history and a same-DG reference in another seed. The new descriptor uses up to six earlier DG entries in reverse order, their relative ages, and optionally the action frequencies in eight consecutive windows. All input is measured before the query's next action. Both tapes from the query seed stay out of reference fitting.

| Endpoint observation | Within 100 units | Within 200 units |
|---|---:|---:|
| Uniform same-DG reference, expected | 2.8% | 5.2% |
| Current rectified DG | 2.9% | 5.4% |
| Short DG and action history | 3.8% | 6.4% |
| Current DG and ordered prior events | 3.7% | 6.2% |
| Current DG, ordered prior events and action windows | 3.8% | 7.5% |
| Privileged position reference | 84.1% | 92.1% |

The longer history contributed 16 additional matches over the short history at radius 200 and zero at radius 100. No tested event or action summary approached the physical support of this archive. This analysis uses fixed descriptors and nearest-reference retrieval. It cannot establish the ceiling of a learned temporal encoder. [Per-DG results](archived_events.json)

Slurm accounting marked the original preflight `TIMEOUT` while the controller retained `COMPLETING` on n3102, leaving the replacement dependency unfulfilled. The [guarded release](release_timeout.sh) verified both states, the node health flag, and the replacement's node exclusion before removing the dependency from the already submitted job. Recovery 8987492 acquired the replay lock on n3103, compiled the map and published its first authenticated tapes. No duplicate job was submitted.

## Primary grounding results and native command panel

All 16 recovery blocks completed with exact replay parity, yielding 64 sealed tapes and 16,384 transitions. Analysis 8987508 scored 4,013 noninitial DG entries. Every query had at least one same-DG reference in a different start block.

| Endpoint observation | Within 100 units | Within 200 units |
|---|---:|---:|
| Uniform same-DG reference, expected | 1.5% | 3.7% |
| Frozen sensory bypass | 3.7% | 6.3% |
| Frozen bypass and raw DG logits | 7.3% | 10.4% |
| Privileged position reference | 88.6% | 96.6% |

Bypass plus raw logits improved physical endpoint retrieval under the same query split. Most of the available nearby examples remained unidentified using this frozen metric. These are endpoint retrieval measurements rather than physical arrival rates under control. Every DG qualified for two nonoverlapping physical neighborhoods, each independently observed in at least two exploration start blocks. The frozen [registered panel](registered_physical_panel.json) supplies both commands per identity. The [full score record](primary_grounding.json) gives per-identity denominators. Native control preflight 8987509 uses this panel.

## All-identity execution qualification

Jobs 8987649–8987664 cover every registered DG pair on the first four prespecified resets, 847000–847003. The matrix was printed and checked before submission. The 16 ordinary Slurm jobs are gated on successful completion of the five-path parity preflight and reuse its sealed DG0 packet. Each identity contributes four matched starts, including initially occupied regions in the accounting. This first wave tests all identities at limited start coverage. The complete 16-seed panel remains the independent-start target of the execution protocol. The scorer can audit this wave with `--seed-count 4` or the full panel with its default. Estimate per-DG behavior alongside pooled matched differences.

## First native physical steering result

Preflight 8987509 passed the full initial observation and recurrent-state parity check and completed five 128-decision trajectories for DG0 at reset 847000. The identity-only trajectory entered region 1 at decision 13 and region 0 at decision 25. The sensory request for region 1 entered it first at decision 13. The sensory request for region 0 entered neither region. The position-labeled route selected region 0 first at decision 13 under its request and region 1 first at decision 15 under the alternate request. In each position-labeled trial the rival region remained unvisited. Live origin sensing and action selection were the same across modes. Only the occurrence labels on recorded route successors differed.

This is a matched physical steering witness for the position-labeled route on one unscreened start. The sensory pair changed actions but recovered only one of its two physical targets. The all-identity qualification is running to estimate how often the witness generalizes. [Verified preflight summary](steering_preflight.json)

## Endpoint labeling errors and the next sensory comparison

Job 8987685 audited the actual route label across all 32 registered occurrence targets. The two exemplar start blocks were excluded from each pair's precision and recall measurement. Assigning every same-DG successor to its nearer sensory exemplar gave 6,451 labels, of which 386 were inside the requested region, 394 were inside its rival, and 5,671 were outside both. Among 780 physically correct reference successors, the rule retained 386. Keeping only the closest 10% of assigned same-DG successors by sensory distance raised precision from 6.0% to 7.1% and reduced recall from 49.5% to 5.5%. The discarded labels also reduced witnessed 128-decision suffix support, measured over recorded origins. This supports testing the observation representation before tuning the rejection threshold. [Counts per target and cutoff](primary_label_audit.json)

Preflight 8987688 captures the frozen projection input on the original authenticated route tapes, before the DG projection discards information. The capture hook adds no actor forward pass and preserves the exact DG/core fingerprint checks. It publishes only to the separate `occurrence_projection_20261203_r1` workspace and stores the captured vectors in half precision. The existing physical panel and its running qualification retain their original code and tapes.

## Matched pre-DG visual comparison

Visual capture preflight 8987688 gates the remaining static replay blocks 8987694–8987708. Analysis 8987709 will compare standardized Euclidean distance and cosine similarity on the pre-DG projection input with the previous bypass-and-raw-logit descriptor. It uses exactly the same noninitial DG entries and leave-one-start-block-out reference cohorts. The scorer verifies action, frozen fingerprint, winner, original inputs, pose and orientation against all 64 sealed primary tapes. Captured vectors remain in the NEMO2 workspace. The aggregation for the separate all-identity steering panel is job 8987713 and depends on all 16 execution shards.

## Pre-DG visual results and the remaining label error

Analysis 8987709 verified all 64 feature captures against the primary tapes. On the same 4,013 held-out DG entries, the 3,843-channel pre-DG observation gave more physically local references.

| Endpoint observation | Within 100 units | Within 200 units |
|---|---:|---:|
| Original bypass and raw DG logits | 292 (7.3%) | 417 (10.4%) |
| Pre-DG input, cosine | 693 (17.3%) | 891 (22.2%) |
| Pre-DG input, standardized Euclidean | 672 (16.7%) | 859 (21.4%) |
| Privileged position reference | 3,557 (88.6%) | 3,877 (96.6%) |

The improved nearest-reference result did not carry over in proportion to the actual two-exemplar target assignment. In job 8987731, changing the exemplar comparison to pre-DG cosine raised correct labels from 386 to 424 of 6,451 (6.0% to 6.6%). Rival assignments fell from 394 to 356. The 5,671 rows outside both physical regions were still assigned to one of the two targets. With the closest 10% kept, the pre-DG rule reached 10.3% precision and 8.1% recall. This distinguishes relative visual matching from detecting that a candidate belongs to either requested occurrence. A representation or prototype matcher must handle observations away from both targets while retaining valid views from different orientations. [Matched retrieval](primary_projection_scores.json) · [Per-target label audit](primary_projection_label_audit.json)

## Absolute visual acceptance and temporal view exemplars

Analysis 8987745 tested a reject option on the same 6,451 held-out-bank successors and 780 physically correct reference labels. For each requested occurrence, it compared cosine similarity to the anchor view or the best matching view from a short neighboring tape snippet. It ranked that similarity against same-DG observations from other start blocks and accepted only candidates in a prescribed upper similarity tail. The calibration excluded both exemplar blocks and the query block. It used no poses for similarity, ranking or rejection. Pose was used to identify the original registered exemplar and to evaluate outputs.

At a 5% background cutoff, the single-view matcher gave 78 correct labels out of 670 accepted (11.6% precision, 10.0% recall). Using the exemplar and up to four observations on either side gave 104/668 (15.6% precision, 13.3% recall). The accepted labels in that condition included 21 rival entries and 543 outside both targets. At a 10% cutoff with two observations on either side, the rule produced 159/1,291 correct labels (12.3% precision, 20.4% recall). A short multi-view memory improved precision at the strict cutoff but retained only a minority of physically correct examples. The next comparison needs to capture location across more viewing directions or use transition structure to identify a local neighborhood. [Per-DG results across cutoffs](primary_visual_acceptance.json)

## All-identity native steering qualification

Jobs 8987649–8987664 and analysis 8987713 completed. The complete panel contains 64 DG-by-start packets across sixteen identities and four starts. Two start/identity pairs began inside a registered target. The remaining 62 pairs yield 124 issued or projected occurrence requests per policy. The identity baseline projects both labels on the same trajectory, so its physical first-region contrast is zero by construction.

| Controller | Intended region first | Rival region first | Intended region reached by 128 |
|---|---:|---:|---:|
| DG identity | 23/124 | 23/124 | 29/124 |
| Sensory occurrence | 22/124 | 28/124 | 27/124 |
| Position-labeled archive occurrence | 28/124 | 32/124 | 36/124 |

The sensory intended-minus-rival estimate is −4.8 percentage points, with the reset-seed bootstrap interval [−16.7, 6.3]. The corresponding position-labeled estimate is −3.2 points [−18.0, 7.3]. With only four reset seeds, these intervals describe this limited qualification. Neither intervention showed a positive aggregate physical order effect. The position-labeled routes did improve eventual target arrival by seven requests and increased both intended-first and rival-first events. The DG0 pilot demonstrates a possible matched outcome, but its effect did not generalize across this panel. [Authenticated aggregates](primary_steering_qualification.json)

Improving only the stored endpoint labels is insufficient for this execution rule at these starts. The position-based arm filters recorded successors by position and DG but continues to rank routes by DG encounters and to verify route continuation with the existing sensory key. The next controlled diagnosis should measure physical first-region order in the recalled suffix before action execution, then compare that with matched live outcomes. This can distinguish a route ranking that already favors paths through the rival region from failure to reproduce a correctly ordered route at a new start. Preserve retrieval misses and fallback actions so they do not get attributed to the endpoint classifier.

## Archive first-region filtering and live route-order diagnostics

The original position-labeled table marks a successful successor wherever the DG winner and target region match, even if the earlier suffix passes through the rival region. A first-arrival command needs another condition. A recorded suffix is eligible only when its first newly entered region is the requested destination and the suffix reaches its original labeled DG endpoint within the deadline. The [filter](route_order.py) changes only the requested goal's eligibility column. It leaves the sensory indexing, continuation checks, tie-break order, replay actions and fallback unchanged. A toy crossover verifies that target availability alone can admit a rival-first route and that the filter removes it.

Offline job 8987759 measures that tradeoff at every 16th archived exploration origin outside both regions, covering the registered pair for every DG. These are recorded origins already in the worker's bank, not new starts. Native pilot 8987757 reissues both original position-labeled commands and both filtered commands from the same DG0 start. It records the predicted first region of each newly recalled suffix and every fallback retrieval, then scores the actual first physical region from the observed path. A separate signed `route_order` output preserves the historical execution release. This is diagnostic work using privileged labels on archived successors. It does not supply live position to action selection.

The archive diagnostic completed with 30,574 origin–command lookups. The original endpoint-only route table selected a target-first suffix on 12,230, a rival-first suffix on 2,068, and a suffix already inside either region on 3,319. It fell back on 12,957. The new filter selected 14,684 target-first suffixes and fell back on 15,890. It eliminated the wrong-order and already-inside suffixes by construction. The result establishes a selection flaw and the resulting change in recorded support. Whether the extra target-first suffixes lead to actual first arrivals depends on native replay from independent starts. [Full archive counts](primary_route_order_bank.json)

## Native route-order pilot and rollout

Pilot 8987757 reproduced both original position-labeled DG0 trajectories exactly, including actions, winners and decision-time poses. Both original commands entered their intended region first. Under target-first filtering, one still entered its target first. The other entered the rival region first and never reached its own target. Its most recent recalled suffix before the entry was labeled target-first. This is a matched native witness that correct recorded order can transfer incorrectly to a new route origin or diverge during execution. All four initial lookups fell back before later retrievals. [Pilot audit](primary_route_order_preflight.json)

The 16 jobs 8987769–8987784 audit both position-labeled rules on the same four seeds and all DGs as the previous physical qualification. Analysis 8987790 verifies full path parity for all original-arm repeats. It reports initial lookup, realized first arrival, and the lookup responsible for the action preceding physical entry. The first-lookup and latest-lookup measures answer different questions because the worker can discard a route and replan mid-path.

## Held-out position and heading matching for route origins

Analysis 8987793 sampled every fourth recorded origin, for 4,096 queries. It held out the complete query start block, matched the worker's existing discrete state group, and scored a compatible candidate within 100 world units and 20 degrees of yaw. Poses and headings were used only to score. Both sensory comparisons used the same reference groups. A separate exact-context comparison additionally required the same previous state and primitive action, as in the worker's preferred retrieval group.

| Discrete group | Compatible reference exists | Bypass first | Pre-DG visual first | Bypass top 32 | Pre-DG visual top 32 |
|---|---:|---:|---:|---:|---:|
| Current state | 2,168 | 98 | 504 | 900 | 1,518 |
| Current state, previous state and action | 874 | 93 | 238 | 629 | 698 |

Counts use all 4,096 queries, including unsupported ones. The full visual vector improved selection under both groups, while strict contextual grouping substantially reduced the geometric support ceiling. The groups are scored separately here. Live lookup still tries contextual retrieval first and relaxes to the current-state group when it finds no usable suffix. [Per-start-block results](primary_origin_scores.json)

Native preflight 8987797 repeats the matched DG0 target-first comparison using the full pre-DG visual input as the continuous route-origin and continuation key. Normalized vectors make Euclidean neighbor ordering equivalent to cosine ordering. It preserves the same discrete indexing, position-labeled archive targets, recorded action sequences, first-region condition and fallback. Both sensory keys are executed from identical resets. The original pursuit remains active because improved archive retrieval is only a prediction of better executed control.

## First prespecified reset and a composition diagnostic

The complete seed-847000 slice covers 32 physical commands and reproduces all 32 original position-labeled paths exactly. Both route rules entered the intended region first on 12/32. The original rule entered the rival first on 9/32, while the filtered rule did so on 11/32. Of the 11 filtered rival-first paths, six were preceded by a target-first recalled suffix and five by a fallback retrieval. Initial lookup fell back on 25/32 original commands and 27/32 filtered commands. This single shared reset is a complete slice of the registered cohort. The remaining three resets are still running and may show different behavior. [Authenticated first-reset results](primary_route_order_seed847000.json)

A route library that can only execute a stored suffix requires a single observed trajectory to cover the origin-to-target link. In a directed graph, paths may concatenate transitions seen in different tapes when the intermediate pose matches. Job 8987801 tests that potential with a privileged position-and-heading graph over the original reward-free tapes. All queries from one exploration start block are held out at a time. At each of two cell widths, both the composed graph and contiguous suffix are scored under the same 128-decision limit and conservative rival-region exclusion. This is a geometric diagnostic. A node aggregates nearby poses, so graph support does not certify that the agent can execute the stitched actions or infer its graph node from live observations.

## Visual-origin pilot

Job 8987797 reproduced the bypass target-first control exactly on both DG0 occurrence requests at reset 847000. The control entered the target first under request 0 and the rival first under request 1. Substituting the pre-DG visual key entered neither region under request 0. Under request 1 it still entered the rival at decision 21, then entered the requested region at 47. Both keys fell back on their initial lookup. The visual-origin cue improved held-out pose retrieval in the archive but did not improve first-arrival control on this pilot. [Verified visual-origin result](primary_visual_origin_preflight.json)

The initial graph support score rejected all cells intersecting either region boundary. This could reject a valid path approaching the requested region before it reached a fully contained target cell. The revised rule permits the target boundary, accepts a goal only inside a fully contained target cell, and blocks cells that could intersect the rival. Job 8987814 reruns both contiguous and composed reachability with this corrected geometry. The initial result is superseded.

## Composing actions with an empirical pose graph

A route suffix cannot use an intermediate observation as a handoff to a different tape. The [empirical pose controller](pose_control.py) instead estimates a distribution over successors for each observed pose bin and action. For each remaining decision budget, it maximizes expected probability of reaching the requested region before the rival. Target cells have value one and rival cells value zero. An unobserved action receives no transition estimate. An unsupported pose or a state with zero modeled success uses the same fixed fallback action table as the route worker. A local toy regression verifies that a reliable two-step connection beats a one-step action that often enters the rival.

The native diagnostic uses live position and yaw to locate a 100-world-unit by 15-degree pose bin. This is a privileged localization reference. Its action tables use only transitions from the same reward-free bank. Preflight 8987820 compares both DG0 occurrence requests with the original target-first controller under exact reset parity and the same 128-decision budget. It records fallback decisions to distinguish unsupported graph states from execution failures. The model's cell abstraction may combine different motor contexts. Native execution is necessary to evaluate that approximation.

## Complete four-reset route-order comparison

Analysis 8987790 authenticated all 64 packets and reproduced all 128 original position-labeled paths exactly. After removing four commands already inside one of the regions, the original rule gave 28 intended-first, 32 rival-first, and 36 eventual intended arrivals across 124 requests. The target-first filter gave 29 intended-first, 26 rival-first, and 31 eventual intended arrivals. Its matched intended-minus-rival change was +5.6 percentage points, with an exact four-seed bootstrap interval of [−2.3, +12.9]. The filter reduced rival-first entry but also reduced eventual target arrival.

The original and filtered rules made their first lookup with fallback on 97/124 and 105/124 eligible commands, respectively. In the filtered arm, 16 of 26 rival-first arrivals followed a target-first predicted suffix and 10 followed fallback. Thus imposing correct recorded order addresses one selection failure while leaving a substantial live execution and coverage problem. [Authenticated aggregate and reset-level counts](primary_route_order_results.json)

## Composed graph preflight and held-out transition support

Native job 8987820 reproduced both original target-first DG0 baselines exactly. The graph controller reached region 0 first under request 0 at decision 18, with 11 graph decisions before entry. Under request 1, it reached neither region within 128 decisions, despite using graph actions on 104 decisions. The target-first baseline had reached the rival under that request. This is one matched start and provides no robust physical-control claim. [Authenticated native graph preflight](primary_pose_graph_preflight.json)

Job 8987839 held out every exploration start block in turn and evaluated all 16,384 observed primitive transitions. It compared the actual successor with the empirical successor distribution for the same pose bin and action. The contextual arm also matched the last action. A known successor can have low modeled probability, so the report includes modal accuracy and probability assigned to the observed successor.

| Pose width | Previous action | Known pose-action | Actual successor among known | Modal accuracy among known |
|---|---|---:|---:|---:|
| 50 units | no | 3,609/16,384 | 61.4% | 53.5% |
| 50 units | yes | 1,625/16,384 | 65.8% | 62.5% |
| 100 units | no | 6,113/16,384 | 70.4% | 60.2% |
| 100 units | yes | 2,825/16,384 | 69.8% | 64.6% |

At 100 units, requiring five reference transitions for a pose-action leaves 893 of 16,384 queries. The actual successor is in the recorded distribution for 836 of those 893. That threshold identifies a better-observed subset but leaves almost all queries outside it. This result identifies sparse transition support even with position and heading, rather than a failure attributable only to live visual localization. Increasing independent action coverage at relevant branch states is a separate intervention from adding state detail. [Per-start-block transition audit](primary_pose_calibration.json)

## Corrected composition support and matched coverage intervention

Optimized analysis 8987846 completed after applying the corrected target-boundary rule. At 100-unit cells, the graph had a rival-avoiding path from 19,372 of 30,574 held-out origin–command pairs, compared with 4,160 for an uninterrupted suffix. The 50-unit results were 13,893 versus 3,039. This establishes that composing observed transitions creates additional candidates under the pose abstraction. A graph may join observations with different positions, headings or dynamics inside a cell, so these counts do not estimate live arrival. The paired native graph pilot is an example of that distinction. [Corrected support results](primary_pose_support_corrected.json)

The next intervention adds action coverage without reward or goal information. At each visited 100-unit pose and heading bin, the targeted sampler tries the action with the smallest prior count. The uniform arm uses the first action from the same random permutation used to break targeted ties. Both update their own counts and start from the same 48 archived tapes. Temporarily using privileged pose bins isolates the sampling rule from visual localization error. The toy hub test verifies that repeated visits allocate samples to previously neglected actions. It gives no guarantee that a myopic count policy reaches other useful states.

Preflight 8987850 and replicas 8987854–8987856 compare four pairs of independently seeded collectors. Each arm uses 512 additional decisions per paired replica, from the same two exact resets. Scorer 8987857 verifies budgets and initial poses and scores held-out transition coverage on the untouched 16 archived tapes from blocks 44–47. It also reports transition accuracy, how many pose-action keys became better sampled, and whether the rule merely adds unusual branches outside the held-out distribution. This stage diagnoses data acquisition. A downstream controller comparison still requires executing the learned policies with each supplement.

## Downstream evaluation of the matched exploration supplements

Native preflight 8987862 depends on the successful four-replica branch analysis. For the first replica and DG0, it executes both physical commands with three graph models. The archive-only model uses blocks 32–43. The other two independently add 512 reward-free uniform or least-count decisions from the matched collector. None of the three graphs use blocks 44–47 or downstream samples for fitting. The same 100-unit pose bins, empirical first-arrival solver, frozen primitive fallback, 128-decision budget and exact reset signature apply across all six trajectories. Live positions are privileged inputs for diagnosing the graph planning mechanism. The full physical steering comparison still needs all identities and independent starts after this technical preflight.

## Matched reward-free branch coverage results

All four collectors and scorer 8987857 completed. At 512 additional decisions per arm and replica, the least-count rule added 1,065 previously unseen pose-action keys across four replicas versus 985 for uniform. The targeted arm covered more untouched probe transitions on three replicas and tied on the fourth. Pooled over the same 4,096 probe transitions per replica, coverage was 5,579/16,384 versus 5,474/16,384, a gain of 0.64 percentage points. The held-out successor was present in the model on 3,784 versus 3,697 transitions, counting unsupported queries in the denominator. This is a modest improvement in coverage. It does not establish that the additional actions connect graph states needed for navigation. [Four paired replicas](primary_branch_scores.json)

Native jobs 8987881–8987896 compare graph control on all registered DGs and both physical commands, with a matched archived-only, uniform-supplemented and targeted-supplemented model. Each exploration replicate is paired with one of the four independent downstream resets, identically across the three graph models. This keeps experimental differences paired within starts and isolates the training supplement. It does not separately identify variance over exploration replicates and execution starts. The 16 ordinary Slurm jobs depend on technical preflight 8987862, and all reuse the same 128-decision budget and privileged pose localization.

## Do extra local samples connect useful routes?

Analysis 8987904 evaluated the same 7,556 held-out origin–command pairs for each replica, using the exact same 100-unit quantized graph construction and conservative rival exclusion as the earlier composition reference. The base graph supported 4,567. The mean support across replicas was 4,659 with uniform exploration and 4,636.25 with targeted exploration. Targeted coverage exceeded uniform in one of four replicas. The pooled difference is −91/30,224 (−0.30 percentage points). More previously unobserved pose-action keys did not translate into more first-region connections under this representation. Graph availability is still a geometric diagnostic rather than a live-control measurement. [Held-out graph counts](primary_branch_reachability.json)

Execution preflight 8987862 verified all six initial reset signatures and budgets for DG0. All three models issued the identical action sequence for occurrence 0, entering it at decision 18 after 10 graph actions. The final action before entry came from fallback in all three. Both supplements changed actions for occurrence 1, but all three models reached neither region. This is one paired start. It shows why differences in the exploration archive and even in the live action stream require a physical endpoint comparison. [Authenticated preflight outcomes](primary_branch_control_preflight.json)

The 16 all-DG execution jobs were released after this preflight. Analysis 8987901 verifies every sealed packet and reports first-region outcomes and eventual arrivals separately, along with graph action counts and the source of the action immediately preceding entry. Targeted-versus-uniform intervals resample complete matched exploration-replica/reset blocks. The action source is diagnostic and does not attribute the entire arrival to that final decision.

## Task-free value of a directed connection

For a known candidate edge from pose node u to node v, its structural value is the number of ordered state pairs that become reachable after adding that one edge. The new pairs start at ancestors of u and end in descendants of v that were previously unreachable from those ancestors. A shortcut to an already reachable state has zero structural value under this criterion. The implementation uses strongly connected components so cycles count once, and toy tests cover redundant edges and isolated states.

NEMO2 audit 8987916 fits the original graph from blocks 32–43. It treats new edges observed in held-out blocks 44–47 as candidates, then scores their structural value using the original graph. The task-free top 64 edges and 64 random remaining edges are tested one at a time for additional 128-decision paths to the registered regions without first passing through the rival. Goal labels enter only this evaluation, after edge selection. The test uses known candidate endpoints in hindsight. An actual exploration policy would still need to predict the successor or plan to a reachable frontier before trying an action. This diagnostic can establish whether the structural signal is worth using, given useful candidates.

## Predicting bridge utility before trying an action

The [predictor](bridge_actions.py) estimates each primitive action's displacement from the 16 nearby archive observations of that action. It moves the estimated displacement and heading change into the query pose and averages the original graph's structural gain over those candidate outcomes. Unknown resulting cells are treated as isolated new nodes. If predicted gain is zero for all actions, the rule uses the static least-count choice. Neither the target panel nor downstream outcomes enter the scores. Tests verify the heading transform and uniform selection among tied actions.

NEMO2 audit 8987941 reconstructed the exact uniform action tapes in held-out blocks 44–47 (2,048 decisions). At each logged start, it scored the realized structural gain of the action. The unbiased one-step estimator on these logged states multiplies that score by five times the candidate policy's logged-action probability. Estimated mean newly reachable ordered state pairs per decision were 312 for uniform, 343 for static least-count, and 1,044 for predicted bridge value. Predicted bridge value exceeded both controls on each of the four held-out blocks. This measures a static policy on the logged states, with privileged pose and known behavior probabilities. It leaves long-run exploration occupancy, physical arrival, and visual key inference untested. [Held-out action audit](primary_bridge_actions.json)

Native preflight 8987945 collects the predicted-bridge arm at the same 512-decision budget and exact reset seeds as the existing controls, verifies matching initial pose and heading, and reuses their sealed packets without new control interactions. It uses live pose only as a diagnostic input. The predictor and base graph remain fixed during collection, matching the offline action audit.

## Bridge value and closed-loop exploration preflight

The original hindsight job 8987916 timed out in the old set-copying graph search. Optimized equivalent job 8987957 completed. Among 950 novel candidate edges, 358 had nonzero structural gain. The 64 highest-ranked edges added 263,260 ordered state-pair connections summed over single-edge insertions, versus 79,771 for 64 random remaining edges. Yet none of the ranked edges added a new bounded path to a registered target before its rival. One random edge added five. The all-state graph ranking improves its own connectivity objective. That improvement need not transfer to paths from relevant starts within 128 decisions. [Hindsight bridge result](primary_bridge_value.json)

Bridge exploration preflight 8987945 completed with the same initial poses, headings, and 512-decision budget as the sealed uniform and adaptive least-count controls. On this one replicate, the bridge policy collected 40 positive-value distinct edges versus 59 under uniform, and its summed distinct-edge gain was lower (155,680 versus 235,414). Its supplementary graph nevertheless supported 4,737 bounded first-region paths from held-out queries versus 4,627 for uniform and 4,591 for least count. The bridge arm covered fewer held-out pose-actions (1,331 versus 1,362 for uniform). The one-step logged-action advantage did not persist for accumulated structural gain on this pilot. These are geometric planning and data-coverage measurements. The three remaining matched replicas 8987952–8987954 are running, followed by analysis 8987955. [Authenticated native exploration preflight](primary_bridge_collection_preflight.json)

## Bounded, exploration-discovered landmarks

At the fixed 128-decision horizon, all 756 pairs between 12 archive starts and 63 exploration-derived occurrence anchors were already reachable in the base graph. Analysis 8987965 found zero binary landmark gain for all 950 candidate edges. The logged policy audit 8987968 therefore collapsed to the least-count fallback. The anchors use up to four spatially separated, observed entry nodes per DG. Neither acquisition score reads the physical task targets.

Analysis 8987978 evaluated time-discounted arrival with a discount of 0.97 per decision, so a shorter route can add value even when an anchor is already reachable. It found 89 nonzero candidate edges. The top 64 ranked edges added one bounded first-region path in the separate physical panel, versus zero for global bridge ranking and three for uniform novel edges. The predicted landmark-action arm yielded 16.88 units of importance-weighted discounted gain over the 2,048 logged decisions, versus 6.77 for uniform, 5.99 for least count and 1.74 for global bridge prediction. This establishes improvement for the proxy on logged states. Its hindsight ranking still did not improve the tested physical path acquisition. [Binary landmark test](primary_landmark_bridge.json) · [Discounted candidates](primary_discounted_bridge.json) · [Logged action audit](primary_discounted_actions.json)

## Completed native bridge exploration panel

All four 512-decision bridge replicas and analysis 8987955 completed. The bridge arm had lower held-out pose-action coverage than uniform in all four replicas. It produced 18,662 bounded graph paths across 30,224 matched query pairs versus 18,636 for uniform and 18,545 for adaptive least count. The bridge-minus-uniform difference was 26 paths (0.09 percentage points), with two replica-level gains and two declines. Summed distinct-edge structural utility increased from 618,766 to 686,017 compared with uniform, with fewer positive-value distinct edges. This makes the gap between structural novelty and physical navigation explicit even for the executed exploration trajectories. The graph path count is not actual native arrival. [All paired exploration results](primary_bridge_collection.json)

## Physical control after the matched exploration supplements

All 64 paired native execution packets and analysis 8987901 completed. Four commands began inside a region, leaving 124 requests per mode. Archived-only, uniform-supplemented and least-count-supplemented graphs reached the intended region first on 43, 44 and 42 requests, respectively. Their rival-first counts were 20, 21 and 20, and their eventual target arrivals were 49, 51 and 49. The targeted-minus-uniform order effect was −0.8 percentage points, with whole-replica/reset interval [−3.1, +1.7]. The targeted and uniform supplements changed actions on 41 and 55 eligible requests, respectively, compared with archive-only. Their effects on aggregate physical arrival were small at this data budget. The archive-only graph's 43 intended-first entries exceed the earlier target-first suffix controller's 29 on the same request panel, while requiring privileged live pose localization. [Verified matched control results](primary_branch_control_results.json)

## Inferring the live graph state from visual observations

The [visual belief model](pose_belief.py) gives candidate pose bins observation likelihood from the rank of their strongest retrieved view. It optionally updates this distribution using the graph's empirical action-conditioned transitions. A small global recovery component handles unsupported actions and resets. The toy check covers an observation tie resolved by the previous action, and recovery when the prior pose has no modeled transition.

Held-out tape job 8987986 compared both routes on 4,096 observations from blocks 44–47. There was an exact reference bin for 2,589 observations and it was among the visual candidates for 1,351. The framewise top pose was exact for 443 observations and within 100 world units and 20 degrees on 837. Action-conditioned filtering fell to 333 exact and 647 near matches, with declines in all four held-out blocks. The empirical dynamics are sparse and can pull the belief toward an incorrect pose. [Held-out visual localization](primary_pose_belief.json)

Native preflight 8987992 compares privileged pose, framewise visual belief, and action-filtered visual belief, holding the first-arrival graph and the archive-only training data constant. The visual arms average each action's expected first-arrival value across the full belief. Live pose is read for evaluation only in those arms. Because different pose errors can imply the same useful action, executed first arrival is the test of whether the belief is sufficient to control.

## Action-level value of a visual belief

Analysis 8987998 considered 73,344 held-out origin–command pairs for which the exact archived pose bin had positive modeled continuation value. It excluded origins inside either region and compared every visual policy's selected action against the same graph's action values at the true pose. Unsupported visual decisions use the same fixed fallback. This measures model-based action regret, with 1.0 corresponding to the full modeled first-arrival probability range. It is not a native physical success measure.

| Visual action rule | Chose a maximal-value action | Chose zero modeled value | Mean modeled regret |
|---|---:|---:|---:|
| Use only the top visual pose | 43,270 | 29,934 | 0.407 |
| Average over the framewise visual belief | 47,041 | 26,126 | 0.356 |
| Average over the action-filtered belief | 43,483 | 29,662 | 0.404 |

Averaging across visual hypotheses can preserve action value even when pose identification is ambiguous. Filtering with current action dynamics removes most of that gain. The [preflight scorer](score_belief_control.py) checks exact parity of the privileged graph trajectories against the archive-only arm already executed at the same reset and scores both visual arms without using pose for action selection. [Held-out action audit](primary_belief_actions.json)

## First native vision-only graph steering witness

Preflight 8987992 exactly reproduced the privileged graph trajectories from the archive-only DG0 trial. The privileged graph reached region 0 in 18 decisions and neither region under request 1. The framewise visual belief reached each intended region first at decision 11 from the same reset, using graph-selected actions on all 11 decisions in both runs. The action-filtered controller reached region 0 first under request 0 at decision 57. Under request 1 it entered region 0 first at decision 11 and reached region 1 at decision 35. This is a matched witness that inference from visual observations can support graph steering without live pose on one start. The model still learns its graph and associates observations with bins from recorded privileged pose. [Verified native visual pilot](primary_belief_control_preflight.json)

Jobs 8988007–8988022 compare the three modes across all 16 DG identities, both physical requests and the four prespecified resets. They reuse the sealed pilot and verify the same starts within each three-mode comparison. The privileged arm can be checked against the sealed archive-only graph from the previous panel. This measures generalization over DG and reset rather than selecting the successful witness.

## Graph nodes learned without position or heading

The [visual graph](visual_graph.py) fits a prefix of farthest-first cosine prototypes on frozen pre-DG visual observations. Both source and successor nodes are assigned from visual observations alone, then the original empirical first-arrival solver uses the recorded actions. A toy test composes two tapes without any pose inputs and chooses different actions for two exemplar goals. Given two archive observation exemplars, the planner assigns target and rival as the corresponding prototype nodes. A pair that maps to one node supplies no distinguishable command for this representation.

Audit 8988028 compared three prespecified prototype resolutions using blocks 32–43 for the graph and 44–47 for held-out observations. With 128, 512 and 1,024 prototypes, observed successor support was 3,684, 2,587 and 1,826 of 4,096 transitions. The nearest prototype's recorded pose was within 100 world units and 20 degrees on 93, 180 and 292 queries, respectively. On the registered occurrence commands, assigned prototype observations were physically local on 380/4,927, 116/1,105 and 49/416 held-out assignments. Two DG pairs merged at 128 prototypes, one at 512, and zero at 1,024. Greater resolution improves physical specificity but loses some empirical transition support. Even 1,024 prototypes left a wide gap to physical localization. High held-out discrete transition support in the coarse graph can coexist with spatial aliasing. [Matched graph audit](primary_visual_graph.json)

Native preflight 8988040 tests the middle 512-node resolution on DG0, whose two exemplars remain distinct. It compares with the already studied pose-labeled graph using framewise visual belief, then checks physical arrival from the same reset and decision budget. The prototype graph receives frozen observations and primitive actions for graph construction, and two archive view exemplars for its commands. The physical atlas was used to enroll and score the comparison. The graph builder and live action selection do not receive coordinates. Analysis 8988026 remains queued behind the separate all-DG vision panel, with parity checks against all earlier privileged trajectories.

## Short visual context and native observation-only control

Job 8988044 evaluated 512 visual prototypes on 4,096 held-out transitions, giving all arms the same successor label space. The contextual models used the preceding action, preceding visual prototype, or both. Each contextual action estimate needed evidence from at least two exploration tapes; otherwise it fell back to the current-visual model.

| Context | Contextual transition used | Mean probability of observed successor | Modal successor accuracy | Nearby matching reference |
|---|---:|---:|---:|---:|
| Current visual prototype | 3,991 | 17.7% | 27.5% | 716/4,096 |
| Previous action | 2,990 | 18.6% | 26.3% | 429/4,096 |
| Previous visual prototype | 1,628 | 19.2% | 26.0% | 466/4,096 |
| Previous view and action | 1,007 | 19.0% | 26.6% | 467/4,096 |

The current-visual arm uses all observed action records, including those from one tape. Adding short context modestly raised the probability assigned to the observed successor but reduced modal prediction and 100-unit, 20-degree physical matching. No tested context resolves visual aliasing reliably. A qualifier that only improves transition likelihood can still degrade the geometry required for navigation. [Held-out per-tape results](primary_visual_context.json)

Native job 8988040 exactly reproduced both earlier framewise vision paths using the graph built from recorded pose. Both reached their requested regions first at decision 11. The graph built directly from visual prototypes chose the same physical region under both requests at decision 15. It was correct for one occurrence and rival-first for the other, and it never entered the other region in either run. Every action before those entries came from the graph rather than fallback. This establishes loss of physical command discrimination in this matched start after removing pose labels during graph construction. The all-DG evaluation of the pose-labeled, vision-at-execution graph continues separately. [Verified native comparison](primary_prototype_graph_preflight.json)

## Short-sequence evidence for visual correspondence

Job 8988061 reranked the same 32 current-view candidates using the preceding eight views. The action-aligned variant used only the preceding lags with a matching action suffix. Candidate selection and scoring received no pose. On 3,984 held-out observations, 2,465 had a close candidate within 100 world units and 20 degrees in the shortlist. The top current view was close on 793 observations. History reranking dropped to 632; action-aligned reranking reached 775. The extra history did not recover the available geometric matches. [Sequence matching audit](primary_visual_sequence.json)

Job 8988064 separately qualified cross-tape matches by recorded future actions and their visual effects. This is training-time evidence for graph links from already observed sequences, not future data available to a live controller. It only compares a reference if it executed the same first one, two, or four actions, then reranks by current and successor view similarity. From 4,048 held-out observations, current-view matching found 830 close matches. One-action matching found 493 among 4,029 accepted, two-action matching found 252 among 3,047, and four-action matching found 76 among 968. Matching a fixed action word sharply reduced graph-link coverage without improving physical precision. [Action-effect transport audit](primary_visual_transport.json)

## Prespecified first two resets of the native vision panel

The first two of four reset seeds (847000 and 847001) are complete for all 16 DGs. All privileged graph paths passed exact parity with the sealed baseline. Excluding four requests initially inside a region, privileged pose, framewise vision and action-filtered vision entered the intended region first on 29, 18 and 27 of 60 eligible commands, respectively. Their rival-first counts were 12, 16 and 17, and their eventual target arrivals were 32, 25 and 32. The action-filtered vision controller leads framewise vision on this initial physical slice, despite worse offline top-pose localization. The two remaining resets are still running, and this slice does not select a final controller. [Matched two-reset counts](primary_belief_control_first_two.json)

## Can an inverse-action objective recover physical occurrence identity?

Inverse dynamics predicts the action from the current and successor observations. A turn or translation can create a consistent visual change across physically different junctions, so both junctions can share an embedding that predicts the action perfectly. In the [two-junction toy check](test_visual_embedding.py), the same current observation and motion cue identify the past action in every transition, while the two junctions require opposite actions for the requested goal. Choosing from the aliased observation succeeds on half the starts. The corresponding goal-control requirement is to preserve the ordering of candidate actions by their expected first-arrival values for each request and remaining horizon.

Job 8988071 fitted a 64-dimensional bottleneck from the same frozen pre-DG visual input on reward-free tape blocks 32–43. Both fitted arms used the same standardized 192-dimensional random projection, reconstruction loss, initialization, minibatch orders, and 20 epochs. One arm added the loss for predicting the recorded five-way primitive action from the pair of embeddings. Position data entered only the held-out scoring. On blocks 44–47, each of 981 DG entry observations retrieved its nearest cross-split reference entry for the same DG. All 981 had a reference.

| Visual key | Within 100 world units | Within 200 world units |
|---|---:|---:|
| Frozen pre-DG | 147/981 | 201/981 |
| Standardized random projection | 135/981 | 189/981 |
| Reconstruction bottleneck | 125/981 | 173/981 |
| Reconstruction and inverse dynamics | 131/981 | 177/981 |

On the uniform-action probe tapes the inverse head predicted 70.6% of recorded actions, versus 22.6% for the untrained inverse head in the reconstruction arm. The addition recovered six 100-unit matches relative to reconstruction and still trailed the unfitted input. This one-split result provides no reason to replace the frozen key in the native controller. It measures entry retrieval on held-out reward-free trajectories, so it leaves action-ranking agreement and closed-loop pickup unmeasured. To qualify another learned key, use held-out agreement with first-arrival action values before scheduling fresh navigation episodes. [Exact per-DG and training results](primary_visual_embedding.json)

Job 8988167 applies that action audit to the same four keys. The graph, 32 visual neighbors, belief update, fallback, evaluation states, and physical occurrence requests are shared. Known recorded pose supplies the reference graph action value. This score measures agreement with the archive graph on held-out observations. The graph itself remains an empirical approximation. The frozen-key arm can be checked against the existing action audit before ranking any fitted key. The earlier attempt, 8988113, stopped before scoring because the fallback archive handle shadowed the fitting function.

The corrected audit reproduced the frozen-key totals on every held-out block. Among 73,344 supported state-command queries, framewise belief with frozen features chose a graph-optimal primitive for 47,041 queries. The random projection chose 46,579, reconstruction chose 45,550, and the additional inverse objective chose 45,438. Mean graph regret increased from 0.356 for frozen to 0.377 for the inverse-augmented encoder. Filtering with the archived transition model preserved the frozen key's lead. The apparent benefit of the inverse objective over reconstruction in physical retrieval did not carry to these action rankings. [Matched per-block action audit](primary_visual_embedding_actions.json)

## Completed native physical-occurrence panel

Jobs 8988007–8988022 sealed all 64 matched DG-by-reset packets. Analysis 8988026 verified exact action, winner, position, physical-arrival, terminal and fallback parity between the privileged pose arm and its previously sealed baseline. Each arm ran both requests per packet for up to 128 decisions. Four commands began inside a region and were excluded consistently across all arms.

| Live state input | Intended region first | Rival region first | Eventual target | Occurrences reached first at least once | Both commands successful from the same start |
|---|---:|---:|---:|---:|---:|
| Privileged pose | 43/124 | 20/124 | 49/124 | 26/32 | 7/64 |
| Frozen vision, framewise belief | 39/124 | 32/124 | 51/124 | 25/32 | 3/64 |
| Frozen vision, action-filtered belief | 45/124 | 24/124 | 53/124 | 29/32 | 6/64 |

The action-filtered controller reached at least one requested physical occurrence for every DG. Three commands never reached the intended region first across the four starts. They requested DG5 region 1, DG13 region 1, and DG15 region 0. Relative to framewise vision, it gained 26 intended-first arrivals and lost 20, improving two of four reset totals. Its median successful first-arrival time was 73 decisions versus 50 for framewise vision, conditional on different sets of successful paths. Graph actions directly preceded 44 of its 45 intended-first entries. The narrower paired criterion, where either request reaches its own region before the other from the same start, succeeded for only six DG-by-reset pairs. The graph still uses privileged pose during reward-free construction, and its actions have limited coverage even when supplied with live pose. These results establish a useful contribution from action history under some native conditions and leave reliable arbitrary physical subgoal control and downstream pickup unresolved. [Per-DG outcomes, paired differences, and timing](primary_belief_control_results.json)

## Prefer earlier arrival at equal modeled success probability

The bounded first-arrival solver maximizes modeled success by the deadline. It currently breaks ties by primitive action index. In a deterministic graph where action 0 waits and action 1 goes directly to the target, both actions have success probability one whenever at least two decisions remain. The index rule can spend every spare decision waiting, leaving no slack for an unexpected action outcome in the environment.

Among actions that attain maximal first-arrival probability, choose the action with the least expected time on successful paths. At each state and remaining horizon, carry $P$, the probability of reaching the target before the rival and deadline, and $M=E[T\,\mathbf{1}_{\rm success}]$. For each action, update $P_a=E[P']$ and $M_a=E[M'+P']$ on its observed successor distribution. The target boundary has $(P,M)=(1,0)$ and the rival and unsuccessful deadline have $(0,0)$. Maximizing $P_a$ before minimizing $M_a$ is equivalent to minimizing conditional time among tied positive probabilities. It leaves the modeled optimal success probability unchanged by induction. The same two action quantities can be averaged over the existing visual belief before choosing. This adds neither a discount parameter nor a state feature. It can only change a decision when the two estimated success probabilities tie.

The [toy tests](test_pose_control.py) reduce an eight-decision wait-and-arrive policy to one decision and preserve a slower action when its arrival probability is higher. Audit 8988373 used the same archived graph and held-out origin-command cohort as the action-ranking audit. Among 73,344 supported queries, the rule changed the first action at the recorded pose on 29,602 and reduced modeled conditional time on 72,963, by a mean of 81.0 decisions across all supported queries. The estimate evaluates the graph's own transition model. It gives no direct estimate of the gain in real DMLab.

The audit also resolves a coverage question from the previous panel. Framewise vision reached each of the filtered policy's three missed occurrences first at least once. The privileged-pose arm did so for DG5 region 1 and DG15 region 0, and never reached DG13 region 1. Those are controller comparisons using one fixed archive. They rule out strict physical inaccessibility on this enrollment and leave room for both belief errors and model dynamics to affect the gap. [Matched audit and per-command timings](primary_earliness.json)

Native pilot 8988519 runs both requests for DG13 from the first fixed reset, 847000, before broader release. Both arms use the same history filter, transition graph, donor, and decision budget. The experiment changes only action-index ties. The [native scorer](score_early_belief.py) requires exact original-history trajectory parity with the sealed panel before accepting candidate results. The first attempt, 8988511, exited before execution because it picked up an older workspace module with the same import name. The corrected release binds the feature-capture, split and trajectory modules from the authenticated reference release under the names expected by the local worker. The pilot was selected after examining coverage and is an integration check. Any broad efficacy claim requires all registered DG commands and resets.

The [print-reviewed panel](submit_early_belief.sh) registered parity gate 8988523, one independent job per DG (8988524–8988539), and aggregate 8988540. The DG13 job skips the existing pilot packet. The gate must pass before any full-panel commands execute. The candidate release manifest SHA-256 is `7161d684a33841ae8751f95fd378c1e880ff8c20d932deb3187c0c3db1284c08`, and the scoring and execution wrapper manifest SHA-256 is `cbdafe52273953b0e017ba7df0ea524d2185f66bbed0bc2f9fb645dab3a7bfd0`.

The pilot and parity gate completed. The candidate took exactly the same actions for both requests as the baseline. Request 0 reached neither region, and request 1 reached region 0 first at decision 26 and never reached region 1. Thus the large modeled advantage at known poses did not affect this start when selecting actions from a visual belief. Averaging over uncertain states can remove ties that occur at individual poses. The all-DG experiment has started and will measure how often this happens across the rest of the panel. [Verified native pilot](primary_early_belief_preflight.json)

The completed panel verified exact baseline parity on all 64 packets. The tie-break changed actions on 32 of 124 eligible command paths. It gained zero and lost one intended-first arrival, producing 44/124 versus 45/124. Eventual arrivals likewise fell from 53 to 52, and rival-first remained 24. Both policies reached 29/32 occurrences first at least once and succeeded on both commands from the same start in 6/64 pairs. This rule does not improve physical control on the native panel. [Full paired native results](primary_early_belief_results.json)

## Recover visual hypotheses when the transition prediction lacks support

The existing belief filter spreads its recovery mass over every graph state before multiplying by the likelihood of the 32 retrieved views. This can let a small erroneous prediction dominate the posterior if it overlaps any retrieved view. A toy case has a 2% prediction on an incorrect visual candidate, 98% on states outside the retrieval, and a distinct correct candidate. Dividing the recovered mass over thousands of graph states gives the 2% wrong prediction most of the posterior.

Let $e$ denote the retrieved likelihood and $p$ the pose prediction under the last action. Retain mass $z=(1-r)\sum_{i:e_i>0}p_i$ in the transition-supported component, where $r$ is the existing recovery floor. Within that component, normalize $e_i p_i$. Allocate the remaining mass $1-z$ to the framewise distribution proportional to $e$. This rule treats the candidate set as the observation-support test and preserves the smaller probability assigned to a weak but compatible prediction. Full incompatibility yields framewise inference. The retrieval set can itself omit the correct state, so the change needs held-out evaluation of both state inference and goal-directed actions.

Audit 8989567 reused the held-out reward-free tapes and the original graph and reproduced both legacy action baselines in all four blocks. With known pose, the early-arrival tie-break changed 29,602 of 73,344 supported choices. After averaging over visual hypotheses it changed 170 with framewise vision and 338 with the existing history filter. These are replay decisions at the full remaining horizon, so the proportions do not bound native changes at shorter horizons or on different paths.

| Belief update | Exact pose bins | Within 100 units and 20 degrees | Graph-optimal action |
|---|---:|---:|---:|
| Framewise | 443/4,096 | 837/4,096 | 47,041/73,344 |
| Existing history filter | 333/4,096 | 647/4,096 | 43,483/73,344 |
| Recovery within visual support | 434/4,096 | 825/4,096 | 46,290/73,344 |

The [toy test](test_pose_belief.py) verifies recovery in the low-overlap case and exact reduction to framewise inference when none of the predicted states has visual support. In replay, the revised rule closed most of the gap between the original filter and framewise vision on both measures. The old history filter performed better than framewise in the completed physical panel. The replay ranking therefore cannot select a native controller. [Per-block localization, action and tie audits](primary_visual_recovery.json)

Native pilot 8989625 tests both DG13 requests from reset 847000 using the same controller and graph with the revised belief update. The scorer compares with the repeated history filter and the authenticated framewise paths. The pinned release manifest SHA-256 is `457e7a84a1269dc0ce0068742ae5f10d7c7ab4a47c2d4ff21922b58eaf9d763f`.

The pilot matched the original filter's sealed paths exactly. Under request 1, recovery entered the rival at decision 18 and the requested region at 125. Both original filters missed the requested region on that command. Under request 0, recovery and the original history filter reached neither region, while framewise reached the requested region first at decision 11. Recovery changed 101 and 99 of the 128 actions for the two commands relative to the original history filter. The pilot therefore establishes a real change in one eventual arrival and leaves the intended-before-rival count at zero. [Matched native paths and endpoints](primary_compatible_belief_preflight.json)

The same [parity-gated submission workflow](submit_early_belief.sh) registered gate 8989642, jobs 8989643–8989658 for the 16 DGs, and aggregate 8989659. It reuses the pilot packet and includes all four previous reset seeds. The aggregate also scores the authenticated framewise reference from the preceding panel. The panel manifest SHA-256 is `e5302a4b9ba2422a936b868c7b015c5d7fc1336d5788689e83272ff91ec5bf00`.

The completed panel verified exact baseline parity on all 64 packets. The revised filter reached the intended region first on 39/124 commands, versus 45/124 for the original filter and 39/124 for framewise vision. Relative to the original filter, it gained 17 intended-first events and lost 23. Eventual arrivals were 45, 53, and 51 respectively. The revision reduced distinct requested-first occurrence coverage from 29 to 25 of 32 and kept the number of starts where both requests succeeded at 6/64. The pilot gain and replay action-score improvement did not generalize to closed-loop arrival. Keep the original history filter as the current native baseline. [Sealed paired recovery results](primary_compatible_belief_results.json)

## Ground a target specified by a remembered view

The pose-labeled graph currently receives the physical centers of both command regions. To issue a new command by example, query the existing visual localizer with the goal view and decode a target center from its hypotheses. If a command succeeds within radius $R$, the Bayes decision under the visual state belief $b$ selects the graph location $c$ with greatest mass $\sum_{s:\lVert x_s-c\rVert\le R}b_s$. Nearest-view lookup instead chooses one heading at one location. Pooling can recover a destination supported by several views and headings, while preserving disjoint hypotheses instead of averaging their coordinates across the map. This decision still uses the pose-labeled graph at construction. At command time the input is a feature vector from the frozen visual encoder.

The comparison uses $R=200$, the existing physical arrival tolerance, and the same top 32 visual neighbors. Treat the first 256 observations of each tape in blocks 44–47 as unlabelled goal queries. Build the map from blocks 32–43 and use the recorded positions only to score the chosen centers. Include silent observations and all DGs. Report how many queries had a correct candidate within 200 units in the retrieval set, the accuracy of nearest view and pooled mass, and centers formed from graph locations beyond the shortlist. A result here qualifies target specification only. A subsequent matched native test must still navigate to the physical region requested by the view.

Audit 8989636 scored all 4,096 held-out queries. A correct center existed in the top 32 candidates for 3,390 queries. Nearest-view lookup was within 200 units on 1,063 and mass pooling on 997. Pooling declined in each of the four blocks. It picked a center outside the shortlist on 1,553 queries, with 337 of those centers within 200 units. At the stricter 100-unit tolerance nearest-view lookup scored 856 and pooling scored 517. The rank-weighted visual likelihood does not support a reliable single-view goal decoder here, even when the map itself is pose-labeled. The large gap between shortlist support and selected-center accuracy identifies where target identification fails independently of navigation. [Per-block and per-DG grounding results](primary_goal_view.json)

## Ground the addressed frame of a remembered clip

The previous sequence matcher requires compatible archived action words; the pose-graph filter can compose individual supported transitions from different tapes. A remembered goal may include actions and views on both sides of the addressed frame. An ambiguous image at a fork may match two junctions, while the result of turning at one of those junctions identifies it. This evidence is available when specifying a goal from a saved clip. During navigation the agent continues to receive only its current and past observations.

Use the existing graph filter forward and a reversed empirical graph backward, pairing each action with its observed predecessor given the successor. Compare the inference at the addressed frame to that from a single view. With a uniform reference prior and calibrated observation and transition models, the two posteriors share the center likelihood $e$. Their product divided by $e$ combines distinct past and future evidence without counting that view twice. The native sparse graph and rank likelihood are approximations, so this is a candidate rule rather than a calibrated posterior. Test four actions on each side, retaining the action-compatible recovery rule for both directions. Both filters fall back to the center likelihood when their predictions are incompatible with it. All endpoint scores use one shared eligible population of held-out observations.

Audit 8989670 scored the same 3,984 eligible centers under all four treatments. The toy fork was disambiguated by its successor view. In DMLab the number of centers grounded within 200 units was 1,026 using the single view, 1,026 using the past, 1,006 using the future, and 1,014 combining both. The combined rule changed 1,723 estimated locations, improving two of four blocks. At 100 units it fell from 826 to 771. The short clip and this empirical graph do not resolve the single-view grounding limit. [Matched clip audit](primary_goal_clip.json)

## Share demonstrated turn effects across graph locations

The pose graph assigns zero transition mass to an unobserved action at a node. Some gaps need new movement experience. In-place turns can instead share a measured action effect across positions. Estimate a subdistribution over nonzero heading changes within the same spatial cell, pooling the original reward-free tape transitions by primitive action. Only use this subdistribution for missing state-action rows, and only allocate probability to successor headings already present in the same graph cell. Retain the remaining probability as unresolved. This excludes unobserved translation and preserves all measured rows. The toy case tests connection to a route after an unseen turn and verifies that a 50% chance of leaving the cell does not become a certain turn.

The empirical gate holds out complete tape blocks. It asks how much probability is allocated to the actual held-out successor on missing state-action rows and whether the additional rows increase graph support for registered commands. Extra graph paths alone do not establish native control. The graph still uses recorded position and heading, so this isolates transition coverage before changing visual state inference.

Audit 8989681 learned nonzero rotation mass for actions 3 and 4 and zero for the other three. It filled 2,958 rows while preserving all 7,171 observed rows. At known states, the held-out tapes contained 400 turns with no recorded state-action transition. The shared model assigned a successor to 303 and gave the true successor positive probability for 153. Summed probability assigned to the true successor was 79.5 across all 400 missing turns. Bounded modeled paths increased from 73,344 to 74,975 of 77,236 eligible held-out state-command queries. The improvement is in transition and modeled path coverage. [Action-specific audit](primary_shared_turns.json)

Native pilot 8989693 tests the original graph and the graph with shared turns from recorded live pose, for both DG13 commands from reset 847000. The scorer requires exact parity with the sealed pose-based paths from the preceding panel. This test isolates whether additional graph transitions can cause better physical navigation before changing the visual update. Its release manifest SHA-256 is `3d890ed261123b7d893896ea49818ade9b3090de093c4e054fb07abb9b20ac39`.

The pilot passed exact baseline parity. The original controller reached neither region under either request. Sharing turns reached region 0 first under request 0 at step 65 and region 1 first under request 1 at step 92. This is a fixed-start witness of physical selectivity with privileged live pose. It uses one DG and reset selected for diagnosis. [Paired executed trial](primary_shared_turns_preflight.json)

The [coverage comparison](submit_early_belief.sh) registered parity gate 8989710, jobs 8989711–8989726 for the 16 DGs, and aggregate 8989727 on all four previous resets. The panel manifest SHA-256 is `aa92b1c4b5600263007878112f61db0d32eac3d54a5bc95c75020a27499df319`. Independently, pilot 8989735 tests the same planner change with the original history filter and vision-only action selection. The inferred belief uses the same archived transition model in both visual arms. Only planning can use the added turns. The visual pilot manifest SHA-256 is `fe582d236a11a8e2f7824db634f655cfa876f5f56f9c0c7c5caa60656e103ce3`.

The completed pose-based panel verified exact baseline parity on all 64 packets. Sharing turns changed 71 of 124 eligible paths and produced 45 intended-first arrivals versus 43, with six paired gains and four losses. Eventual target arrival stayed at 49/124 because eight gains and eight losses canceled. Requested-first coverage rose from 26/32 to 28/32 physical occurrences, and both policies succeeded under both requests from the same start on 7/64 comparisons. This is a modest coverage gain with known live pose. It does not extend the DG13 pilot's gains to reliable arbitrary reaching. [Full matched pose-based results](primary_shared_turns_results.json)

### Can the same turns improve the visual belief?

When a command selects a turn the original graph never saw at the inferred pose, the baseline filter discards probability from that state. Planning can predict a useful orientation change while inference forgets the hypothesis as soon as the agent executes it. Supply the learned subdistribution to both computations. The missing mass still follows the original filter's recovery rule. No previously recorded transition changes. A four-way replay comparison crosses the original and expanded graph with the original and expanded filter. Use the same frozen visual observations, fallback, pose targets and query cohort throughout. Score exact and nearby localization independently of action agreement. Use one fixed reference planner at the recorded poses for action regret, so changing the planning graph cannot redefine the answer key.

Audit 8989771 reproduced the original filter and planner scores in every held-out block. Out of 73,344 supported queries, the original chose 43,483 graph-optimal actions. Adding turns only to planning raised this to 44,605. Adding them only to filtering fell to 43,293. Adding turns to both reached 44,808. The expanded filter alone reduced exact localization from 333 to 325 of 4,096 observations and nearby localization from 647 to 640. Most of the replay improvement comes from planning. The extra agreement from expanding both does not yet justify replacing the inference rule in the native comparison. [Matched factorial replay](primary_turn_filter.json)

The vision-only pilot 8989735 ran on node n3107, which reported `MIXED+COMPLETING+NOT_RESPONDING`. Slurm step accounting failed to communicate with the node. The job timed out without a sealed result. Replacement 8989806 is pinned to the same release, DG, and reset, and excludes n3107. The pose-based coverage shards ran on different nodes.

## Plan through the observation produced by an action

The visual planner currently averages the known-pose action value under its pose belief. Its continuation assumes that the correct pose will be available for the next choice. At an aliased fork, this can rate a blind advance above a turn that reveals which route leads to the goal. The failure occurs even with correct dynamics and a calibrated initial belief. In a toy fork, blind advance is certain to go to one of two indistinguishable states that require opposite actions. A revealing turn has a 5% chance of failure. The known-pose continuation rates blind advance at 1 and the turn at 0.95. With the actual observation available on the next step, the attainable values are 0.5 and 0.95.

Use the existing first-arrival table beyond one explicitly observed step. For each initial action, predict the next pose distribution. Account for immediate arrival at the intended region and terminate branches that reached the rival. For each possible next visual symbol, maximize the following action's probability-weighted value over the nonterminal poses that can emit it. Sum across symbols. This backup models one future visual decision before returning to the same pose-based continuation. It values information only insofar as it can improve physical arrival on the current command. Fit the observation kernel by counting frozen visual prototype assignments in the reward-free graph archive. Keep the existing visual belief for the current state. The replay gate compares identical dynamics and starts with and without the extra backup.

The [fork simulation](test_belief_lookahead.py) recovers the revealing action and checks that intended and rival boundaries stop continuation. Audit 8989820 scored 61,062 state-command queries on the held-out uniform-action tapes, with the shared-turn model fixed. The new planner changed 11,944 initial choices. It matched 3,083 nonterminal two-step logged action sequences, compared with 3,044 for the original. The inverse-propensity estimate of modeled continuation after the two actions increased from 0.902 to 0.939. Two of four blocks improved, with the pooled gain driven by block 45. Actual arrivals during the two-step intervention get boundary values. The continuation of nonterminal paths is supplied by the graph. The score therefore qualifies a native comparison and does not establish a physical-arrival gain. Finite-sample importance weights can yield individual block estimates above one. [Exact per-tape replay totals](primary_belief_lookahead.json)

Native pilot 8989826 repeats both DG13 commands from reset 847000 with the original visual planner, its shared-turn variant, and the shared-turn variant with observation lookahead. The rollout recomputes the lookahead each decision and uses the ordinary one-step rule at the last decision. The scorer requires the original filtered trajectories to match their sealed counterparts. The release manifest SHA-256 is `2bbad88b624bc922c9e563daa60ebbf2f74e8246c95d749d1010979c51df39a3`.

## Plan with uncertainty about a recorded transition row

The empirical Bellman solver assigns all of a witnessed state-action row's probability to its observed successors. Even a single observed successor is treated as certain. This makes a path of singleton observations look as reliable as a path reproduced across tapes. One small change is to put probability $\lambda/(n+\lambda)$ on a transition outside the row's recorded support, where $n$ is that row's sample count. Fit $\lambda$ by predicting whether the successor appears in the fitted row on disjoint exploration blocks. Planning treats the unresolved outcome as a zero-return boundary and carries the supported probability forward. A route with $k$ successive singleton decisions then receives a factor $(1+\lambda)^{-k}$ in its supported-path probability. This is a conservative planning model because some unresolved outcomes may still allow recovery.

Fit the scalar by leave-four-block-out calibration inside the training archive, keeping blocks 44–47 untouched. Audit the ranked actions on the uniform-action tapes in those blocks and verify the logged random seeds. Use one-step importance weighting to estimate how often the selected action's actual successor was in its recorded support. Also score the actual successor under one shared baseline continuation so a policy that repeatedly picks safe stationary actions cannot claim goal progress on support frequency alone. These scores concern one intervention on the logged states. Native closed-loop control must be tested separately.

The [toy check](test_support_model.py) prefers a longer reproduced route over a singleton shortcut when the estimated loss of support makes the shortcut less reliable. Audit 8989703 estimated $\lambda=0.666$. On 1,307 held-out transitions with known state-action rows, 882 successors were in support. The model assigned 922 expected successes and lowered the support Brier score from 0.325 to 0.195.

That calibration gain did not improve action choices. Among 44,758 eligible logged state-command pairs, the candidate changed 21,662 first actions. The importance-weighted selected-action support estimate was 67.9% for the original controller and 61.4% for the candidate. Mean one-step change in shared continuation fell from −0.085 to −0.102. Support estimated from the row count alone did not identify reliable actions for these commands. This candidate does not advance to native deployment. [Calibration and paired intervention counts](primary_supported_policy.json)
