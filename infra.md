# Infrastructure Improvements

Track concrete infrastructure findings here so future threads can reuse
evidence and coordinate improvements. Consult this file before related work;
keep implementation guidance in the canonical workflow documents linked below.

### Preserve the executed baseline when smoothing an action table

The DG-strength and sensory readouts take logarithms of empirical next-winner probabilities. Adding prior counts makes this fit possible and can reorder the greedy actions when action sample sizes differ. In the sensory comparison, one-step command steering rose by 0.180 percentage points against the smoothed baseline and changed by −0.020 points against the original table. Reporting only the first contrast would change the deployment decision.

The [sensory probe](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/sensory_readout/probe.py) checks action parity with the archived policy and scores both controls on identical held-out decisions. For later table extensions, retain the original table actions, the matched preprocessing-only control and the candidate. Verify parity before scoring and report the paired differences against both controls. The completed [architecture comparison](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/README.md#what-to-change-in-the-architecture) meets those checks.

In the [early-action comparison](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/competing_outcomes/README.md), replay estimated +0.65 points more steering from choosing one order-trained action and then resuming exploration. Executing that table for 64 decisions gave 77/240 early arrivals versus 119/240 with the existing planner. Record who chooses the continuation actions for every replay estimate. Before adopting a table, compare the full controller on the same starts and score it both at the handoff and at the final deadline. The scorer now reports both windows. For movement comparisons, truncate all policies at the shortest observed path for each request so earlier successes cannot shorten just one policy’s observation window.

When changing which frozen sensory channels index a route, build each comparison library from the same signed transition rows. A smaller exploration bank can change both arrival and command order by itself. Compare features within that bank and report the larger deployed controller separately. The [native feature protocol](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/visual_routes/native_protocol.md) also binds the blind controller to the candidate's actual library. The [feature checks](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/visual_routes/test_act.py) reproduce consecutive stored keys after command injection and test the blind fallback with each supported feature set.

The [inverse-action audit](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/theory.md#can-an-inverse-action-objective-recover-physical-occurrence-identity) recovered 70.6% of held-out primitive actions while degrading physical retrieval relative to the frozen visual key. When qualifying an embedding for occurrence control, reuse the existing held-out graph and action-value scorer with only the visual key changed. Verify parity against the saved frozen baseline on the same starts and first-arrival requests. The action-value comparison is a qualification gate for live execution, whose scoring still requires the matched physical endpoints.

### Preserve the distribution of starting states when evaluating route transfer

For physical transfer on the checkpoint map, use its rewarded location-3 Lua twin and read the raw terminal episode score. The earlier fixed-reward-site runfiles package on NEMO2 points to a retired source directory. The active checkpoint runfiles already contain the location-3 pair, whose base Lua sources differ only in pickup quantity. The [downstream evaluator](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/downstream/protocol.md) checks that source relationship and the frozen donor hash before acting. Recreate recurrent and controller state and reseed the native environment for each trial. Verify initial pose and camera hash across arms. Record both terminal scores and whether the score belongs to the initial episode so equal-budget actions after autoreset cannot inflate the arrival rate.

The visual belief worker's downstream preflight reproduced the first archived path, then diverged on the second replay of the same reset seed in a reused DMLab object. The archived evaluator used a new object for each replay. The downstream release now creates an independent native instance per trial, checks four archived paths before releasing production, and audits identical paths when the paired arms happen to dispatch the same DG. [Visual belief transfer protocol](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/downstream/belief_transfer_protocol.md)

Buffer-overflow aborts in whole-cell blind job 8992943 and exact-entry blind job 8994962 discarded their in-process arm records. Their schedules were recovered in independent ranges. Exact-entry manager jobs 8994957 and 8994959 then lost their records late in evaluation. The recovery runner now commits every trial and reconstructs the posterior and random-number state from the ordered outcomes. Tests check exact continuation when interrupted during forced exploration, Thompson sampling and held-out selection. Use short native processes with committed progress for long arms. Acceptance requires every reset, command, budget and worker digest to pass the final paired audit. [Recovery job and artifact contract](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/downstream/belief_transfer_protocol.md#exact-entry-panel)

The original transfer panels selected starts to cover one example of every source DG. On 16 different predetermined ordinary reset seeds, the frozen detector instead returned DG4 at every reset, even though all 16 positions and full signatures differed. This makes DG4 arrival from an ordinary reset already satisfied. Sixteen uniform random moves from those same seeds produced ten silent starts and six with a different active DG. Screening out silent starts or replacing seeds to balance the winners would change the question.

The [prospective verifier](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/route_context/prospective/verify.py) retains every scheduled seed, action prefix and command. It verifies exact starts and goal-blind path equality, and reports paired seed intervals separately for each prefix depth. Check physical poses and full signatures for duplicates, list the observed source identities, keep initially satisfied and unissued commands distinct, and distinguish witnessed reachable misses from unassessed goals. The [registered protocol](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/route_context/prospective/protocol.md) specifies these checks before the trials.

For cross-shard native command comparisons, a matched pose coordinate alone leaves the camera and recurrent-state match unverified. The [endpoint confirmation worker](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/endpoint_prospective.py) fingerprints the names, types, shapes and bytes of all initial signature tensors. The [scorer](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/score_endpoint_prospective.py) requires a single fingerprint per reset and rejects duplicate resets. The first new seed reproduced the same fingerprint on all 32 independently executed commands across the panel's job shards. Keep the parity reset out of the statistical cohort.

A stored-route controller that ignores the request can still far outperform random movement overall yet underperform it for one landmark. In the [matched motor reference](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/route_context/prospective/uniform/README.md), blind routes reached 228/250 interior goals versus 130/250 random, but found DG4 on 5/16 starts versus 13/16 random. A goal-independent motor stream can be run once per origin and cut at each requested winner to estimate blind arrival. Retain the number of executed streams, projected requests, shared-action prefix checks, seed interval and restricted times. Only a genuinely command-dependent controller requires new execution for every distinct command path.

The fresh-reset physical panel's per-occurrence totals retain blind expectation but discard which alternative command reached each destination on each start. The authenticated trajectories can recover that information, but a contextual selector cannot be scored from the lightweight summary when NEMO2 is unavailable. Future reports can preserve a compact reset-by-request-by-executed-command outcome tensor with the matched packet and start digests. Acceptance requires reconstructing the direct and blind totals, then evaluating a held-out selector without exposing same-start outcomes to its choice. [Physical contextual-dispatch scorer](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/score_contextual_prospective.py)

### Interpret a route mismatch at the final decision

On eight fully observed goal timeouts there were 914 successful route selections, each ending in the target within the remaining budget. All 914 must have disagreed with a winner observation, but the actor counted only 913 mismatches when called for the next action. Log or reconstruct the final post-action observation before comparing end-of-query counters with path totals. Exact replay of the unmodified controller with an instrumented observer verified identical actions, observations and poses for every sampled baseline path. [Native mismatch accounting](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/route_feedback/README.md)

The visual fallback study stored aggregate invocation counts, which mixed decisions before and after the target entry and could not distinguish a closed gate from an incorrect maneuver. The instrumented replay uses the same complete action hash and physical record, then stops the diagnostic at first intended entry. For future mechanism comparisons, save compact per-decision gate, action and target-entry indices with the trajectory receipt. The acceptance check is that both policies can be scored on identical histories and that after-arrival interventions can be excluded directly. [Fallback decision audit](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/theory.md#compare-the-fallback-gates-on-identical-histories)

For already saved matched trajectories, the first divergent action and the target entry indices are sufficient to tell whether a divergence occurred before arrival. The [fresh-reset divergence scorer](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/relative_prospective_diagnosis.py) reuses the authenticated paths and accounts for the fact that action $t$ produces observation $t+1$. This avoids rerunning the native panel just to classify the timing of interventions.

The [contingent-controller runner](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/relative_prospective.py) also reuses the earlier worker's matched baseline when evaluating a new action rule. It reads the signed baseline packet before executing the candidate, checks the candidate's reset fingerprint and verifies the reused baseline against its original receipt again at scoring. A local regression test replaces the baseline inside a new packet with a valid new receipt and checks that scoring still rejects it. This saves one native rollout per request without trusting a copied baseline.

### Reuse an executed trajectory when a new route selector chooses the identical tape

The two familiar-start selectors selected the same exploration tape up to the same target on 200 of 240 requests. Re-executing all 240 would run 200 redundant trials. The [route verifier](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/ordered_routes/verify_familiar.py) re-derives both choices from the original signed reward-free tapes, binds each native query to its own release and exact start, and checks its executed primitives and DG winners against the chosen tape. It then applies the same independent physical atlas to every path. New execution is required for every changed selection. The same shortcut is inapplicable to approximate retrieval from a different start. [Study and results](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/ordered_routes/README.md)

The [sixteen-move follow-up](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/deep_interior/README.md) filled one empty goal entry after more reward-free exploration. Before reusing any of the other 63 paths, its verifier compared the whole selected action and expected-winner sequences, checked the same start and bound each original receipt. The blind choice was fixed when filling the gap. This kept the original seven-tape failure count available and reduced new goal executions to the one changed request.

### Normalize metadata at replay transport boundaries — 2026-11-27

- **Evidence:** Qualification `8950150` completed 5,000 factual decisions and the frozen/reward-free checks, then failed because Gymnasium's `Discrete.n` is a NumPy integer. JSON rejected it; leaving the same scalar in a tensor checkpoint also conflicts with safe `weights_only=True` loading.
- **Impact:** Durable replay arrays without their completed certificate cannot be treated as qualified training data. The failed payload is retained without inventing a replacement certificate.
- **Improvement/status:** `collector.readout_snapshot` converts the action count once to a Python integer and shares it across JSON and tensor-snapshot metadata. A regression uses actual `Discrete.n`, JSON serialization and safe tensor reload. The unchanged bounded qualification is repeated in a fresh release.
- **Acceptance:** Both real transport formats round-trip, the completed certificate binds the replay and source, and the subsequent fit/evaluation consume that same payload. See the [analysis adapter](hpc_runs/first_hit_control/ANALYSIS_PLAN.md).

### Check evaluator import dependencies in isolated releases — 2026-11-27

- **Evidence:** First-hit qualification job `8949867` failed before loading a model because the October donor source did not include `sf_shared.checkpoints`, required by the current canonical `place_fields.py`. The preceding 98 source/module checks passed because they tested callback syntax and model helpers without importing the actual evaluator entry points.
- **Impact:** A correct model-byte audit and passing isolated unit tests do not establish a complete runtime overlay. The failure consumed no replay or fit budget, but required another scheduler qualification.
- **Improvement/status:** Added an import-only regression for the exact canonical loader and intervention entry points under the declared source root. Stage their dependency closure in a new release while preserving all donor model files. Keep failed-release receipts and use the [standard source qualification workflow](04_implementation/standardized_study_workflow.md).
- **Test-closure follow-up:** Qualification `8950976` stopped in pure tests before fitting or native evaluation: 256 passed, eight skipped, six failed and 19 setup errors. Historical toy tests required desktop GeoMem/runtime paths or unstaged archived toy data; one allocation-absence test inherited the real `SLURM_JOB_ID`. All ten stationary fitter tests and four target-semantic tests passed. Remote qualification must name its production test closure explicitly, with the corresponding fixtures, and isolate environment-dependent unit tests. The guard test now removes the allocation variable explicitly; a corrected launcher can isolate the unchanged archived test process without changing production source or the real native job environment. Preserve the [failed receipt](06_experiments/controllers/fixed_goal_first_hit_20261127/runtime/stationary_launch/qualification_failure/failure_summary.json); passing local toy tests remains separate evidence.
- **Asset-contract follow-up:** Job `8950995` passed 246 tests, the actual cached-start/import probe and the 100-update fit, then the strict source-config guard rejected a rebuilt runfiles directory at a different path before any environment construction. The corrected canonical renderer reuses the qualification and main replay's original asset paths; it leaves the guard, model source, scientific plan and weights unchanged. Preserve completed stages and continue only the missing native stage under a separate composite receipt. Check recorded native overrides when rendering reused-artifact jobs, not only source/model hashes; [correction evidence](06_experiments/controllers/fixed_goal_first_hit_20261127/runtime/stationary_render_correction/receipt.json).
- **Scheduler receipt follow-up:** NEMO's `MinJobAge=300` removed completed qualification `8951028` from the controller before the reviewed full-fit submission. `sacct` retained `COMPLETED 0:0`; a test-only reproduction reported a dependency problem. The first rejected call created no job, but its original stderr was not retained. The corrected wrapper records stdout/stderr/return code, certifies the completed prerequisite through accounting and its artifact gate, and keeps only live dependencies in `afterok`; [submission evidence](06_experiments/controllers/fixed_goal_first_hit_20261127/runtime/stationary_launch_v3/main_submission_verified_dependencies.json). See the canonical analysis guide for this recovery; do not rerun a completed qualification to recreate a scheduler dependency.
- **Monitor handoff follow-up:** The same short scheduler retention applies to dependent analysis jobs. The study's bounded monitors now use accounting fallback and retain source hashes, active session IDs and renewal timing in one [handoff receipt](06_experiments/controllers/fixed_goal_first_hit_20261127/runtime/monitoring/handoff.json). This prevents a new turn from duplicating monitoring or treating an expired scheduler ID as unfinished work. Acceptance is a single live monitor per cohort, explicit accounting state after cache expiry, and hash-verified completed artifacts before scientific aggregation; see the [canonical analysis guide](hpc_runs/first_hit_control/ANALYSIS_PLAN.md).
- **Recovering experimental jobs after an SSH interruption.** Four acknowledged NEMO2 jobs became unobservable from the desktop for over an hour. An active VPN and a completed OTP login did not guarantee that the current network path could reach the SSH service. Check the route to the login endpoint and Freiburg's campus-network requirement before requesting another OTP. The [bounded recovery command](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/native/recover_releases.py) checks the three approved login endpoints, authenticates once when a listener responds, reconciles existing Slurm IDs, and registers the frozen successor packages. Acceptance requires retaining the individual acknowledgments, stopping on authentication failure, and reconciling a submission with an uncertain outcome before issuing it again. [NEMO2 access FAQ](https://wiki.bwhpc.de/e/NEMO2/FAQ)
- **Native startup and accounting.** Discovery job 8967780 stopped before any DMLab decision because the frozen replay-fitting module imports SciPy when the table controller loads. A hash-pinned CPython 3.10 SciPy 1.11.4 wheel in the allocated workspace restored the original module on NEMO2. Slurm’s `sacct -h` printed help and returned success. Use `sacct -X --noheader -P` and validate a numeric row for each requested job. The unchanged controller then completed actual DMLab trial packets. [Native runtime and submissions](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/native/runtime_fix/submission.json) · [Accounting checks](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/native/runtime_fix/sacct_compatibility.md)
- **Native job on an unresponsive compute node.** Occurrence replay 8987431 stopped advancing during map initialization while Slurm still reported `RUNNING`. The node state included `NOT_RESPONDING`, and `sstat` returned a communication failure. The condition recurred on n3107 during vision-only shared-turn pilot 8989735. Replacement 8989806 uses the identical release with an `afternotok` dependency and excludes n3107. Check node health and artifact timestamps before concluding a map or model fault. Preserve sealed work and bind successors to the verified result. Recovery is accepted when only one pipeline advances and the full tape receipts verify. [Conditional recovery](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/recover_node.sh)
- **Validate the scorer against the actor-generation source.** The stationary student’s two native callback workers failed before writing a trajectory because their original evaluator predates the fit’s `validate_legacy_certificate` helper. Supplying only the source-hash-verified fit-era helper preserved the evaluator's original certification function. The exact donor decoder and action head then reproduced all 256 stored action selections on NEMO2, with maximum logit error $1.91\times10^{-6}$, and completed the 32 native pilot commands. The DG4 follow-up reproduced this failure under a new worker name, which the original user-site allowlist did not include. Import order alone did not repair it. The new worker explicitly calls the same digest-verified validator installer before constructing the student. Submit just the technical preflight until that worker completes its command panel. Test the readout inside the actual anchored package namespace. [Student startup and parity receipt](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/native/runtime_fix/student/submission.json)
- **Bind exact-start replay to a qualified CPU family.** At a historical prefix of 12 actions and a fresh prefix of eight, Milan (AVX2) reproduced all signature fields bit for bit. On Genoa (AVX512), the image, instruction, position and rotation still matched. Respectively 16 and 17 of the 1,164 recurrent entries differed, with maximum absolute error $3.81\times10^{-6}$ and $1.91\times10^{-6}$. Eight full table source jobs failed the exact gate on Genoa. Qualify short historical and fresh restorations on each candidate CPU family, record per-field comparisons, and constrain matching runs to a family that passes. Restarting only failed source shards on Milan retained all 50 previously sealed commands within the affected table shards. [CPU-qualified comparisons and registrations](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/native/runtime_fix/cpu/cpu_and_submission.json)
- **Acceptance:** The isolated release imports the actual loader/evaluator without a native engine, their resolved files lie in the declared release, donor model hashes are unchanged, and a subsequent compute-node qualification completes collection, fitting and executed evaluation.

The exact-start follow-up first loaded the physical-scoring package ahead of the immutable native evaluator. Its source check stopped job 8978191 before any command ran. Keep the native runtime first during execution, then score the sealed paths in a separate process with the physical-analysis package. The [recall worker](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/route_context/prospective/witness/recall/run.sh) records this separation and uses the same fixed acquisition tapes.

The [early-arrival pilot](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/theory.md#prefer-earlier-arrival-at-equal-modeled-success-probability) exposed a related import-name collision. Job 8988511 loaded a legacy `recover.py` from the workspace before native execution and could not import the frozen feature-capture hook. The corrected release maps imports to the three pinned modules from the successful baseline and includes their bytes in the manifest. An exact parity check on the repeated baseline path is the acceptance gate before the all-DG experiment.

For these occurrence panels, the [shared summarizer](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/summarize_belief_variant.py) replaces repeated manual pooling. It validates all 64 goal-reset keys, arm order, initial eligibility parity and baseline replay parity, then reports paired gains and losses and occurrence coverage with a checksum of the upstream aggregate. Keep the trajectories and full aggregate on NEMO2. The recovery summary reproduces both control counts from the independently archived physical panel.

The native-support analyzer first failed because the unnormalized archive path made sibling-release lookups resolve from the wrong parent. The [support scorer](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/score_native_support.py) resolves the archive path at entry. The focused collector also exposed a missing callback dispatch that exited with status zero and no packet. Its [entry-point check](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/test_collect_policy.py) now verifies dispatch and receipt enforcement. Slurm completion alone remains insufficient for releasing a native-data analysis.

The endpoint replay scorer exposed another missing transitive import in gate 8994938. Gate 8994947 ran the corrected scoring entry point on the already sealed pilot and verified both tapes before further collection. Run the exact analysis command on sealed pilot data to qualify its imports and data contract together.

The visual shared-turn panel reuses a complete matched pilot from the sensing experiment after its dedicated worker timed out on n3107. Gate 8990041 authenticates the source packet, checks baseline trajectory parity, and scores only the enrolled arms. The submission skips that packet, and the summarizer retains both release hashes and their packet counts. The pending duplicate retry is held. When reusing an arm, compare execution sources, preserve the original source receipt, and ensure the aggregate enrolls the packet once. [Vision-only panel protocol](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/occurrence_routes/theory.md#plan-through-the-observation-produced-by-an-action)

### Archive source bytes before concurrent scientific runs — 2026-11-27

- **Evidence:** During the [first-hit graph study](06_experiments/controllers/fixed_goal_first_hit_20261127/README.md), concurrent finite-evaluator reporting and runtime-adapter docstring edits changed two pre-run hashes while a neural fit was executing. Exact originals were recovered; used finite functions were AST-equivalent and the adapter difference was a docstring. Reconstruction was avoidable work.
- **Impact:** A source hash without retained bytes cannot reproduce the precise run after subsequent edits. A valid archive also does not, alone, prove which module was imported.
- **Improvement/status:** Implemented the small `hpc_runs/first_hit_control/provenance.py` helper with six focused tests. It snapshots exact bytes before training, refuses overwrite, detects tampering, and reports archive validity separately from live-file drift. The all-goal extension used it before optimization and completed with all hashes intact. Retain import identity/source checks as well; use [the standard workflow](04_implementation/standardized_study_workflow.md) for actual study releases.
- **Restore follow-up:** The fitted controller now binds its source checkpoint, original configuration, evaluation overrides and source-archive manifest. Reload checks the archived and active decoder, Q-head, core, adapter, detector and layout-validation bytes as well as tensor equality. Model-only tests accept identical files relocated to a new root and reject changed Q-head source or corrupted archives. The complete local first-hit suite passes 89 tests before NEMO qualification.
- **Reused-control follow-up:** The [canonical dependent-analysis adapter](hpc_runs/first_hit_control/ANALYSIS_PLAN.md#reusing-completed-controls) now validates a new readout against the pinned donor StudySpec, parent analysis and completed baseline artifacts. The stationary loader copies both pretrained decoder and original action head and binds their arithmetic sources. Candidate trials and imported source-policy rows retain separate receipts; exact prefixes, full recurrent/physical signatures, and the original issued/missing panel are required. This avoids collecting replay, discovering starts or executing controls again merely to test a different frozen readout. Local tensor/fake-engine checks qualify the artifact contract; native integration remains a separate gate.
- **Acceptance:** A run retains all declared dependency bytes, detects both archive corruption and working-copy changes, and certifies loaded source identity before interpreting results.
- **Artifact-byte follow-up:** The first-hit study's scoped `.gitattributes` preserves captured source, CSV and generated SVG bytes. Default whitespace checking otherwise flags the CSV writer's CRLF and legal Matplotlib SVG path spacing. Keep hashed artifacts intact, while checking active code and reports; do not normalize archived sources or regenerate evidence merely to remove these formatting warnings.

### Reconstruct TorchScript target modules instead of copying trainable parameters — 2026-11-27

- **Evidence:** The first legacy-decoder graph qualification failed before its first optimizer update because a deep-copied trainable `MlpDecoderJit` exposed nonleaf parameters. Freezing the copied target raised an error. The failed pre-run manifest is preserved with the [successful unchanged-budget retry](06_experiments/controllers/fixed_goal_first_hit_20261127/neural_legacy_r1/results.json).
- **Impact:** A normal Python-module target-copy recipe is unsafe for this scripted runtime and can block a valid controller comparison before any learning occurs.
- **Improvement/status:** The toy trainer reconstructs the target through the identical factory under a saved random stream, loads its state dictionary, then freezes it. The replay fitter accepts an explicit target factory and rejects an unsafe deep copy. A focused regression covers the actual scripted decoder.
- **Acceptance:** Online and target state dictionaries initially match exactly, target parameters are leaves and frozen, source parameters stay trainable, and construction does not perturb the intended random sequence. Keep this within the [source and checkpoint qualification workflow](04_implementation/standardized_study_workflow.md).

### Audit final Bellman residuals separately from lagged-target losses — 2026-11-27

- **Evidence:** The stationary first-hit seed-99 sparse controller logged a last minibatch MSE of $1.18\times10^{-10}$ while ranking waiting above a directly available goal. A frozen [complete-replay audit](06_experiments/controllers/fixed_goal_first_hit_20261127/stationary_original_head/final_replay_residual/results.json) gives fresh final-model MSE $1.49\times10^{-6}$; the same last-batch indices give $1.34\times10^{-6}$. Both actions have substantial exact-input support. Waiting preserves the physical node but shifts CA3, so its actual successor must be used.
- **Impact:** A small lagged-target training loss can be mistaken for convergence or correct action ordering. Mean residuals also hide errors relative to a small action gap, and physical-state self-loop reasoning can use the wrong recurrent successor.
- **Improvement/status:** Added a model-free residual adapter that reuses factual all-goal target construction, checks saved weights and input hashes, evaluates the final model against itself, and reports per-goal ranges and errors. It preserves the original logged loss; the old target weights were not saved and cannot be reconstructed without rerunning training. The main finite-horizon fit already has a separate frozen diagnostic stage in the [analysis workflow](hpc_runs/first_hit_control/ANALYSIS_PLAN.md).
- **Acceptance:** Final weights remain unchanged; all factual labels and masks reconcile; stale training loss, fresh residual and executed control appear separately. No small sampled residual is presented as a uniform Bellman certificate or a substitute for matched-command trials.

### Verify receipt and active execution when handing work to another chat — 2026-11-13

- **Evidence:** The exposed app tools lacked thread creation. The supported
  persistent `codex exec` CLI created the [CA3 study chat](codex://threads/01a1d53f-5f86-7a52-bd4d-d4b86df57260),
  whose saved turn metadata confirmed `gpt-6-astra` and `xhigh`. App title/read
  operations verified receipt. A later app status snapshot reported
  `notLoaded`/`interrupted` even though the CLI writer and its implementation
  stream were active; an attempted resume was rejected as an active-writer
  conflict without creating another execution.
- **Impact:** A status snapshot alone can misclassify a CLI-owned chat and
  encourage unnecessary resumes. A queued message alone does not establish
  that implementation or job submission has begun.
- **Improvement/status:** Documented and used: verify the chat ID, actual model
  metadata, recipient acknowledgement and advancing execution stream. Send
  follow-ups with `codex queue` to the existing thread. Keep remote access
  prerequisites and actual Slurm receipts separate from chat delivery. The
  [durable handoff](05_plans/ca3_action_transport_dmlab_handoff_20261113.md)
  records scientific scope and delivery; use the
  [canonical study workflow](04_implementation/standardized_study_workflow.md)
  for the experiment itself.
- **Acceptance:** One receiving chat is linked, the requested model/effort is
  verified, substantive execution is observed, no duplicate writer starts,
  and the user-facing status distinguishes local work from submitted jobs.

## Find an issue by problem

This is a dated issue log. The links below are shortcuts into existing entries;
read each entry's status and remaining acceptance criteria before starting work.
Some entries under **Open Improvements** contain completed fixes and later
follow-ups, so the section name alone does not establish their current status.

| Problem | Start here |
| --- | --- |
| Finding the right file or current report | [Repository navigation](#repository-navigation-and-duplicate-provenance--2026-10-02); [result ownership and freshness](#result-reports-need-a-stable-owner-and-freshness-check--2026-10-02) |
| Reviewing or launching a study | [Output-path audit](#audit-declared-output-root-against-generated-training-directories--2026-10-09); [explicit submission mode](#canonical-launcher-submission-mode-must-be-explicit--documented-2026-09-22) |
| Collecting results or recovering a stalled collection | [Analysis availability](#validate-analysis-availability-before-a-batch-collection--2026-10-10); [bounded collection and recovery](#bounded-progress-and-recovery-for-canonical-online-collection--open) |
| Missing place-field, trajectory, graph, or control evidence | [Analysis completeness](#complete-spatial-and-control-analyses-must-ship-with-study-results--2026-10-07); [evaluation-environment provenance](#record-the-evaluation-environment-in-historical-field-manifests--2026-10-09) |
| Rebuilding a figure from the correct measurements | [Paired source tables](#keep-authorized-paired-source-tables-with-cross-regimen-figures--2026-10-13); [field arrays and occupancy metadata](#keep-figure-ready-field-arrays-with-occupancy-metadata--2026-10-12) |
| Figure readability or export layout | [Final-size result panels](#size-compact-result-panels-for-the-final-conference-page--2026-10-12); [COSYNE evidence-plot rendering](#cosyne-evidence-plots-need-a-final-size-rendering-path--2026-10-11) |
| Historical configurations or pinned references breaking | [Archived configuration compatibility](#reload-archived-configs-through-a-versioned-compatibility-layer--2026-10-09); [immutable study references](#keep-immutable-study-references-valid-when-reorganizing-reports--2026-10-09) |
| Markdown display or previously completed work | [Math rendering](#markdown-math-rendering-across-viewers--2026-11-02); [completed improvements](#completed-improvements) |

For routine study work, begin with the [latest workflow entry](hpc_runs/intrmotiv_study/LATEST.md)
and [standardized workflow](04_implementation/standardized_study_workflow.md).
Scientific evidence gaps belong in the [open-analysis register](06_experiments/open_analyses.md);
use this log for the infrastructure needed to resolve them.

## Markdown math rendering across viewers — 2026-11-02

- **Evidence:** The user confirmed that LaTeX Delimiter Renderer 1.0.4 works in GeoMem. Its checksum-verified release was installed and enabled in all seven active/configured Obsidian vault directories under Projects, including the Projects root; archived GeoMem material was excluded.
- **Resolution:** Future equations use backslash delimiters, as specified in [AGENTS.md](AGENTS.md#markdown-math-formatting). Keep one Markdown source; no manual delimiter conversion or parallel PDF is required for this compatibility issue. Install the plugin per new vault, preserve other enabled plugins, and reload already-open vaults.
- **Validation:** Release hashes and enabled-plugin configurations were checked. GeoMem visual rendering was confirmed by the user; other vaults still require reload and visual confirmation. Do not claim plugin binaries or rendering state synchronize automatically to other hosts.

## Open Improvements

### Separate action-history sufficiency from learned composition — 2026-11-11

- **Evidence:** The [parallel-action-register probe](06_experiments/ca3_goals/parallel_action_register_probe_20261111/README.md) reuses the existing CA3/action-history adapters. A 64-unit nonlinear readout reached 96.25% matched-order direction accuracy on held-out complete words, but failed on longer words that also changed landmark age. A supplemental fixed-age control recovered 76.22% longer-word direction accuracy while endpoint RMSE remained no better than unordered actions. A register-only known-dynamics interpreter reconstructed every endpoint exactly.
- **Impact:** Random row splits can leak action words across landmark identities; a sequence-sensitive output can be mistaken for accurate counterfactual simulation; unseen memory ages can be mistaken for a pure composition-depth failure.
- **Improvement/status:** Implemented a reusable, CPU-only synthetic probe with complete-word splits, same-history/same-count counterfactual pairs, ordered/unordered and nonlinear/linear controls, a register-only oracle, and an age-matched supplemental protocol. Saved predictions support rerendering without fitting. This is an offline diagnostic, not a replacement for the [standard training/telemetry workflow](04_implementation/standardized_study_workflow.md).
- **Acceptance:** Met for this diagnostic: 20 focused tests pass; both dataset audits verify disjoint words, register-only reconstruction and exact matching for evaluated pairs; per-seed predictions, configs, hashes and figure source are retained. Future learned-tag comparisons must match supervision and report endpoint calibration separately from order sensitivity; do not substitute a known-dynamics tag oracle for a trained competitor.
- **Learned-transport follow-up, 11 November:** The [matched recurrence comparison](06_experiments/ca3_goals/parallel_action_register_probe_20261111/low_rank_recurrence/README.md) learns every action factor from the same endpoint targets and copies baseline predictions exactly. Shared rank-2 fails; per-action rank-2 with a linear readout reaches 100% longer-word endpoints across three fits. The raw CA3 channel is preserved exactly; a guarded no-expiry pooled path matches the full tagged register. All 29 focused tests and 15 checkpoint replays pass. Keep shared-factor and per-action claims distinct, and record state/compute differences rather than describing the comparison as fully resource matched. Per-length readers must normalize serialized count keys and allow absent pair metrics when a held-out length has no valid pairs.
- **Coordinate interpretation, 12 November:** The [kinematics note](02_algorithm/ca3_action_transport_kinematics.md) and checkpoint-only inspector recover position/heading coordinates from the learned readout and forward effect. All three maps have condition numbers 1.83–2.30 and match analytic forward/turn operators within $3.46\times10^{-6}$ Frobenius error. Count forward upper blocks as construction, not independent validation; check lower and turn blocks separately. Preserve checkpoint hashes, affine origin offsets and frame conventions. Five new tests bring the focused total to 34, including a deliberately incorrect turn that must fail interpretation. The reusable shortcut is basis-aligned operator inspection without refitting; raw coefficient plots or commutator norms alone cannot establish physical semantics.

### Export decision-counted flat-reward calibration from the study workflow — 2026-10-15

- **Evidence:** The C01 Figure 2 pull-row audit found 27 archived flat runs, but none varied the dense policy reward; existing `CONSTANT` labels varied encoder event credit. The pinned source's flat reward is a separate `legacy_reward_streams` output. The archived fresh C01 seed-99 history has only 14.6% nonzero decisions over 0–2M frames. The first constant-mode patch would have paid every decision, so its temporal-only qualification was cancelled before calibration. The [corrected qualification](06_experiments/reward_credit/cosyne27_c01_flat_policy_reward_timing_20261015.md) must freeze the fixed post-scale **reward-eligible** mean from exact `intrmotiv/reward/intrinsic_sum`, `intrmotiv/reward/intrinsic_mean`, and `intrmotiv/reward/intrinsic_nonzero_fraction` histories. The canonical collector exports window means but does not certify this denominator or emit a hash-bound calibration record.
- **Impact:** A future flat-reward timing study could borrow a worker-hit constant, average over all decisions, pay previously zero decisions, or silently recalibrate after seeing outcomes, making the timing contrast invalid.
- **Improvement/status:** Pending canonical integration. The study-specific [count-checked calibration reader](06_experiments/reward_credit/calibrate_dense_flat_reward.py) is staged for this qualification. When this pattern recurs, add an optional reward-calibration export to the [standardized workflow](04_implementation/standardized_study_workflow.md) using the same StudySpec identity, event hashes, selected frame window, and verified reward-eligible decision count; keep the constant pinned before rendering production commands.
- **Acceptance:** One command emits a reproducible calibration JSON from a declared temporal reference, rejects mismatched sum/mean/nonzero steps or decision counts, and reproduces the constant used in the submitted StudySpec without reading terminal outcomes.

### Keep authorized paired source tables with cross-regimen figures — 2026-10-13

- **Evidence:** The [worker-regimen box plots](06_experiments/reward_credit/results/cosyne27_worker_regimen_boxplots_20261013/README.md) could verify all high-credit rows and three original-C05 readouts from local artifacts. Original-C05 AUC and original-C15 source summaries remained on NEMO2; automatic approval review rejected copying five private summary CSVs into the worktree. The figure therefore carries a compact seed table and explicit source-status metadata, but those remote readouts were not independently reloaded in this task.
- **Impact:** A future plot revision cannot independently recompute every paired value from the repository alone, and a source handoff can blur the distinction between verified and supplied rows.
- **Improvement/status:** Pending. Extend the canonical [study analysis workflow](04_implementation/standardized_study_workflow.md) to emit an authorized, lightweight paired table with both arm values, exact run identity, metric protocol, and source hashes when the analysis is collected. Keep bulk NPZs and event histories in the allocated workspace.
- **Acceptance:** A local figure rebuild recomputes every plotted difference from that table, verifies five matched seeds per group and source fingerprints, and identifies any arm crossing a learner-patch boundary.
- **13 October frozen-behavior follow-up:** The focused Figure 2 canvas originally copied a readout-layer bits-per-activation box into a section intended to show DG information in bits per step. The 38-model DG paired table existed only on the independently committed fresh-behavior branch, so the canvas now carries a lightweight, hash-recorded DG extract and renders directly from its `bits_per_step_difference` column. Extend the paired export to include explicit layer and unit metadata with each metric, and validate the plot's declared layer and unit against those fields. Acceptance: a renderer fails if a DG bits-per-step card is accidentally wired to a readout-layer bits-per-activation column or if a source table is unavailable from a clean checkout.
- **13 October geometry follow-up:** The frozen-policy summary retained information and reliability but omitted paired DG map cosine and Gaussian peak coverage. Adding them to Figure 2 required a compute-node pass over 152 already completed probe traces (3.9 GB), although the analysis produced only 76 paired-repeat and 38 model rows. The [focused-canvas adapter](07_abstracts/cosyne_2027_submission_draft/figure2_candidates/08_focused_canvas/collect_behavior_geometry.py) now preserves a lightweight, hash-recorded result with matched-bin and matched-unit metadata. Extend the canonical frozen-probe summary to export these two metrics and their spatial support directly from saved maps. Acceptance: rerendering the figure after a layout change reads the paired summary alone, verifies 38 model identities and two repeats per model, and does not scan the raw traces again.
- **14 October story-figure reuse:** Adding the readout-information, DG-cosine, and peak-coverage behavior cards to the [story layout](07_abstracts/cosyne_2027_submission_draft/Figure2_story_README.md) reused the 38-model lightweight tables without rerunning probes. Its builder now matches all model identities across the readout and geometry tables, checks complete NG/UG/FG counts, and records source hashes in the figure manifest; the Overleaf packages include both inputs. The remaining general improvement is to have the canonical frozen-probe export declare metric units and eligible spatial support so a future figure builder can validate those labels without relying on prose. Acceptance: one common summary schema supplies readout and DG behavior metrics with machine-checked layer, unit, support, and repeat count.
- **14 October three-row revision:** The compact story now matches DG, readout-layer-1 bits-per-step, and readout reliability by exact frozen-model identity before drawing B. This avoided relabeling the prior bits-per-activation plot as bits per step. The remaining schema improvement is unchanged: export layer, unit, and support metadata together with each paired metric so a future layout cannot accidentally mix them.
- **14 October DG-only behavior revision:** Switching the story's B panel from readout to DG split-half reliability required a second 38-model extract from the archived all-layer table; the local DG information extract did not include reliability. The story builder now checks exact model identities and records the archive commit and hash. Prefer a single canonical per-layer paired export with information, reliability, support, and units so later panel swaps do not require another historical extraction. Acceptance: either DG or readout can be selected from one checked-in table without re-reading Git history or changing metric definitions.
- **15 October manuscript check:** The DG split-half reliability table has one negative UG model (temporal encoder, constant worker, seed 123), so the selected Figure 2B supports 37/38 positive model differences rather than the 38/38 count from the earlier readout panel. A direct count from [the DG reliability table](07_abstracts/cosyne_2027_submission_draft/data/fresh_behavior_dg_reliability.csv) corrected the manuscript and abstract. When swapping a figure metric or layer, generate its directional count from the plotted source table and validate any manuscript count against that table. Acceptance: the figure manifest exposes per-panel positive/negative counts for the exact plotted cohort, and a focused check catches a conflicting caption or narrative count.
- **15 October whisker follow-up:** The selected Figure 2 inherited minimum-to-maximum whiskers from the author's editable SVG, while its B boxes were drawn separately in the story builder. The selected figure now uses the same Tukey $1.5\times\mathrm{IQR}$ rule in B--D. For C/D, a source-data adapter validates each archived five-seed box against its quartile coordinates before changing only whisker and cap endpoints; all observations remain visible. Acceptance: the selected SVG/PDF, manifest, and manuscript caption agree on the rule, and a rebuild fails if a source box no longer matches its paired-difference table.
- **14 October packaging race:** The Overleaf builder creates temporary `.cosyne_overleaf_*` and `.cosyne_compact_*` trees inside the tracked draft folder. Automatic vault synchronization once committed 16 intermediate candidate PDFs while a full package was building, then the builder removed them. Both temporary trees are now ignored in Git. Acceptance: compact and full ZIP builds leave no temporary paths in Git status or the resulting commit.

### Keep figure-ready field arrays with occupancy metadata — 2026-10-12

- **Evidence:** Revising the [experimental COSYNE Figure 1](07_abstracts/cosyne_2027_submission_draft/figure1_candidates/README.md) required screening archived probe tables for visited-bin counts, visually comparing separate SVG sheets, and cropping chosen tiles at export-specific pixel coordinates. The first example covered 220 of 361 bins; the replacement covered 310. The underlying historical NPZs were not in this repository.
- **Impact:** Small illustrative panels can hide poor sampling, and a later change in source SVG layout can silently shift pixel crops. Choosing a better-covered example is unnecessarily manual even though the canonical [place-field workflow](04_implementation/reusable_place_field_telemetry.md) already computes maps and occupancy.
- **Improvement/status:** Pending for future figure-source exports. Save selected per-unit response arrays, occupancy masks, unit scores, run identity, and common or per-unit color limits in one lightweight, hashable figure-input artifact. Keep raw telemetry in the allocated workspace.
- **Acceptance:** A figure renderer can select and draw a named unit from that artifact without SVG pixel coordinates, verify visited-bin count and scale mode, and reproduce the chosen tile and its caption from pinned inputs.
- **14 October peak-sidebar reuse:** The cached canonical per-unit peak tables and pooled visited-bin mask supplied exact terminal peak coordinates for same-seed temporal DG credit and constant controls in NG/UG/FG. The [peak-spread layout variant](07_abstracts/cosyne_2027_submission_draft/Figure2_story_peaks_README.md) renders six peak maps with smooth Gaussian blurs and no visible spatial-bin grid, checks their effective-area values against the archived per-snapshot table, and records source hashes. Its manifest distinguishes the maps' 100k online windows from the adjacent 10k frozen-policy trajectory probes. This is the reusable shortcut for peak-location layout work; the fixed accessible-area mask remains a separate pending improvement below.
- **14 October small metric icons:** The [Figure 2 icon builder](07_abstracts/cosyne_2027_submission_draft/build_figure2_metric_icons.py) keeps path-efficiency, map-overlap, Gaussian-peak-coverage, reliable-edge, and split-half-reliability illustrations separate from quantitative plots. Path efficiency, overlap, and reliability have 10 × 20 mm pages; coverage and edges have 10 × 30 mm pages. An [E-free story variant](07_abstracts/cosyne_2027_submission_draft/Figure2_story_icons_README.md) places the icons beside A, B, C, and D results, while both Overleaf archives retain editable SVGs and a labeled inspection sheet. Figure 1's red, yellow, and blue unit circles plus a fourth purple unit mark identity; the same red circle in both reliability examples and $t_1/t_2$ distinguish split-half reliability from overlap between distinct units. The path-efficiency icon uses a shared start/end pair and contrasting route lengths, matching the canonical summed segment-displacement / total-length metric. Reuse these assets for metric explanations rather than redrawing them inside every figure variant; verify final-size legibility after placing an icon beside a plot. In A, the path icon fits left of the dot plot by shifting that plot and its trajectory examples without resizing them; longer spatial-information labels need a smaller type size and upward placement to clear the next row heading. The upper examples represent higher raw values and the arrows point up, without implying an observed condition effect.
  **15 October follow-up:** The [spatial-information trials](07_abstracts/cosyne_2027_submission_draft/figure2_icon_candidates/spatial_information/README.md) show the same DG unit with equal occupancy; the first four also match total activity. Evidence from the selected figure shows a 10 × 20 mm slot beside other metric plots, while the existing overlap and reliability icons use paired maps. Three trials keep a single map or profile per row; the fourth and fifth use their soft-field styling with one DG map per row. An occupancy-plus-DG pair was tested but added a second card whose meaning required another label, so the author selected the DG map alone and requested narrower upper and mildly structured lower fields. The later Perlin trial adds controlled lower-map texture without a separate unit marker. Its first render had grid seams where transparent SVG cells overlapped; flattening the tint against white made editable opaque cells and removed the seams. The [strength sheet](07_abstracts/cosyne_2027_submission_draft/figure2_icon_candidates/spatial_information/perlin_strength_variants/README.md) varies only noise amplitude while fixing the seed, spatial pattern, and mean lower-map tint. A clipped opacity offset permits stronger texture; the subsequent additive 0.1 tint makes the lower map visibly nonwhite but breaks within-icon total-activity matching, so the Perlin option is labeled qualitative. Status: the selected 0.300-amplitude icon is integrated beside spatial information in Figure 2B–D. The palette builder must regenerate its opaque color-blended cells for every DG-red palette; exact hexadecimal recoloring alone leaves the wrong color. All metric arrows share final-size geometry, and the y-label gaps and icon spacing were checked on the assembled PDF. Reuse the canonical arrow builder and palette-aware renderer. Acceptance: rebuilding the chosen palette preserves the DG identity color; at print size each icon is closer to its own plot than to the next y label, labels clear their axes, and arrows denote higher raw information rather than a plotted effect.
  **15 October gutter layout:** The [selected y-axis-gutter layout](07_abstracts/cosyne_2027_submission_draft/Figure2_layout_README.md) reuses the H-palette preview and Inkscape's rendered bounds to place A–D icons between rotated y labels and numeric ticks without changing axis widths or values. A uniform 2 pt clear gap on each side is feasible on the 7.5-inch canvas after horizontal plot shifts. Restoring the original path-efficiency, reliability, and overlap artwork widths requires the largest shift for C/D overlap; the following coverage and edges columns shift with it to preserve spacing. The exported PDF remains within 540 pt, with 4.7 pt at the rightmost visible element. Reuse this bounds-based placement for future layout work, and assess DG 1/DG 2 label legibility at final size. Acceptance: paired-map identities remain legible without removing their scientific distinction.
  **15 October B-alignment follow-up:** The same bounds let the complete B heading, schematic, and two result columns shift 15.13 pt as a unit so its right edge matches the C/D grid. A later adjustment aligns all four C/D axis columns from their actual plotting rectangles and gives their icons and y labels shared column origins. This preserves B's internal gaps and leaves the rightmost visible element at 535.3 pt. For later alignment edits, derive the panel shift from rendered plot bounds rather than manually moving individual glyphs. Acceptance: rebuilding the figure keeps the B/C right-edge difference below 0.1 pt and all artwork within 540 pt.
  **15 October promotion:** The author selected the gutter layout as the standard Figure 2. Its H-palette preview already existed byte-for-byte as the prior selected SVG, so it now serves as the immutable source for `build_figure2.py`; this prevents a second gutter transform when rebuilding. The package builder synchronizes selected root PDFs with the manuscript's `figures/` paths, which had become stale after independent Figure 1 and Figure 2 edits. Acceptance: the builder reproduces the approved trial's rendered pixels, both manuscript PDF copies match their selected roots, both ZIPs carry the new layout, and `main.tex` uses the selected Figure 2.
  **15 October three-family pull update:** The canonical [Figure 2D shared-mask pair table](06_experiments/reward_credit/results/cosyne27_c01_flat_policy_reward_20261015/figure2d_shared_mask_pairs.csv) allowed NG to be added to the selected D representation plots without re-estimating UG/FG or rescaling any vertical axis. The adapter checks input hashes, pair arithmetic, shared-mask identity, and agreement with earlier UG/FG plotted values before moving their editable SVG groups horizontally and drawing NG's five seed dots and Tukey boxes. The first render preserved the plots but required caption changes because NG changes flat-policy reward and UG/FG change target-hit reward. Status: integrated into the selected figure and manuscript source. Acceptance: regeneration preserves five points per D representation family, NG graph edges remain N/A, UG/FG vertical values agree with the old figure, and package copies match the selected root export.
- **13 October trajectory follow-up:** The new [Figure 2 story layout](07_abstracts/cosyne_2027_submission_draft/Figure2_story_README.md) could reuse an audited five-seed terminal online trajectory-stat table, but the lightweight figure archive initially held only selected 10k-probe raster trajectory sheets: NG and UG seed 99, FG seed 17. To replace the looping UG example, the task retrieved five terminal own-policy probe traces from NEMO2, selected seed 123 by visual comparison and probe-specific path efficiency and visited bins, and saved only its canonical plot and tile in the repository. A first look at the fixed-observation common-panel poses was misleading because all seeds followed the same path. The adjacent summary chart comes from distinct 100k online windows, which the caption now distinguishes from the 10k examples. Extend figure-ready exports to retain small XY/segment arrays and a world-extent manifest for each selected terminal run, allowing matched-seed trajectory thumbnails without image-coordinate cropping. Acceptance: one renderer selects any verified 100M own-policy seed in each architecture, uses identical world bounds, and records the source snapshot hash and decision count.
- **14 October selected-fragment follow-up:** The [standalone trajectory trial](07_abstracts/cosyne_2027_submission_draft/figure2_candidates/09_trajectory_thumbnails/README.md) caches 65 source-checked fragments for each selected NG/UG/FG run and renders equal-size SVG/PDF/PNG tiles without another NEMO2 read. The source-matched 100k-observation windows replaced the former mixed online/frozen trajectory examples in the [E-free Figure 2 variant](07_abstracts/cosyne_2027_submission_draft/Figure2_story_icons_README.md). Its builder embeds the three tiles as vector paths at 38 points and adds a local-step color scale; the same standalone assets are packaged for Overleaf. Earlier 9/33-fragment candidates remain in the repository as layout trials. This completes a reproducible shortcut for the selected runs; a general any-seed export remains open. The chosen FG example is a visual trial rather than a ranked coverage result. Selected snapshots lack aligned hit flags, so verified event markers remain separately identified older probes. Acceptance: a rebuild preserves the 38-point tile size, source hashes, architecture-only labels, and colorbar without changing A's quantitative chart.

### Show implicit PPO discount settings in study review — 2026-10-12

- **Evidence:** The fresh COSYNE C05 StudySpec declares gamma 0.99 but omits GAE lambda, so its validated NEMO2 Sample Factory runtime supplies the 0.95 default. The new longer-credit C05 test must explicitly declare both 0.999 and 0.99; otherwise a comparison of worker-timing effects could be mistaken for a gamma-only interaction.
- **Impact:** A valid rendered StudySpec can hide a consequential optimizer default, making cross-study causal attribution too broad.
- **Improvement/status:** Pending workflow improvement. Have canonical `render-runs` or a compact validation report resolve and display both effective values from the target runtime, without changing previously submitted StudySpec hashes. The current [workflow guidance](04_implementation/standardized_study_workflow.md) records the manual check.
- **Acceptance:** The review artifact prints effective gamma and GAE lambda for every unique arm, identifies inherited defaults, and flags a proposed gamma-only comparison whose lambda values differ.

### Size compact result panels for the final conference page — 2026-10-12

- **Evidence:** In the [COSYNE 2027 layout draft](07_abstracts/cosyne_2027_submission_draft/README.md), six existing vector plots fit as panels under one caption on page 2. After the caption gained the panel protocols and metric definitions, a 284-word results body pushed the indivisible figure-and-caption block to page 3; trimming the body to the distinct scientific claims restored two pages without dropping panels. Several dot-plot axis labels still require zooming at page size.
- **Impact:** A figure can be legible as a standalone SVG yet difficult to read in a grouped submission figure. Panel selection, caption detail, and final-size typography need to be reviewed together.
- **Improvement/status:** Pending for final submission. Let the existing compact-figure renderer target a specified print width and minimum final text size when selected panels are promoted to lead figures. Preserve the caption's comparison protocol when changing panels, and recompile after prose edits because the figure-and-caption block moves as one unit. The current grouped figure is a space-allocation draft, so avoid one-off rewriting of the source plots now.
- **Acceptance:** The chosen final panels remain legible at actual PDF width, the submission meets its page limit, and the rendered PDF passes a visual page-size check.
- **13 October reuse:** The [high-credit worker strip](06_experiments/reward_credit/results/cosyne27_worker_regimen_boxplots_20261013/README.md) reuses Figure 2's font, architecture palette, box/seed-dot convention, and fixed 7.5-inch width. Filtering to one regimen and showing C05/C15 on each x-axis removed the earlier four-group label crowding. Review its actual-size PDF before any submission placement; the hit-observation panel still spans different family magnitudes.
- **13 October relative-count check:** The same strip now has a separate $100(T-C)/(C+1)$ count variant with a short visible scale and numeric labels for seed values above 100%. Reloading the pinned per-arm source tables exposed three zero C05 graph baselines and a 586% C05 hit-ratio value, so the ratio figure must travel with its per-arm counts, denominator definition, and stated visible axis range. For future compact comparisons, inspect denominators and zero counts before choosing a relative scale; never silently cap or omit the large ratios.
- **13 October hit-rate check:** The [shared-hit-rate candidate](06_experiments/reward_credit/results/cosyne27_worker_regimen_boxplots_20261013/README.md#shared-hit-rate-scale-with-dual-graph-edge-axes) replaced summed learner-batch correct-hit observations with the pinned `target_hit_numerator`/`target_hit_event_count` rate. The numerator and denominator have matching 306-update windows, and the exported per-arm table preserves both. The rate puts C05 and C15 on a usable common axis, while raw graph-edge differences still need family-specific scales. When promoting an online rate to a lead figure, use the event denominator the producer actually logs and state whether it measures learner-batch events, transitions, completed options, or physical arrivals; do not relabel a repeated scalar sum as an episode rate.
- **13 October PDF geometry check:** The [compact Figure 2 trial](07_abstracts/cosyne_2027_submission_draft/Figure2_tetris_README.md) looked complete in its SVG/PNG preview, but Inkscape's PDF export clipped the A and D headings because the SVG view box began at a negative vertical coordinate. A nonnegative view box plus an equivalent group translation fixed the PDF without moving content. Future figure exports should render the actual PDF at final page size and compare its visible bounds with the preview; successful SVG/PNG export alone is insufficient. Acceptance: no heading or axis label is clipped, and the page has no artificial blank strip caused by a displaced PDF origin.
- **13 October stable story export:** Regenerating only the [Figure 2 story layout](07_abstracts/cosyne_2027_submission_draft/Figure2_story_README.md) also changed five visually identical behavior-stat PDFs because Inkscape refreshed their metadata. The story renderer now skips export when an SVG and both rendered formats already exist unchanged. Acceptance: a second render finishes without modifying any candidate PDF; a changed SVG still updates its PDF and PNG.
- **15 October editor compile limitation:** The built-in LaTeX compiler failed to resolve `figures/Figure1.pdf` when compiling the open `main.tex`, although that PDF is present next to the source in the checked-out Overleaf package. It compiles only the standalone source, so page count and figure placement cannot be verified there. Keep the source and figures packaged together for Overleaf and perform final two-page visual QA in a compiler that can read companion files. Acceptance: a project-aware compile includes both PDFs and confirms the final page count and caption placement without changing the manuscript to use placeholders.
- **15 October project-aware compile recovery:** The host has Tectonic 0.17.0 at `$HOME/.codex/.tmp/bundled-marketplaces/openai-bundled/plugins/latex/bin/tectonic`. Running it from the draft directory against `main.tex` included both figure PDFs and wrote the tracked `main.pdf`; a first uncached run needed to fetch missing NewTX font files, then `--only-cached main.tex` succeeded. The resulting PDF has three letter pages, so the two-page layout remains a separate manuscript task. Use this compiler for actual layout checks while the editor's standalone compiler cannot read companion files; the acceptance criterion for editor integration above remains open.

### Preserve a fixed accessible-area mask with spatial snapshots — 2026-10-11

- **Evidence:** The [COSYNE peak-spread analysis](06_experiments/cosyne_2027/snapshot_peak_spread_20261011.md)
  could reuse per-unit peak coordinates from all 190 retained 100k snapshots,
  but the v1 NPZ exposes run-specific occupancy rather than a verified common
  traversability mask. Gaussian peak coverage therefore used the same pooled
  visited-bin union for all 38 terminal runs, with that limitation explicit.
- **Impact:** A spatial-spread denominator based on observed occupancy can miss
  rarely visited accessible cells and cannot by itself remove behavior-driven
  sampling differences between trained policies.
- **Improvement/status:** Pending. Add the fixed accessible-area mask and its
  geometry identity to the compatible online-spatial snapshot contract, then
  reuse it in common-panel and place-field postprocessing. Preserve old v1
  readers and mark historical empirical masks as such.
- **Acceptance:** Paired runs on one environment report identical verified
  accessible masks, the archive binds the mask to geometry, and peak coverage
  can be regenerated from cached snapshots without inferring area from visits.
  See the [reusable spatial workflow](04_implementation/reusable_place_field_telemetry.md).

### Archive W&B spatial histories through the canonical study workflow — 2026-10-11

- **Evidence:** The COSYNE online analysis matched 38 verified original runs by
  StudySpec `study_id`, experiment, and seed. W&B project membership alone also
  included failed or qualification attempts. Unsampled histories were exported
  once to [cached CSVs](06_experiments/results/cosyne_2027_online_wandb/collection_manifest.json)
  and could then be replotted without repeating network requests.
- **Impact:** Repeated learning-curve figures need exact run identity and
  reusable histories; otherwise a changed plot requires another remote scan
  and may silently mix study attempts. Cached rerenders initially changed SVG
  timestamps and randomized clip-path IDs even when plotted values were
  identical, obscuring scientific changes in Git diffs.
- **Improvement/status:** Pending canonical integration. Add optional W&B
  history export and identity validation to the existing `collect-online`
  workflow, reusing the StudySpec metadata rather than adding another run list.
  The current [COSYNE plotter](06_experiments/cosyne_2027/plot_wandb_online.py)
  demonstrates the export and render contract. The figure exporters now fix
  SVG hash salt and omit generated Date metadata; two consecutive cached
  snapshot exports produced identical SHA-256.
- **11 October reuse:** The cached paired table retains both observed arm
  values alongside each seed difference. The [compact COSYNE renderer](06_experiments/cosyne_2027/render_compact_figures.py)
  now draws original values beside the signed contrast without revisiting W&B.
  Preserve both arm values, seed identity, and contrast direction when moving
  this export into the canonical collector.
- **14 October reward follow-up:** The archived spatial histories did not include
  `intrmotiv/reward/intrinsic_mean`, so the [intrinsic-reward course](06_experiments/results/cosyne_2027_intrinsic_reward_course/README.md)
  required a second, narrow W&B scan for the same 15 verified NG/UG/FG runs.
  The original run catalog's whole-file hash had changed after unrelated runs
  were added, but all 15 selected run identities, factors, StudySpec hashes,
  seeds, and completion statuses still matched. The collector now checks those
  rows explicitly and archives reward mean, sum, and nonzero fraction; sum/mean
  confirms 2,048 decisions per logged update. Extend the canonical collector
  with optional exact reward tags and row-level identity validation so later
  metrics can be added without re-fetching unrelated histories or rejecting
  harmless catalog additions. Acceptance: a cached render reproduces all
  five-seed mean/SEM reward curves and labels their producer metric and unit.
- **14 October log-axis follow-up:** The shared linear reward axis placed UG
  near zero relative to NG and FG. A log-y candidate now uses the same
  arithmetic means and SEM bands, after checking that every plotted lower
  band is positive (minimum 0.0131). The raw zero at frame zero remains outside
  both variants' 1–99M grid. For future log candidates, assert positivity and
  printed limits before export, preserve the linear view for absolute
  differences, and state that the axis transform does not change aggregation.
- **Acceptance:** A StudySpec collection exports each requested W&B metric with
  run URL, exact identity, and source fingerprint; a cached render regenerates
  the same seed curves and SEM bands with no W&B access. See the
  [standardized workflow](04_implementation/standardized_study_workflow.md).

### Validate analysis availability before a batch collection — 2026-10-10

- **Evidence:** The 45-run corrected-core encoder/worker StudySpec legitimately
  includes C01 flat-exploration runs and C05/C15 goal runs. The canonical
  `collect-online` aborted after loading 24 goal runs because C01 has no HRL
  hit or command tags. A missing 100M checkpoint from the failed C15
  zero-bonus constant-credit seed 123 also made the full StudySpec's
  `render-telemetry` produce duplicate labels through a fallback checkpoint.
  Five validated analysis-only StudySpecs were needed to collect the 44
  completed runs and render their telemetry without changing the submitted
  training specification.
- **Impact:** One failed or inapplicable cell can block otherwise complete
  analysis and prompt expensive reloading of TensorBoard or checkpoint scans.
- **Improvement/status:** Pending. Let analysis declarations specify metric
  applicability by family and explicit failed-run exclusions, while preserving
  original run identity and training StudySpec SHA-256. Validate fallback
  checkpoint labels before rendering; report missing cells rather than silently
  substituting an earlier age.
- **Acceptance:** The canonical collector and telemetry renderer process the
  44 completed rows from this immutable 45-run StudySpec in one call, preserve
  C01's inapplicable HRL metrics as missing, and state that C15's failed cell
  has no 100M checkpoint. No duplicate label or TensorBoard reload is needed.
- **12 October follow-up:** The COSYNE policy-specific field adapter initially
  selected only the original `cosyne` cohort. Once two verified C15 replacement
  runs supplied six valid checkpoint summaries, that filter would have excluded
  them from the five-seed C15 paired analysis. The adapter now joins the
  `cosyne_replacement` cohort through the same StudySpec-derived catalog and
  still requires one terminal row per verified run. This fixes the local field
  readout. The trajectory/graph adapter now includes recovery as a separate
  StudySpec source with exact CSV hashes. The two replacement common-panel DG
  replays were later found in an existing submitted cohort; the field and
  peak-spread adapters now admit all 40 manifest rows with one verified
  occupancy hash. The downstream-layer adapter now also admits the two replacement JSONs
  through that StudySpec-derived catalog, verifies their checkpoints and DG
  parity, and renders five paired C15 encoder seeds. The separate source patch
  remains explicit in the catalog and scientific interpretation.

### Keep immutable study references valid when reorganizing reports — 2026-10-09

- **Evidence:** Four submitted corrected-core StudySpecs pin the historical
  provenance file under `06_experiments/ca3_goals/results/`. The scientific
  report and its data now belong under `06_experiments/reward_credit/`; editing
  the submitted StudySpecs would change their fingerprints.
- **Impact:** A simple folder move would make validated study inputs and saved
  CSV provenance paths fail to resolve.
- **Improvement/status:** The data moved with its report, while the pinned old
  directory path remains a compatibility symlink. The experiment index names
  the new location and explains the alias. Future StudySpecs should use a
  stable provenance path outside topical report folders.
- **Acceptance:** The four original StudySpec hashes remain unchanged, their
  provenance paths resolve, and the current report links all plots and data
  from its new location without relying on the alias.

### Make declared matched-command settings executable and serializable — 2026-10-09

- **Evidence:** The corrected-core hit-only StudySpec requested all eligible
  DG targets and fixed 64/128/256/900-decision windows. The existing landmark
  evaluator instead filtered to sources with at least two observed graph edges
  and used graph deadlines; new and historical C05 seed-8 preflights completed
  with zero trials. An analysis-only patch reached exactly replayed starts and
  wrote nine trials per one-source qualification, then failed to serialize a
  NumPy integer in its JSON summary. The integer conversion was fixed and
  checked against the source patch before terminal evaluation.
- **Impact:** A successful evaluator process can silently answer a different
  question or produce no command contrast. A final-report write failure can
  discard provenance after expensive DMLab trials have run.
- **Improvement/status:** Pending canonical integration. Validate every
  intervention field against the evaluator's accepted options during print-only
  review, include failures and censoring at every declared horizon, and test
  summary serialization on a real matched-start compute-node qualification.
  Save incremental trial results before lengthy source discovery ends.
- **Acceptance:** A study requesting all eligible targets and fixed windows
  yields matched commanded and alternative trial rows with the requested
  horizons; unknown or ignored settings fail before submission. The full
  summary is JSON serializable and includes source/goal exposure, exact-start
  checks, failures, and censoring.

### Keep exact-start source sharding compatible with current evaluators — 2026-10-09

- **Evidence:** The unmodified prescribed source-clock 75M exact-start preflight
  (8319859) timed out after one hour without a summary. The earlier
  [bounded-source patch](hpc_runs/patches/odor_v2_exact_start_source_sharding_20261008.patch)
  failed its dry run against the newer goal-value-stop evaluator: one hunk no
  longer matched, and its context-free additions would have landed inside the
  wrong function. An evaluation-only copy was restored from untouched source,
  then the [contextual adaptation](hpc_runs/patches/goal_value_stop_eval_source_sharding_20261009.patch)
  passed a clean dry run and six focused tests. Its one-source 100M preflight,
  job 8320616, completed exit zero in 38 minutes with exact starts and frozen
  policy/graph, but discovered only one of eight requested repeated starts.
  It wrote nine trial rows; independent physical-distance columns remained
  null even for prescribed fields. See the [decision record](06_experiments/reward_credit/distance_reward_ablation_decision_20261009.md).
- **December 1 start-state coverage.** Opposite-turn goal queries can begin with every DG silent. Native field scorer 8975318 rejected these recorded trajectories because it required one initial winner. The [canonical trace validator](hpc_runs/first_hit_control/trace_analysis.py) now checks the reserved silent-state code against an empty winner set. A focused regression rejects both types of false declaration. Analysis job 8975359 reverified the 128 original rollouts without generating any new paths. Include a silent-start case when adding perturbed origins.
- **Reuse absorbed paths for a late controller change.** In the [planner return comparison](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/planner_reentry/README.md), 412/512 commands had already stopped before any action could differ. Register only the 100 survivors, verify both source and candidate releases, retain the original signed short paths, and compare the entire common action and recorded observation prefix on every rerun. Accept the combined result only when all commands and blind path prefixes are accounted for. The completed atlas analysis verified all 512 and kept both path origins explicit.
- **December 1 qualification timing.** Native revisit preflight 8974727 ran 48 scientific commands serially before releasing the other three starts (31 minutes 8 seconds). A single noninitial sensory query, 8975078, passed exact-start replay, action execution and receipt verification in 81 seconds. The [route study registration](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/anchor_routes/submit.py) includes the scientific preflight row once, then dispatches disjoint shards. Accept future releases when an actual noninitial query passes and the registration covers every assigned command exactly once.
- **Impact:** Monolithic fresh-engine command tests can consume their entire
  limit without a usable result. Reusing a positional patch across source
  revisions can silently place evaluator code in the wrong function.
- **Repeated evidence, 2026-10-12:** All 48 COSYNE C05/C15 matched-command
  jobs 8331735–8331782 ended `TIMEOUT` at approximately eight hours. None
  wrote a production trial CSV or summary JSON; representative logs kept
  constructing fresh DMLab engines near cancellation. The evaluator writes
  only after the full source panel returns, so these jobs expose no auditable
  partial coverage. The one-start nine-row preflight had succeeded but did
  not qualify the full 16-source, eight-repeat protocol. See the [COSYNE
  control audit](06_experiments/cosyne_2027/checkpoint_fields_20261011.md#matched-command-control-gate).
  At the 12 October 06:38 Berlin check, another 48 same-label full-panel
  jobs 8343879–8343926 were running with 72-hour limits. A later
  [48-command audit](06_experiments/results/cosyne_2027_checkpoint_fields/control_rerun_command_audit_20261012.json)
  verifies that every command used its original monolithic manifest row and
  one of three original output folders, with no source-shard argument.
  By 08:24, 12 had failed with exit `134:0` after 3:36–4:00 hours; all
  twelve logs end in `buffer overflow detected` and a core dump from the
  native DMLab process. Seven failures were on n3104 and five on n3109,
  so this is not confined to one node. The other 36 were still running;
  no production trial table had been written. The [exact failure ledger](06_experiments/results/cosyne_2027_checkpoint_fields/control_rerun_failures_20261012.csv)
  retains job IDs and log paths. Do not overlap a shard recovery with active
  outputs, and do not treat an extended wall limit as a native-crash fix.
- **Improvement/status:** Keep the adaptation isolated from training source;
  require a clean patch dry run, syntax check and focused evaluator tests before
  a bounded shard. Add a canonical source-shard selector and audited merge to
  the evaluation package rather than maintaining version-specific patches.
  The 75M orthogonal-FiLM fixed-field follow-up found the same 32
  source/repeat reset seeds independently in two complete evaluations. A
  first source-0 shard using a bounded forward search missed its eighth
  seed, which lay beyond the implied search budget; the job was stopped
  after 23 minutes. The isolated
  [seed-panel patch](hpc_runs/patches/episode_long_exact_start_seed_panel_20261009.patch)
  reuses only those outcome-blind reset seeds, while retaining the original
  exact-start and frozen-policy checks. Its five focused tests and a
  compute-node qualification passed: the first source shard returned all eight
  exact starts, 24 paired comparisons, 72 trial rows, frozen model and graph,
  and no missing rows in 85 minutes (job 8322566). Fifteen other disjoint
  source shards passed test-only review and completed with exit zero in 43–110
  minutes each. The validated merge produced four additional 288-row
  fixed-field panels; all 32 finite/episode physical starts matched per seed.
  Canonical support for a verified seed panel would avoid repeating costly
  native discovery while making the seed source and panel coverage explicit. Fix the
  [independent physical-arrival output](#require-populated-physical-arrival-outcomes-in-matched-command-dg-evaluations--2026-10-08)
  before claiming a geometric outcome.
- **Acceptance:** Every shard reports exact-start validity, completed source
  and target coverage, paired physical arrivals at declared horizons, failures
  and censoring; the merge rejects duplicate or missing shards and preserves
  the submitted StudySpec fingerprint.

### Make the frozen trajectory plotter accept declared study labels — 2026-10-09

- **Evidence:** The 75M source-clock postprocessor found and summarized all
  twelve frozen rollouts, but its trajectory plotter wrote empty legacy
  condition panels for the study's four declared arm names. The canonical
  retained-snapshot atlas did render nonempty segmented trajectories for those
  same arms.
- **Impact:** A successful plotting command can produce an empty figure that
  appears to show no movement, obscuring valid rollout data.
- **Improvement/status:** Pending. Derive panel labels and ordering from the
  manifest or skip legacy aggregate panels whose selected row set is empty;
  keep the canonical atlas as the current trajectory view.
- **Acceptance:** A four-arm source-clock manifest renders at least one
  nonempty trajectory per selected arm, and an empty selection fails or is
  labeled unavailable instead of saving blank axes.

### Preserve paired spatial figure inputs — 2026-10-09

- **Evidence:** The corrected-core hit-bonus comparison required ten common-panel
  field NPZs and ten frozen-policy pose CSVs for a direct old/new display.
  Summary tables alone contained field scores and visited-bin counts but could
  not regenerate the maps or paths. The existing evaluator already saved the
  needed arrays and reset-aware path IDs, so no new rollout was required.
- **Impact:** Selected figures can be reviewed and regenerated from a clean
  checkout without cluster access when their compact source bundle is pinned.
- **Improvement/status:** This comparison now pins a 2 MB input archive and a
  renderer beside its report. The same bundle also yields one peak-center map
  per evaluated run, with silent units and shared peak bins explicit. For future
  paired studies, make the canonical telemetry collection optionally export
  such a compact visual-source bundle from the declared manifest rows and
  common-observation certificate.
- **11 October figure follow-up:** The COSYNE common-panel run table retains
  five C15 temporal-credit absolute values, while its paired contrast table
  necessarily retains only the three seeds with completed constant-credit
  partners. The [compact figure renderer](06_experiments/cosyne_2027/render_compact_figures.py)
  now reads the run table for original values and the paired table for
  $\Delta$, labeling historical reference arms separately. Keep both tables
  in future compact figure bundles so unpaired runs remain visible without
  entering an effect estimate.
- **Acceptance:** A clean checkout regenerates paired maps and path figures,
  verifies identical common-panel occupancy, and labels own-policy path
  comparisons separately from fixed-observation map comparisons. Peak-center
  exports agree with the canonical active-unit count, unique-bin count, and
  pairwise-spacing summaries.

### Bound analysis math threads on crowded NEMO2 login nodes — 2026-10-09

- **Evidence:** The 75M source-distance `collect-spatial --include-details`
  attempt failed while importing NumPy: OpenBLAS tried to create 60 threads and
  the login node returned `Resource temporarily unavailable`. The unchanged
  canonical command completed after setting `OPENBLAS_NUM_THREADS=1`,
  `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `NUMEXPR_NUM_THREADS=1`. The
  13 October high-discount C05 `collect-online --export-histories` process
  backend repeated the failure with eight workers each attempting 60 OpenBLAS
  threads. A distinct output using the thread backend with bounded BLAS/OpenMP
  threads completed all ten run histories and the count-weighted analysis.
- **Impact:** A valid retained-snapshot analysis can appear to have broken
  NumPy or source code when the actual limit is process thread capacity.
- **Improvement/status:** The remote-analysis instructions state the one-thread
  workaround; recurrence now supports a reusable analysis launcher or safe
  process-worker environment default that sets these limits without changing
  training environments or StudySpec identities.
- **Acceptance:** The launcher imports NumPy and completes canonical online
  history export and spatial collection under the same crowded-node conditions,
  including the process backend when requested; job scripts retain their own
  explicit thread settings.

### Record the evaluation environment in historical field manifests — 2026-10-09

- **Evidence:** The corrected-core C05/C15 historical place-field logs ran
  `openfield_map2_fixed_loc3_noreward`, overriding the saved `fixedlength`
  training environment. The current evaluator preserves the saved environment,
  so its first replay launched the wrong level. Jobs 8317604–8317605 were
  cancelled, and corrected sidecar configurations launched jobs 8317627–8317628
  with the archived level. See the [study record](06_experiments/reward_credit/corrected_core_distance_reward_ablation_20261009.md).
- **Impact:** A map replay can look like a model-source mismatch when the
  episode protocol differs. This also changes visitation and reset structure.
- **Improvement/status:** Pending. Include the effective evaluation environment
  and its source (saved config or explicit override) in canonical telemetry
  provenance. Verify both against archived logs before historical replay.
- **Acceptance:** A print-only historical replay flags any environment mismatch;
  completed telemetry records the effective DMLab level and makes the archived
  versus current protocol directly auditable.

### Reload archived configs through a versioned compatibility layer — 2026-10-09

- **Evidence:** The corrected-core distance-ablation audit used the generic
  `checkpoint_reload` helper on a September C05 checkpoint. It failed before
  model construction because the saved config lacked the later
  `dmlab_navigation_action_set` parser key. A sidecar with current parser
  defaults overlaid by every saved value loaded the checkpoint, then the
  helper's strict state-key check found a separate mismatch. See the
  [study record](06_experiments/reward_credit/corrected_core_distance_reward_ablation_20261009.md).
- **Impact:** A historical checkpoint can look incompatible because the loader
  assumes a newer config schema, while a permissive load may hide genuinely
  unmatched model state. Either shortcut can corrupt a historical control.
- **Improvement/status:** Pending. Add an opt-in, versioned config migration to
  the [canonical checkpoint audit](04_implementation/standardized_study_workflow.md)
  that preserves archived values, records each added default, and reports
  missing and extra model keys before allowing a compatibility verdict. Keep
  default reload strict for current checkpoints.
- **Acceptance:** A synthetic old config with a new inactive parser field
  reaches model construction and records the migration; a missing active model
  buffer fails with an explicit key diff; a current checkpoint still restores
  exactly with no migration.

### Check diagnostic scalar names end to end before qualification — 2026-10-09

- **Evidence:** The final source-command reward qualifier completed training,
  exact reload, and frozen field smoke, but canonical online collection rejected
  one requested history. The learner produced the old
  `hrl_control_correct_source_dg_distance_mean` attribute while the summary map
  and StudySpec requested `correct_source_command_distance_mean`. The production
  source corrected the attribute; the submitted qualifier's StudySpec remains
  immutable, with an explicit analysis-only copy omitting the unavailable tag.
  See the [source-distance report](06_experiments/reward_credit/source_distance_hit_dg_20261009.md).
  The corrected-core hit-only qualifier likewise requested
  `intrmotiv/hrl/control_reward_magnitude_correct_mean`, while its runtime
  emitted `intrmotiv/hrl/control/correct_reward_magnitude_mean`; an immutable
  analysis-only StudySpec corrected collection without changing training.
- **Impact:** A valid short training run can lack its declared diagnostic, and
  a naive average of conditional per-update hit means can understate actual
  hit reward when zero-hit updates contribute zeros.
- **Improvement/status:** Pending. Add a preflight that verifies each new
  StudySpec scalar has a learner producer and summary-map key; use event
  histories with hit-count weights for conditional hit means. Keep the
  submitted qualifier fingerprint unchanged.
- **Acceptance:** A focused fixture with a renamed producer fails before
  submission; a history with zero-hit and nonzero-hit updates reports the
  correct hit-weighted reward mean.

### Distinguish option time from CA3 trace age in reward clocks — 2026-10-09

- **Evidence:** The first source-distance qualification excluded intervening
  *other* DG rows, but used the stored source row's live CA3 trace age. At
  logged correct hits, C15's hit-weighted completed-option time was 176.2
  decisions while that trace age was 41.4; C05 source was 176.8 versus 55.2.
  Repeated activation of the same source row refreshed the purported source
  clock. See the [study report](06_experiments/reward_credit/source_distance_hit_dg_20261009.md).
- **Impact:** A reward change described as measuring elapsed time from the
  assigned goal source can still reinforce detours and revisits. Unit tests
  limited to intervening *different* rows miss this failure.
- **Improvement/status:** The final source study now uses the controller's
  completed-option elapsed count and tests that same-source reactivation cannot
  refresh it. A reusable preflight should compare each proposed reward clock
  with option elapsed on actual short-run hits before production submission.
- **Acceptance:** A short-run release report states the clock's event anchor,
  reset rule, censoring, and hit-weighted discrepancy from option elapsed; a
  focused test covers repeated activation of the source row.

### Audit declared output root against generated training directories — 2026-10-09

- **Evidence:** The corrected source-distance qualification StudySpec declared
  `train_dir/source_distance_hit_dg_20261009_qualification_v2`, while its
  unchanged launcher used the batch-name root
  `train_dir/source_distance_hit_dg_qualification_v2_20261009` in all four
  generated `--train_dir` arguments. The canonical print-only and submitted
  audits passed because both paths were inside the workspace. Production's
  declared and actual roots match; the submitted qualification fingerprint
  remains immutable. In the corrected-core hit-only first wave, training and
  checkpoint paths were workspace-valid, but the saved
  `online_spatial_workspace_root` and `online_spatial_output_root` still pointed
  to the retired full allocation. Five completed runs wrote small retained
  snapshots there; these had to be copied into the active workspace before
  canonical spatial collection. The later 44 completed runs wrote another 220
  snapshots to the same retired path; each was copied to the active workspace
  with its hash verified before `collect-spatial` produced 220 rows. The
  six-command preflight did not inspect those nested runtime paths. The
  10 October COSYNE C05 reference and first C01/C15 preflights repeated this
  failure: their `train_dir` and print-only audits used the active workspace,
  while parser defaults sent four small online-spatial directories to retired
  `fr_xl1014-train`. Three still-running preflights were canceled, the spatial
  directories were copied and verified in the active workspace, and
  replacement StudySpecs explicitly set both spatial roots. The completed C05
  calibration's reward history remains valid; its original spatial files are
  labeled as recovered. The 11 October COSYNE evidence index found a second
  concrete root mismatch in both corrected-core C15 recovery StudySpecs: their
  declared output root is the shared `corrected_core_c15_failed_recovery_production_20261010`
  directory, while generated training runs live under the two distinct
  `corrected_core_c15_*_recovery_production_20261010` batch roots. Both jobs
  completed at 100M; the index uses the generated run roots, not the declared
  metadata root, to link their checkpoints.
- **Impact:** A study can pass submission audit while its output-root metadata
  points to a directory where no runs will appear, or while one artifact stream
  writes to a prohibited allocation. Either delays analysis and weakens
  provenance despite a valid main `train_dir`.
- **Improvement/status:** Pending. Compare the normalized `training.output_root`
  with the generated run directories, or make the launcher consume that field
  as its batch root. Also parse effective runtime arguments and validate every
  output/cache root, including online spatial roots, against the study's active
  workspace. Report resolved roots in the audit. Continue to use the actual
  `jobs.tsv` paths for the submitted qualification. See the
  [standard workflow](04_implementation/standardized_study_workflow.md).
- **Acceptance:** A focused test rejects a print-only manifest whose
  `--train_dir` paths lie under a different workspace-valid batch root, while
  the matching production StudySpec and launcher pass. A second test rejects
  a workspace-valid `train_dir` paired with a retired-allocation online-spatial
  or cache root before any production job is submitted.

### Validate telemetry seed selection during StudySpec validation — 2026-10-08

- **Evidence:** The submitted one-seed longer-credit qualification StudySpec
  validated and its two training jobs completed, but `render-telemetry` later
  rejected inherited `terminal_seeds=[8,123]` because only seed 99 exists.
  An immutable evaluation-only selection was needed for the 500-decision smoke.
- **Impact:** A training manifest can pass every pre-submission gate while its
  declared frozen evaluation cannot be rendered, delaying the release gate.
- **Improvement/status:** Pending. Check telemetry seed membership in the
  canonical StudySpec validator, using the same rule as `render-telemetry`.
  Keep the submitted qualification fingerprint unchanged. See the
  [standard workflow](04_implementation/standardized_study_workflow.md).
- **Acceptance:** A focused test rejects terminal or trajectory seeds absent
  from the study during `validate`, and accepts the corrected evaluation-only
  selection before any training or telemetry submission.

### Require populated physical-arrival outcomes in matched-command DG evaluations — 2026-10-08

- **Evidence:** The orthogonal-FiLM prescribed-DG exact-start preflight at 75M (`8314918`) verified identical starts and frozen model/graph, and produced 36 executed-command rows. Its `physical_start_distance` and `physical_minimum_distance` columns were all missing, while `physical_entry_r200`, `physical_entry_r300` and `physical_cell_contact` were all false. The oracle `hit_by_64/128/256` detector columns were populated because its four post-replacement DG fields are fixed Gaussian regions. A completed 75M source-shard CSV (`8322807`) also records hit times and final endpoints but no path trace; a hit at decision 157 has a final endpoint far from that target center at decision 256, so the endpoint cannot substitute for a hit-position certificate. The [COSYNE matched-start preflight](06_experiments/cosyne_2027/checkpoint_fields_20261011.md#matched-command-control-gate) likewise stores start/end positions and DG detector hits but lacks an independent spatial destination for each learned target. See the [earlier study analysis](06_experiments/dg_goal_control/orthogonal_film_dg_20261008.md#matched-command-control).
- **Impact:** A manifest and trial CSV can appear to satisfy the declared *physical arrival* comparison while physical-position outcomes are absent, especially for learned DG units whose detector event is not itself a fixed spatial destination.
- **Improvement/status:** The fixed-goal evaluator now retains the bounded path and the pose of each first DG winner. Replaying an independent observation panel reproduced the original DG maps and permits comparison with a second atlas built from winners. On sources 0–11, 144/490 stationary requested winner positions were in bins absent from either atlas. The reusable scoring path carries that missing coverage explicitly and evaluates atlas stability across whole episodes. The historical fixed-Gaussian and all-null-distance checks remain open. [Independent replay and calibration](06_experiments/controllers/fixed_goal_first_hit_20261127/multifield_command/winner_calibration/README.md)
- **Acceptance:** A fixed-Gaussian goal trial reports finite physical distances and radius/contact flags consistent with its DG hit; a learned field without a defensible spatial center is explicitly unavailable rather than silently false; a focused test catches an all-null physical-arrival panel before result release. Follow the [reusable telemetry protocol](04_implementation/reusable_place_field_telemetry.md#target-control-intervention-protocol).

### Count censored episode-long commands in graph-control evidence — 2026-10-08

- **Evidence:** At 75M, all twelve episode-long orthogonal-FiLM runs report prospective graph success fraction 1.0, including the prescribed and learned-4 arms whose commanded and shuffled online hit rates are nearly equal. The graph update counts attempted outcomes on target hit or option expiration. In episode-long mode, normal goals cannot expire, so episode-end unresolved commands do not enter the prospective denominator. An exact-start prescribed seed-99 preflight then found zero paired arrival lift at 900 decisions, 25% target hits and 75% censored rows from four starts, despite 100% online prospective graph success. See the [study result](06_experiments/dg_goal_control/orthogonal_film_dg_20261008.md#the-episode-long-graph-counter-is-censored).
- **Impact:** Every observed prospective outcome can be a success by construction. Posterior edge reliability, reliable-edge count and the derived grounded-controllability summary can imply control without accounting for failed or censored commands.
- **Improvement/status:** Pending. Preserve the existing historical metric contract, but add issued-command and explicit terminal-censor counts to the graph outcome stream. Report physical target arrival within bounded windows with full trial denominators and episode censoring; use matched-start executed alternatives for causal control. Keep the [canonical intervention protocol](04_implementation/reusable_place_field_telemetry.md#target-control-intervention-protocol) as the execution path.
- **Acceptance:** A test with a commanded goal that ends at an episode boundary without a hit records an issued and censored command; prospective hit fraction is never reported as an unconditional success rate when censoring is omitted. Fixed-window arrival reports hits, failures and censoring separately.
- **27 November evaluator audit:** Desktop runtime `206ee833` also filters censored actual and alternative trials from `evaluation/target_control_interventions.py`'s headline paired lift. This is a conditional statistic, distinct from arrival per issued command. The [fixed-goal first-hit study](06_experiments/controllers/fixed_goal_first_hit_20261127/README.md) will preserve issued, successful, failed, censored and missing-start denominators. Pending canonical improvement: publish the unconditional fixed-window result alongside the legacy conditional statistic and add a regression with unequal censoring across commands. Historical results and metric names remain unchanged.
- **27 November causal contrast correction:** Goal-dependent stopping can also create positive ordinary command lift for identical command-blind action paths. The timestamped [competing-target FIRST derivation](06_experiments/controllers/fixed_goal_first_hit_20261127/runtime/command_contrast_addendum.md) compares which member of the same target pair is reached first under its two commands. The new aggregator preserves every declared comparison and its missing/censor bounds; 19 tests include positive naive lift but exactly zero FIRST contrast for a goal-blind path. Historical stopped-task statistics retain their meaning and remain secondary. Full-native efficacy is still pending; no per-pair-positive requirement is imposed on unavoidable landmark orders.

### Check spatial snapshot feasibility in short qualification studies — 2026-10-08

- **Evidence:** The episode-long C05 qualification declared an online spatial snapshot at 524,288 environment frames while the unchanged default window requires 100,000 policy observations. At frameskip 8, the declared target permits only 65,536 decisions; the completed job overshot to 589,824 frames and still had fewer than 100,000 decisions, so no online snapshot could be written. The original four-arm episode-long qualification used the same short horizon.
- **Impact:** A valid short training gate can appear to have missing spatial evidence, wasting investigation or causing a false failed-arm decision.
- **Improvement/status:** Pending. In the [canonical study workflow](04_implementation/standardized_study_workflow.md), validate that a declared short-run snapshot target can fill its observation window at the configured frameskip, or require an explicit shorter qualification window. Preserve submitted StudySpecs and identify impossible historical targets as unavailable, not failed runs.
- **Acceptance:** A focused validator test rejects a 524,288-frame, frameskip-8, 100,000-observation snapshot declaration before submission; the same study passes with a feasible window or later target.

### Validate every rendered arm with the real training argument parser — 2026-10-08

- **Evidence:** The first episode-long four-arm qualification passed StudySpec
  validation and exact Slurm-command audit, but its legacy-9 job 8306902
  stopped after ten seconds: `dg_recruitment_reset_goal_adapter=True` requires
  FiLM conditioning. The other three FiLM cells were compatible. A corrected,
  separately fingerprinted one-arm qualification was needed.
- **Impact:** Schema and submission checks confirm matrix integrity but do not
  catch incompatible runtime flags, wasting queue time and complicating study
  provenance before production.
- **Improvement/status:** Pending. Extend the [standard study workflow](04_implementation/standardized_study_workflow.md)
  with a print-only parser preflight for every unique rendered arm, using the
  same runtime source and arguments as Slurm. Keep scientific validation in the
  training parser; the workflow should call it rather than duplicate rules.
- **Acceptance:** A StudySpec containing the legacy/FiLM-only flag combination
  fails before submission with the training parser's specific error; all four
  corrected episode-long arms pass without launching an environment.

### Intervention outcome setting should be checked against the analysis question — 2026-10-07

- **Direction of command changes.** A near-zero average hid two different behaviors in completed DMLab runs. Across 10,080 matched comparisons PPO changed 34 target-before-rival outcomes, while the stationary readout changed 2,372. Report favorable and adverse changes on the same starts over time. The [deadline scorer](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/deadline_profile.py) checks the pooled and per-landmark final values against both certified archives and tests command stopping and terminal censoring. Existing first-event tables suffice for the three fully observed historical controllers.
- **Check node heartbeat when command receipts stop growing.** Two native workers marked RUNNING on n3507 saved no new command for more than 30 minutes. Slurm reported NOT_RESPONDING and its node timeout was one hour. Missing-only workers 8969815 and 8969816 on verified Milan nodes resumed the same locked packet namespaces. Waiting score jobs were redirected without discarding a certified command. Final coverage was 4,608 table and 1,536 actor commands across both cohorts. Check packet timestamps, node state and actual successor dependencies together. [Complete results and denominator checks](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/native/full_results/README.md)
- **Keep command-path checks available in the worker environment.** In the 64-reset replication, the first worker saved all 32 authenticated trajectories, then failed when the blind-path check imported the analysis package. Its dependent jobs could not start. Packaging the same two pure prefix checks with the worker let the preflight verify the existing trajectories in place. For future releases, exercise the final receipt and blind-path checks under the worker's exact import path before registering dependent jobs. Reuse authenticated packets when repairing a checker. [Replication protocol and worker](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/native/independent_resets/protocol.md)
- **Reuse exact action branches before requesting new ones.** Verified historical paths covered 163 of 240 possible first actions across 48 starts, and exact prefix replay identified 61 planner arrivals. Twelve new primitive interventions, including four replay controls, brought coverage to 171/240 and established that two starts with the same planner state need different actions for the same one-step target. Require each control to reproduce the seed, action prefix, start observation and recurrent state, successor pose and processed DG before crediting the new branches. A trajectory remains unresolved beyond its first unmatched action. [Historical replay checks](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/historical_prefix/README.md) · [Targeted branch result](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/physical_audit/branch_conflicts.md)

- **November 30 randomized-action follow-up.** The original controller replay stores a uniform random override flag for 20,036 of 100,000 transitions. Pooling all actions would entangle action choice with the collector's state-dependent policy. The new [replay probe](hpc_runs/first_hit_control/randomized_action_probe.py) estimates requested-versus-alternate one-action effects on these identified interventions before scheduling more native rollouts. Its known-positive, reversed-action, blind-policy, terminal and missing-support tests pass. A held-out action effect qualifies the local choice. Long-range claims require the [closed-loop matched-start evaluation](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/README.md).
- **Checking policy imitation at real branch choices.** The final-layer student matched the planner on 53.44% of eligible native requests and reproduced both required actions on just 0.04% of ordered command pairs where the planner chose differently at the same state. Report this paired agreement alongside held-out interventional steering and complete per-landmark counts when qualifying a distilled policy. The [implementation and matched controls](06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/planner_distillation/README.md) reproduce the causal estimates and both frozen weight files on rerun.

- **Evidence:** The odor/CA3 plan required first-distinct DG outcomes and
  ordinary target-hit rates. Its immutable StudySpec requested the canonical
  intervention protocol but omitted
  `terminate_on_first_distinct_exclusive_outcome`, so 40 successful jobs wrote
  target-hit trials only. Their hit masks do not preserve the first wrong
  event's identity or order. A separately fingerprinted evaluation-only
  StudySpec was needed for 40 additional first-distinct jobs.
- **Impact:** A completed 40-row intervention manifest looked sufficient while
  one declared outcome was unidentifiable. Target-hit stopping also favors the
  commanded identity over a shuffled target assessed only before that stop.
  The later first-distinct evaluation exposed a second ambiguity: its
  context-matched shuffled target is a retrospective label on the commanded
  trajectory, not an alternate command executed from the same state. The
  requested matched-start causal contrast therefore still needs the separate
  exact-start evaluator.
- **Improvement/status:** Pending validator or study-review check. The
  [intervention protocol](04_implementation/reusable_place_field_telemetry.md#target-control-intervention-protocol)
  should require an explicit stopping-rule declaration for new studies and
  verify that each requested outcome is present in the trial schema before
  print-only submission. Keep historical StudySpecs and fingerprints valid.
- **Acceptance:** A focused test rejects a new study that requests
  first-distinct reporting but declares target-hit-only output; the reviewed
  manifest identifies stopping rule, whether alternative commands are
  executed, and expected outcome columns before any Slurm job starts.

### Make policy-swapped multilayer probes a canonical optional evaluator mode — 2026-10-07

- **Evidence:** The established place-field sweep records DG under the normal
  policy and uses an inclusive 10k endpoint. The frozen behavior-field test
  needed exact 50k decisions, independent random motor-action controls, and
  aligned CA3, decoder-1/2, value, and action traces. Its short paired
  preflight validated hook and action contracts, but inspecting the historical
  config after initial submission exposed restored `train_dir`, cache, and
  W&B paths in the retired workspace; those 36 jobs were cancelled before
  producing traces. The corrected adapter overrides paths before environment
  construction and has a focused regression test.
- **Reanalysis evidence:** Adding paired bits per step and matched-bin mean
  activity reused all 54 frozen traces through the adapter's pair-only mode.
  The 720 previous normalized rows were byte-for-byte unchanged, while the
  ten-visit map-only sensitivity rows reproduced all 144 full-length pairs.
- **27 November metric-label follow-up:** The first-hit report inherited a
  misleading bits label from the legacy `spatial_information` name. The
  canonical formula retains activity amplitude; the telemetry document's
  introductory warning was correct but its raw-contract table still said
  bits per unit. Both display labels are corrected. Extend the existing
  metric-metadata improvement to include formula, normalization and spatial
  support, with a gain-scaling check: multiplying DG activity by $c$ must
  multiply this score by $c$. Accept bits-per-activation labels only for an
  explicitly normalized metric. This avoids repeating native evaluation to
  resolve a display-unit ambiguity.
- **Impact:** A future policy-sampling study could duplicate the thin adapter
  or mix incompatible decision counts and spatial-score denominators.
- **Improvement/status:** The [current adapter](hpc_runs/behavior_field_probe.py)
  and [metric module](hpc_runs/behavior_field_metrics.py) are reusable; the
  54-probe 50k study and its analysis completed. Integrate an
  optional policy/readout extension into the established
  [place-field workflow](04_implementation/reusable_place_field_telemetry.md)
  while retaining the 10k DG contract and manifest compatibility.
- **Acceptance:** One reviewed manifest can run own and seeded random actions
  at an exact decision count, verify frozen parameters and trace alignment,
  and produce the historical DG score plus matched-support normalized and
  bits-per-decision scores without a parallel checkpoint loader. A new score
  can be recomputed from saved traces without rerunning DMLab or full maps.
  A staged historical config must
  fail preflight if any restored output/cache path escapes the active workspace
  before an environment is constructed.

### Keep sync-first Markdown repositories on the default branch — 2026-10-07

- **Evidence:** The October 7 branch reconciliation found poster commits
  already present on `main` and a CA3 plan conflict on an older branch. The
  Obsidian vault continued to advance on `main` during that work.
- **Impact:** Routine note branches create duplicate histories and stale report
  paths, then require merge work before the files are available through sync.
- **Practice/status:** Use `main` for ordinary Markdown, report, index, and
  vault-sync edits; commit and push those changes directly. Create a branch or
  worktree only when the task needs genuine isolation, such as parallel code
  changes, a risky experiment, or a reviewable release. Merge it promptly once
  that need ends. Do not create a branch merely because a new task started.
- **Acceptance:** Routine documentation work reaches the remote default branch
  without a temporary feature branch. Any new branch has a specific isolation
  reason and is reconciled before it becomes a stale parallel copy.

### Validate declared scalar tags against runtime events — 2026-10-07

- **Evidence:** Both push–pull calibration StudySpecs passed schema validation,
  real argument parsing, and submission audits, but their provisional
  `analysis.window_metrics` aliases for encoder feedback and worker magnitude
  did not match the tags emitted in the first TensorBoard files. The actual
  paths are recorded in the [execution report](06_experiments/controllers/push_pull_ablation_20261007.md).
  The 12 October C15 constant-hit preparation again required direct event-file
  tag inspection to find `intrmotiv/hrl/control/correct_count` and
  `intrmotiv/hrl/control/correct_reward_magnitude_mean` before computing its
  family-specific [calibration](06_experiments/reward_credit/results/cosyne27_staged_push_pull_20261010/c15_worker_calibration_20261012.json).
- **Impact:** A submitted StudySpec can have correct training commands yet
  silently miss a declared analysis metric. Editing its tags after submission
  would change the study SHA-256 and obscure provenance.
- **Improvement/status:** Pending. Add a print-only metric-tag check that reads
  a short reference event file or a versioned runtime tag catalogue before
  submission. Keep the existing [canonical workflow](04_implementation/standardized_study_workflow.md)
  and its StudySpec contract; do not infer tags from run names.
- **Acceptance:** A deliberately misspelled analysis tag fails the new check
  before submission with the nearest observed runtime tag, while a valid
  study passes and retains its original fingerprint.

### Prescribed DG channels need explicit evaluator provenance — 2026-10-07

- **Evidence:** In the four-field ORACLE qualification, the encoder replaces DG
  channels 0–3 after the learned projection threshold. The standard frozen
  evaluator's `raw_dg_*` and `pre_threshold_*` arrays reconstruct activity from
  the unused projection rows. Its 500-decision post-replacement
  `active_fraction` for those channels was `[0, 0, 0.004, 0]`, while
  `raw_dg_active_fraction` reported unrelated nonzero values for all four.
- **Impact:** A reader could mistake unused projection maps for the prescribed
  place fields and draw a false representation conclusion. The 19-by-19
  standard map grid is also too coarse to certify an 80-unit support diameter.
- **Improvement/status:** Pending. Add channel provenance to the manifest/NPZ
  contract and an optional pose-aligned post-replacement DG sample array or
  field-specific verification summary. Keep existing raw and post-inhibition
  arrays compatible; label the unused projection rows explicitly in reports.
  See the [four-field study](06_experiments/dg_goal_control/four_prescribed_dg_controller_20261007.md)
  and [evaluator workflow](04_implementation/reusable_place_field_telemetry.md).
- **Acceptance:** A prescribed-DG checkpoint probe identifies which rows were
  overridden, verifies sampled activities against the declared field function
  at recorded positions, and does not present unused projection maps as the
  oracle fields. Add focused tests for the provenance metadata.

### Complete spatial and control analyses must ship with study results — 2026-10-07

- **Evidence:** The odor/CA3 40-run coverage report was delivered while the
  declared place-field jobs were still finishing. After all 70 field rollouts
  and 200 online spatial/graph snapshots were available, the place-field,
  trajectory, and graph analyses still needed a separate user request.
- **Impact:** A scalar-focused answer hid complete spatial evidence and made
  the user track the analysis lifecycle manually. The original three-component
  wording also omitted causal goal control and persisted in the telemetry guide
  and experiment index after the primary standard was corrected.
- **Improvement/status:** The [standard study workflow](04_implementation/standardized_study_workflow.md#analysis-completion-standard)
  now requires place-field, trajectory, graph, and matched-command control
  evidence when applicable. The telemetry guide and experiment index were
  reconciled on 8 October. Advance pending components within an authorized
  study task; create recurring monitoring only when requested.
- **Acceptance:** The next completed training-study report links inspected
  place-field, trajectory, graph, and control figures/tables from its index entry, or
  explicitly identifies an unavailable component and keeps analysis status
  open, before announcing the study analysis as complete.

### Place-field trajectory plotter assumes historical family labels — 2026-10-07

- **Evidence:** The established NEMO2 `evaluation/plot_place_field_trajectories.py`
  filters panels to `fixed_flat`, `global_hrl`, `stream_long_hrl`, and
  `long_flat`. The odor/CA3 StudySpec has a C15 ARR–MON–FiLM family; its
  complete 70-row place-field manifest and derived tables passed canonical
  postprocessing, but the old family-panel plotter cannot display this family.
- **Impact:** A valid new study can yield empty or misleading standard
  trajectory panels despite complete telemetry. This study used the canonical
  derived tables and a thin StudySpec-aware comparative renderer instead.
- **27 November recurrence:** The exact C05 source-policy directory contains four empty historical-family `trajectory_*.png` metric charts. Its `trajectories/per_checkpoint_grids` image is byte-identical to the field grid, not a physical path. The [bounded retrieval and inspection receipt](06_experiments/controllers/fixed_goal_first_hit_20261127/runtime/field_preview_retrieval.json) records both facts. Filenames and populated directories therefore cannot certify trajectory evidence. Reused field arrays supplied readable maps without another native sweep; the current first-hit evaluator records actual pose/DG/action paths for separate analysis.
- **Improvement/status:** Pending. Let the standard plotter group by declared
  StudySpec factors or manifest families, without a fixed list of historical
  controller names. Keep metric definitions in the
  [telemetry workflow](04_implementation/reusable_place_field_telemetry.md).
- **Acceptance:** A focused test renders nonempty panels for this C15 study
  and the four historical families, preserving their existing values and
  checkpoint ordering. Reports distinguish checkpoint-metric trends from physical paths, verify that the intended cohort contributes rows, and expose an empty cohort instead of rendering an apparently complete evidence panel.

### Concurrent place-field jobs overwrite the shared raw summary — 2026-10-07

- **Evidence:** All 30 odor/CA3 seed-99 5M/10M/25M jobs completed and wrote
  distinct `place_fields.npz` files, but their shared `production_10k/raw/summary.csv`
  contained one data row. `place_fields.py` writes that CSV to the common raw
  directory from each independent job. The documented postprocessors recovered
  complete 30-row checkpoint tables and 480 unit rows from the NPZs.
- **10 November recurrence:** Both cue-transfer sweeps again left one shared summary row, despite all 189 independent NPZs being present. The canonical manifest postprocessor recovered exactly 28 original and 161 expanded checkpoint rows. The [result report](06_experiments/environments_transfer/cue_conditioned_reward_transfer_20261104.md#place-fields-and-trajectories) uses those reconstructed tables.
- **Impact:** The raw CSV looks like a completed batch summary but omits most
  jobs. A reader could wrongly conclude that only one evaluation succeeded.
- **Improvement/status:** Pending. Make the worker write a row-local summary, or
  leave batch aggregation entirely to the documented
  [place-field postprocessing](04_implementation/reusable_place_field_telemetry.md#postprocessing).
  Preserve the existing NPZ and downstream summary contracts.
- **Acceptance:** A concurrent ordinary-job sweep leaves one complete summary
  per artifact; postprocessing yields exactly one row per manifest row without
  reading or trusting the shared raw CSV. Add a focused concurrent-writer test.

### Repository navigation and duplicate provenance — 2026-10-02

- **Evidence:** A tracked-file inventory found about 5,900 files, more than
  5,000 of them under `06_experiments/`. An exact-content scan found 251
  duplicate groups (281 additional copies, about 32.7 MB). Most large
  duplicates are pinned inputs or copied figures used by different report
  bundles. Root-level subject notes, a launcher guide, empty Obsidian files,
  and tracked Finder metadata also obscured the actual entry points.
- **Impact:** Folder browsing hid the current result owner among scripts and
  artifacts. Deleting all identical files would break hashes, relative links,
  or replay inputs even though their bytes match.
- **Improvement/status:** A short [repository map](README.md), a focused
  [research index](00_index/README.md), and subject indexes for plans, runs,
  and abstracts now route readers to canonical owners. Clearly misplaced
  root files were moved; empty placeholders and `.DS_Store` files were
  removed. The [organization note](00_index/repository_organization_20261002.md)
  records the decision to retain provenance copies and historical paths.
- **Experiment Markdown follow-up:** The experiment folder contained 79
  top-level Markdown notes and 17 nested bundle notes. The
  [experiment README](06_experiments/README.md#complete-markdown-index) now
  assigns every study note one ordered, role-labeled catalogue entry. Four
  same-study report pairs and one loose second-iteration question note were
  consolidated; the [merge strategy](06_experiments/ORGANIZATION.md) records
  the boundary. The later physical reorganization moved 70 notes into six
  topic folders, reducing root Markdown clutter to five files. The five-cue
  and corrected-core reports retain their old paths because a poster manifest
  and C15 registry respectively cite them. A content-preservation check
  confirmed that the four merged source reports survived in their owners;
  local-link and math checks cover the moved notes. Pinned nested Markdown,
  data tables, and result bundles remain in place.
- **Historical hash boundary:** The poster candidate manifest still records
  SHA-256 `ce9d1329...` for the five-cue report, while the report at the
  current `HEAD` already hashes to `72939b71...`. The reorganization did not
  edit that report or manifest. Treat the manifest as a historical input
  snapshot; if the gallery is regenerated, pin or recover the exact report
  version before judging its replay against current prose.
- **Branch reconciliation, 7 October:** `git cherry -v main` marked both
  `codex/poster-exemplar-gallery` commits as patch-equivalent to work already
  on `main`; its old report locations differed from the current catalogue.
  The branch was joined by ancestry after checking those patch IDs, retaining
  the current tree. The CA3 branch had two unique commits and a plan conflict;
  the later direct-z recognition decision remained authoritative. For future
  merges, check ancestry and patch equivalence before reconciling stale trees,
  then verify every feature tip is an ancestor of `main` and every new report
  has a catalogue entry. The dated NEMO2 release record is indexed separately
  from the later G500 production report.
- **Navigation follow-up, 4 November:** The root README now maps each numbered
  folder to its role, while this log has a [problem-based entry table](#find-an-issue-by-problem).
  The experiment index maps all nine topic folders and shared versus topic-local
  bundles, routes easy-landmark and C01 readers to their existing result owners,
  and distinguishes the readable corrected-core report from its pinned input
  copy. COSYNE completion details stay with its evidence index and reports.
  The abstracts and run indexes separate editable sources, historical material,
  and generated handoff copies. Existing scientific reports, pinned paths, and
  issue headings remain authoritative.
  For future navigation work, extend the nearest existing index and check its
  local paths and section links before creating another overview.
- **Structural follow-up, 4 November:** Four COSYNE writing notes had remained
  in `99_inbox/`, including a substantive `Untitled.md`, despite having a known
  submission home. They now live in
  [the submission's writing drafts](07_abstracts/cosyne_2027_submission_draft/README.md#earlier-writing-drafts)
  with descriptive names; their evidence links and the five incoming
  experiment-report links were rebased. The inbox retains the unresolved CA3
  idea. Preserve the distinct drafts and author comments rather than merging
  them into the current manuscript. The duplicate `layout_versions/input_layout.svg`
  and `layout_versions/revised/input_layout.svg` under the September poster
  remain separate: each is a manifest-pinned source, and the renderer writes
  the revised copy when a new attachment is supplied. Deduplicating them through
  a shared writable link could overwrite the earlier source. Pinned study,
  data, asset, and packaging copies also retain their paths and bytes.
- **Acceptance:** Every newly moved file has a working index path, all local
  links in changed Markdown resolve, and the tracked tree contains no
  `.DS_Store` or empty placeholder files. Future study updates link their
  report, StudySpec, pinned data, and figures through the existing result
  owner before considering a broader move. Recheck that the README catalogue
  covers every topic-folder and nested Markdown note after future merges.

### Layer-2 ResNet+LSTM baseline functional qualification — 2026-10-02

- **Evidence:** With `resnet_impala`, the current `Default` encoder uses Sample
  Factory's trainable IMPALA ResNet; it rejects `layer2_resnet18`. The IntrMotiv
  encoder accepts the frozen ImageNet trunk but retains the DG projection. A
  CPU probe requesting `core_name=Default`, `rnn_type=lstm`, and `rnn_size=256`
  yielded `rnn_size=3533`. The shared actor-critic's default
  `ppo_dg_gradient=stop` detaches the entire `ModelCoreRNN` output when that
  core is selected. The `Default` encoder also uses token-instruction handling
  and a different depth path from the current numeric cue and inverse-depth
  IntrMotiv encoder. See the
  [baseline implementation and comparison contract](04_implementation/architecture/resnet_lstm_baseline_20261002.md).
- **Impact:** A flag-only `Default` run changes the visual representation,
  trainability, observation processing, recurrence size, and PPO credit path
  together. Its outcome cannot isolate the effect of IntrMotiv's memory and
  controller architecture.
- **Improvement/status:** `SF_hipposlam` commits `dafb6ecc`–`e8506c9b` add opt-in
  `--layer2_lstm_baseline=sparse|dense`. Both arms reuse the frozen layer-2
  trunk, DG-width linear/BatchNorm projection, cue/depth transforms, direct
  bypass, LSTM wrapper, and external-reward PPO. Dense removes the sparse
  threshold; `off` preserves old runs. Local actor and regression checks pass
  (50 tests), including PPO gradients and packed replay. The paired
  [StudySpec and NEMO2 qualification](04_implementation/architecture/resnet_lstm_baseline_20261002.md#verification-and-qualification)
  passed a two-row submission audit, two 4,608-frame training jobs, two exact
  checkpoint reloads, and two 64-decision checkpoint policy rollouts. All six
  jobs exited 0; each arm made 18 optimizer updates, with finite losses and
  nonzero running return estimates. The shared reload checker now selects the
  learner through the training factory (`SF_hipposlam` `991e6005`), and its
  focused tests passed on NEMO2. Both arms have equal parameter counts:
  628,553 trainable and 683,072 frozen in the eight-action configuration.
- **Remaining acceptance:** The single short rollout per arm had zero reward
  successes, so measure physical reward success with a longer, replicated
  evaluation before interpreting learning. A later CA3 comparison must match
  the external reward and state its DG objective and PPO gradient boundary.
  Keep the active older NEMO2 checkout pinned while its jobs depend on it;
  the qualified current `master` is available in a detached checkout. Do not
  label dense projected features as raw ResNet or DG place-field telemetry.
- **Reusable lesson:** The desktop Sample Factory smoke was blocked by
  `torch_shm_manager` sandbox permissions; compute-node training was decisive.
  DMLab map initialization consumed most of a six- to seven-minute smoke while
  frame counters remained zero. Check child CPU use and map-build logs before
  declaring such a run stalled. Reuse the validated StudySpec and training
  learner factory for future checks instead of handwritten launch or reload
  variants.

### Result reports need a stable owner and freshness check — 2026-10-02

- **Evidence:** The CA3 follow-up and five-cue frozen-DG controls each had a
  detailed interim report alongside a later report. The experiment index
  pointed readers to older 25M/50M states even after complete 75M comparisons
  existed. The September 22 poster synthesis still described five-cue
  transfer as having no plottable result after the frozen-DG endpoints arrived.
- **Impact:** Readers can treat an older incomplete matrix as the current
  result, miss a later negative transfer finding, or conflate online spatial,
  frozen-policy, and heldout outcomes.
- **Improvement/status:** The two interim reports were folded into their study
  owners with early tables, figures, and provenance preserved. The
  [experiment status map](06_experiments/README.md) and
  [open-analysis register](06_experiments/open_analyses.md) distinguish
  completed contrasts from missing ones. Further consolidation is warranted
  only when another interim report has a complete same-study successor.
- **9 October recurrence:** The orthogonal episode-long, longer-credit,
  source-clock, goal-value-stop, and reward-decision notes all described parts
  of one comparison. The index still called the twelve completed 150M runs
  pending and omitted completed 75M exact-start trial files. The
  [cross-study result owner](06_experiments/dg_goal_control/episode_long_dg_comparison_20261009.md)
  now pairs seeds and ages by question; batch files retain methods and
  provenance. This was a report freshness failure, not missing training data.
- **Improvement/status:** Before updating a result owner, audit terminal
  job/checkpoint status and completed evaluation artifacts. When several
  StudySpecs form one declared scientific program, use one question-first
  result owner with batch files as supporting records. The unified report
  applies this manually; an automated artifact-freshness check is pending.
- **Acceptance:** Each active study has one result owner, dated snapshot
  reports link forward to it, and index claims state their evidence age and
  protocol. A local-link and obsolete-reference check passes after any report
  merge. Use the [standard report structure](06_experiments/README.md#6-standard-report-structure-going-forward)
  for updates.
- **DGP follow-up (2026-10-06):** The DGP result owner still led with its
  23M running-batch diagnosis although all 24 runs and 96 spatial milestones
  had completed. The existing audit now begins with the full 75M factorial
  outcome and retains the interim text as dated history; the experiment index
  points to that owner. For similar studies, check whether a later complete
  collector manifest exists before updating an interim narrative, and promote
  full-matrix results in the same report rather than creating another owner.
  The first revision summarized field scores but omitted the stored path
  diagnostics and field-shape gallery. A user follow-up caught that gap; the
  owner now distinguishes all-run online field/path summaries, selected map
  pages, and selected frozen probes. Future full-matrix syntheses should check
  the canonical collector's spatial and trajectory columns before declaring
  representation evidence complete. The later occupancy check exposed a
  second failure: `visited_cell_fraction` counts bins touched once across
  100k samples and roughly 1,690 trajectory fragments in selected DGP runs.
  Six frozen probes concentrated 50–78% of observations in ten bins despite
  much larger bin unions. Report occupied-bin fraction alongside concentration
  and path segmentation, and withhold distributed-field claims when the
  sampling distribution is narrow.

### Spatial summary exports need protocol and capacity provenance — 2026-09-28

- **Evidence:** The cross-run poster survey deduplicated 15 canonical CSV
  exports into 970 distinct online snapshots and 283 latest run windows.
  Twelve transfer rows omitted DG capacity, which was recovered from the same
  run's frozen summary; other capacities came from validated StudySpecs.
  Existing online mono-field fractions divide by eligible units, whereas the
  poster's mono-field fraction divides by all DG units. Pooling the unadjusted
  peak counts also reversed the sign of the graph association relative to
  capacity-normalized counts.
  The original corridor scatter also used one family color for all 27 runs,
  hiding wall-removal probability; the revised plots expose probability,
  architecture, and individual layout seeds at the shared saved age.
- **Impact:** A merged table can silently duplicate runs, mix sample protocols,
  or use incompatible denominators. Neighboring unpublished inputs can also
  make a figure impossible to regenerate from a clean checkout.
- **Improvement/status:** The reusable survey adapter now selects the latest
  saved age per run/protocol, verifies duplicate metric agreement, resolves
  capacity through source metadata, and saves pinned input tables plus hashes.
  The prospective-control sheet now uses an explicit DG 16 subset and
  data-fitted axes; its panel exports share that selection and scale. Targeted
  replotting from the saved point table avoids rebuilding unrelated surveys.
  Canonical summary-contract integration remains open; see the
  [telemetry workflow](04_implementation/reusable_place_field_telemetry.md).
- **Acceptance:** Canonical exports declare capacity, observation budget,
  representation protocol, graph-counter scope, and mono-field denominator.
  A pinned-bundle replay reproduces every plotted point without cluster access,
  and repeated summary exports never increase the point count.
- **Reuse evidence:** The C01/C05/C15 comparison linked six existing mono-field
  peak SVGs after verifying all per-unit flags and peak bins against saved
  records, and generated only the three missing C01 maps. Its unit, count,
  and peak-location tables retain zero-mono runs, all-DG denominators,
  eligible-unit counts, NPZ hashes, and the original field-file paths.
  The same adapter now exports fixed-eligibility dominance sweeps and
  all-active peak maps, with unit IDs and peak-bin observation counts; these
  distinct summaries prevent relaxed classifications from being mistaken
  for validated monofields.
  Compact rendering now reruns saved probe/graph outputs with fixed physical
  text, stroke, and marker sizes, preserving panel groupings. It reuses cached
  kernel arrays and exposes optional canvas scaling in the shared trajectory
  and flow renderers; flow arrow widths are retained in physical units.
  Peak labels use collision-aware placement in physical points, and the
  four-field grids share axes to eliminate repeated labels without shrinking text.
  The summary renderer accepts a width multiplier and reflows its title;
  the C01/C05/C15 summary uses 60% width with the same four panels.
  Verify the exported width and fixed font/marker sizes before local delivery.
  Use the comparison renderer’s `--compact-only` path for layout revisions,
  avoiding environment imports, new rollouts, and kernel recomputation.
  The top-four field renderer now accepts independent 0-to-unit-max color
  limits as the default view, reusing the same selection and raw maps.
  `--individual-fields-only` updates the default and explicit individual-scale
  figures and exports exact panel limits/source hashes. Shared-scale views
  have an explicit `place_fields_shared_scale.svg` filename.
  A delivery check found that a clean temporary clone had been pushed without
  copying results back to the user workspace. Verify hashes at the actual
  user-facing paths after synchronizing selected outputs; a successful push
  alone does not confirm local delivery.
  The C15 lineage adapter now binds 67 conditions to validated studies and
  runs their original paired contrasts through the canonical engine. Saved
  graph diagnostics cover 66 conditions; 33 locally staged run/protocol rows
  support full SVG stacks. Missing raw inputs remain an explicit availability
  table, with no automated SSH retry after authentication rejection.
  Array-only kernels initially imported the environment/learner and failed on
  mismatched runtime versions; lazy replay imports remove that dependency.
  The canonical graph renderer now accepts explicit stored/prospective labels,
  compact canvases, and SVG export. Six focused atlas checks pass.
  The [continuous-field candidates](05_plans/poster_20260929/continuous_fields/README.md)
  now reuse saved `field_mono_score` before binary classification and a pure
  canonical gain-invariant effective-area helper. Exact age/protocol joins give
  63 DG-16 means, but raw maps support concentration for only 45; the remaining
  18 support dominance alone. Frozen summaries omit policy IDs, so the adapter
  verifies checkpoint policy 0 before joining. Five-observation support checks
  preserve the online CPD ordering, while frozen and online coverage associations
  differ. No NPZ or runtime collector contract changed; 43 focused/canonical
  checks pass. Future exports should carry continuous shape means and source
  support explicitly, retaining unknown bins and undefined silent-unit shapes.
  The authoritative method is in the linked telemetry guide; reuse local unit
  tables before requesting raw archives. Rotated long labels initially exceeded
  compact 30-pt canvases, and two-line panel statistics overlapped adjacent rows;
  short names and one-line statistics preserve final print size and readability.
  Offline command expansion recovered all 12 saved DGP/Saturday models through
  `mean_dominant_component_mass`, despite raw-map availability for only four.
  The adapter keeps this threshold average separate from minimum-threshold
  dominance, joins model age through `checkpoint_frames` (replay `frames` is
  observation count), and verifies all four available raw-map summaries.
  Manifest and raw-map checks corrected a mistaken caption: both families
  used the same `reduced_sat.npz` replay. Local seed-paired plots now expose
  the replicated lift result and family-dependent shape association; missing
  full-family command outcomes remain absent. Reuse pinned summaries and
  verify panel identity before requesting cluster access.

### Poster assembly needs scoped SVG imports and preservation checks — 2026-09-29

- **Evidence:** The supplied Inkscape A0 poster already embedded many SVG
  definitions and off-page draft objects. Its control scatter extended beyond
  the right edge, and the original reference block was below the page. Generic
  imports risk colliding with existing Matplotlib IDs and affecting unrelated
  content through shared definitions.
- **Impact:** Filling one column can clip plots or alter user-protected header
  and left-column content even when the new data figures are correct.
- **Improvement/status:** The [poster composition adapter](06_experiments/compose_a0_poster_20260929.py)
  removes only explicitly identified right-column objects, prefixes imported
  plot IDs and references, verifies retained SVG subtrees, and records source
  hashes in the [build manifest](05_plans/poster_20260929/build_manifest.json).
  Earlier kernel panels reused the canonical support-aware summary rather
  than averaging unsupported offsets; those panels are now supplementary.
  The saved right column contains native vector groups
  and editable text. This is a thin artifact adapter, not a new study workflow;
  numerical contracts remain in [reusable telemetry](04_implementation/reusable_place_field_telemetry.md).
  Editorial review found that the plotted goal-action sensitivity is mean
  absolute **raw-logit** change, not an action-probability difference. The
  revised axis now follows the [metric reference](04_implementation/IntrMotiv_metric_reference.md).
  Unequal displacement bands now use their physical centers. The adapter can
  replace its named layer in the current SVG, preserving edits elsewhere.
  Compact mean/seed plots are regenerated at their final physical widths
  (383 mm for four panels; 191.5 mm for two). The user's typography review
  superseded the earlier 13 pt design: all plot text is now 30 pt, explanation
  is 40 pt, and measured glyph widths wrap the narrower text blocks. Short
  labels and smaller data areas accommodate those sizes without growing the
  low-information panels. The survey now fixes DG capacity at 16 (168 runs)
  and uses family shapes/colors; DG 32/64 are audited separately. Filtering
  changed the old replay-score/coverage null from approximately zero (38
  mixed-capacity rows) to rho 0.321 (18 DG-16 rows), so its narrative was
  removed. Point mappings and statistics are saved with the artifact.
  The [optional candidate gallery](05_plans/poster_20260929/candidate_plots/README.md)
  reuses that style and scoped SVG importer without editing the poster. Its
  [renderer](06_experiments/render_poster_candidate_plots_20260929.py) pins
  completed 75M transfer tables, recomputes heldout seed summaries from matched
  reset trials, and fails on mismatched starts, ages, duplicate trials or text
  extending beyond the export. Selection sheets keep imported panels at their
  original physical sizes. The transfer source DG is one frozen checkpoint
  reused across downstream seeds; plotting it once avoids implying three
  independent pretraining replicates. Short labels and parenthesized cue
  sample counts resolved crowding at 30 pt without reducing type size.
  The [WORKER versus RAND_DG comparison](05_plans/poster_20260929/worker_random_transfer/README.md)
  binds twelve completed W&B runs to their validated original StudySpecs and
  pins unsampled histories, configs, and normalized study fingerprints. Using
  `train/env_steps` avoids treating the W&B `_step` logging index as training
  progress. Fetching both arms from the same backend removes differences in
  export precision; small endpoint carries and logging gaps remain explicit.
  The shared reward adapter previously used opposite interval directions for
  AUC and curves/windows. All three now share the original AUC convention;
  five focused checks cover nonuniform bins, endpoint carries, future samples,
  and incomplete histories. Existing pinned poster tables were not rewritten.
  Every new curve integral agrees with its plotted AUC summary. Reuse these
  pinned logs and final-size plot helpers rather than repeating SSH discovery:
  SSH was unresponsive, while W&B contained the full training comparison.
  WORKER heldout trials remain pending; existing SOURCE_DG trials cannot serve
  as an evaluation of the transferred DG–worker–graph package. Follow the
  [standardized study workflow](04_implementation/standardized_study_workflow.md)
  for subsequent evaluations and preserve the declared experiment identity.
  The [three revised layout versions](05_plans/poster_20260929/layout_versions/README.md)
  start from the user's edited attachment rather than regenerating a stale
  poster. Their [adapter](06_experiments/revise_poster_layout_20260929.py) queries
  Inkscape bounds, retains all nine left-panel map/peak/path data fingerprints,
  and edits only their annotations plus named section objects. Repeated peak
  coordinates receive a combined selected-unit label, avoiding overlap after
  increasing labels to 30 pt. A compact family legend initially collided with
  duplicate horizontal labels; titles already identify those measures, so the
  duplicates were removed without shrinking type. Seed-averaged variants need
  their own age check: `CPU2048_DIRECT_F16_DDQN_HER` mixes 75M and 150M seeds.
  Its three runs remain in the full survey, but an explicit exclusion leaves
  55 eligible variant means. Acceptance: editable A0 alternatives, unchanged
  header/introduction pixels, all added text on page, distinct sample-unit
  labels, and source/geometry fingerprints in the manifest. Use the latest
  attachment and pinned survey for future edits; do not repeat cluster or
  historical-export discovery to revise a layout.
  The current [two-version revision](05_plans/poster_20260929/layout_versions/revised/README.md)
  combines transfer and prediction in both choices, with field fraction or
  continuous dominance plotted against exploration and control. The exact
  CPD predictor was audited against the pinned verbatim module and local
  learner: its loss reaches DG, the context adapter and its own head, while
  outputs remain outside action/manager selection. Two existing gradient
  checks confirm source-DG learning and DIRECT history detachment. Goal-swap
  and transfer-component diagrams replace the longer side paragraphs.
  Compare the entire left column against the previous delivered poster;
  checking only the attachment's introduction would miss later layout changes.
  Short conclusions avoid the page overflow caught by Inkscape glyph bounds.
  The user-selected [evolved B](05_plans/poster_20260929/layout_versions/evolved_B/README.md)
  reuses all 12 offline command models and joins TV by exact model identity for
  the six credit-assignment models with saved diagnostics. CPD's missing TV
  cannot be reconstructed from mean absolute logits. TV is a training-window
  diagnostic; frozen command lift is a retrospective matched-target difference,
  and mean-threshold replay dominance stays separate from online minimum-threshold
  dominance. Opposite within-family command associations prevent a universal
  field-shape conclusion. Helvetica was absent, so the shared font selector
  requires an explicit verified Nimbus Sans substitution and records it;
  editable SVGs retain the Helvetica declaration. A horizontal legend obscured
  six-point command scatters; a compact vertical key in unused left space fixed
  it. Compact survey correlations now sit in titles, clear of observations.
  Intentional font/event-key edits require data fingerprints plus unchanged
  header/introduction pixels, rather than an impossible full-left pixel match.
  Acceptance for this revision: all generated labels declare Helvetica, plot
  labels remain 30 pt, references are boxed, actual glyph bounds pass, and
  visual inspection confirms legends do not hide observations.
  Repository sync exposed 113 add/add SVG conflicts across the unfinished
  merge and subsequent remote integration. Their figure content was identical
  after canonicalizing local IDs/references and export timestamps.
  A working-file/index backup and XML comparison allowed mechanical resolution
  without changing plotted values or geometry. The poster adapters already
  fix `svg.hashsalt` and omit export dates; extending deterministic export to
  older gallery renderers remains a follow-up. Acceptance: two renders from
  unchanged inputs have identical SVG bytes and do not create sync conflicts.
  The [critique-review variations](05_plans/poster_20260929/layout_versions/critique_variations/README.md)
  now start from the latest author-edited B attachment. Matplotlib IDs normally
  identify groups rather than editable text, so the adapter assigns each text
  its own ID before querying Inkscape glyph bounds. This exposed collisions
  between zero ticks at scatter origins; additional horizontal-tick padding
  resolves them without reducing 30 pt type. Protected-region checks exempt
  only the measured old/new glyph bounds of one factual map-key correction:
  displayed numbers match `color_max`, not `spatial_score`. Three-arm transfer
  reuses the canonical reward integrator and validated StudySpec expansion;
  the correct provenance property is `declared_workflow_version`. Overlapping
  random controls cross-check TensorBoard against W&B within 0.12%, and
  `W_FULL` remains distinct from the plotted frozen-DG `W_WORKER` package.
  Acceptance: audit actual text glyphs, retain exact condition-heading XML and
  left-data fingerprints, record matched cohorts and study hashes, and verify
  all three alternatives without new telemetry or cluster discovery.
- **Acceptance:** Completed for this artifact: all new objects fit the first
  A0 page, SVG IDs are unique, imports use no external images, and equal-size
  Inkscape renders show zero pixel differences in the header and left column.
  Preserve this scoped-import and render-comparison approach in future edits.
  Read the canonical definition of each diagnostic before choosing its public
  label; plausible shorthand from old reports is not sufficient provenance.
  For future density revisions, regenerate small figures at their final
  widths instead of scaling their typography down, and use the pinned point
  table to avoid rescanning historical exports. Check grouping and protocol
  before promoting a pooled association to a scientific claim.
  Specify physical font sizes first, not merely a technical minimum, and
  re-evaluate the full narrative whenever a capacity/protocol filter changes.

### Frozen goal-conditioned probes omit aligned option events — 2026-09-28

- **Evidence:** The corrected-core seed-99 C05 and C15 place-field archives
  retain observation-time pose and goal-behavior aggregates, but `pose.csv`
  omits the core's `option_reset` and `target_hit` flags. Exact option-start
  and hit markers therefore required another frozen rollout from the terminal
  checkpoint. The [poster comparison](06_experiments/results/A0_poster_analysis_20260926/flat_goal_comparison/report.md)
  links the event-capture adapter and resulting marked trajectories.
- **Renderer regression/fix:** The compact-layout pass mistakenly read the
  sparse `option_events.csv` (1,505 C05 rows and 123 C15 rows) for path lines,
  creating straight chords between events. Full `pose_events.csv` streams
  contain 10,001 observations and twelve episodes. The comparison renderer
  now prevalidates complete streams against summaries and marker tables;
  missing full inputs fail before any figure is replaced. Shared segmentation
  breaks paths at resets or missing frames, and export preserves every vertex.
  Four focused regression checks cover sparse-input rejection, repeated
  episode IDs, agent separation, and reset boundaries. Reuse the
  [stream contract](04_implementation/reusable_place_field_telemetry.md#trajectory-and-option-event-streams)
  for future figure revisions; do not substitute marker tables for paths.
- **Impact:** Saved trajectory figures cannot be annotated with actual option
  events, and a fresh stochastic replay must be plotted as a distinct path.
- **Proposed improvement/status:** Add optional observation-aligned option
  reset, target-hit, and timeout columns to the canonical pose artifact for
  HRL runs. Keep flat and older archives readable. The poster adapter is an
  isolated read-only hook; canonical integration remains open. See the
  [telemetry workflow](04_implementation/reusable_place_field_telemetry.md).
- **Semantic check:** `target_hit` records any current option-target hit,
  whereas the topological manager has a separate `final_reached` flag. C15's
  `frontier_direct` configuration disables waypoint planning. Preserve the
  pre-update manager mode and final-completion flag in future event telemetry
  so return/validation targets can be distinguished from navigation goals.
- **Acceptance:** A short HRL compute-node probe writes equal-length pose and
  event columns, records option starts and completions at the same observation,
  and a plotter marks them without inferring events from path shape. Existing
  flat probes and historical CSV readers continue to work.

### Frozen spatial probes need a standard loop metric — 2026-09-28

- **Evidence:** The matched corrected-core C01/C02/C03/C05/C15 probes saved
  complete 10,000-decision poses, but the canonical summaries reported coverage
  and path efficiency without an episode-aware return measure. The poster
  comparison had to derive a mobile-window short-return fraction from each
  `pose.csv`. Its C05-versus-flat ordering reversed between 20- and
  40-decision windows, so a single visually selected path or lag would mislead.
- **Impact:** Claims that the flat decoder learns loops are difficult to check
  across runs, and low motion can masquerade as fewer loops.
  During the 29 September poster review, the selected C05 illustration was
  headed “Goal conditioning alleviates looping,” although only 19.8% of its
  valid 20-decision windows were mobile and its mean 40-decision returns
  exceeded C01's. The poster also retained predecessor-study conclusions.
- **Proposed improvement/status:** Add a small, documented family of
  reset-bounded return measures at declared decision lags to the canonical
  place-field summary, reporting mobile-window denominators and stationary
  fraction alongside coverage. The current one-off values and source files are
  in the [poster comparison](06_experiments/results/A0_poster_analysis_20260926/flat_goal_comparison/report.md); shared evaluator integration remains open.
  The [revised poster plan](05_plans/A0_poster_plan_20260926.md) now binds row
  headings to the matched evidence, carries the mobility qualification beside
  return plots, and replaces the inherited conclusion. Future revisions should
  start from the rendered artifact and the selected comparison's pinned table.
- **Acceptance:** A focused synthetic trajectory test excludes reset jumps,
  distinguishes a stationary path from a closed moving loop, and records counts
  at multiple declared lags; a real saved probe reproduces the poster CSV.
  Poster return panels retain mobile denominators and both lags, and the final
  conclusion refers to the displayed study rather than its predecessor.
- **Reuse lesson:** The complete C01/C05/C15 nine-run poster comparison reused
  archived poses and maps locally, with the existing flow and kernel functions.
  Adding a configurable exemplar seed list and paired-seed difference table
  avoided a new rollout or a separate analysis workflow. C01 has no goal options:
  use explicit not-applicable entries rather than zero goal-hit counts.

### Layerwise kernel artifacts should retain full spatial range — 2026-09-27

- **Evidence:** The poster replay saved only 13×13 DG/CA3/decoder-1 kernels
  from a 19×19 map. DG occupancy and rate maps were already saved and exactly
  reproduced a checked DG kernel value and pair count. Aligned CA3 and
  decoder-1 activity was not retained, requiring 54 checkpoint forward passes
  to obtain the missing offsets across the poster set. The historical CPD and
  Navigation8 100k-sample spatial snapshots preserve pose, actions, DG activity,
  and graph buffers but no RGB observations or aligned CA3/decoder-1 activity;
  21 historical CPD/corrected-core checkpoint replays were again needed for
  the requested three-layer kernels on a shared panel.
- **Impact:** A plotting-range change became a roughly 20–30 minute-per-run
  compute batch, delayed the poster analysis, and made its provenance harder
  to explain. Cue-specific outer offsets also proved sparse or unsupported.
- **Proposed improvement:** In the canonical common-history layer analysis,
  calculate all valid map offsets by default and save pair-support counts;
  optionally retain compact aligned layer statistics when flexible downstream
  reanalysis is needed. Use saved DG maps directly for DG-only changes.
- **Status:** Full-range poster kernels and support tables completed; general
  artifact contract improvement remains open. See
  [reusable place-field telemetry](04_implementation/reusable_place_field_telemetry.md).
- **Acceptance:** A 19×19 input saves 37×37 kernels for every measured layer,
  each offset has an eligible-pair count, unsupported pixels remain masked,
  and a new figure range can be rendered without a checkpoint forward pass.
- **Historical input-root finding:** Twelve CPD frozen-policy probes had to
  stage small checkpoints from a read-only legacy allocation because the
  evaluator validates inputs under the active output allocation. Accept
  verified read-only checkpoint roots while keeping outputs, caches, and
  temporary files in the active workspace. Shared integration remains open;
  validate a print-only review and one-row frozen preflight from a legacy
  checkpoint. This consolidates the historical replay finding with this
  full-range artifact entry rather than tracking the same kernel gap twice.

### Latest-common inventory must scan direct and milestone checkpoints — 2026-09-26

- **Evidence:** The D50 five-cue matrix had a 75,005,952-frame milestone in all
  six runs and a newer 75,022,336-frame direct checkpoint in all six. A
  milestone-only manifest would have submitted the older complete matrix; its
  first evaluation jobs were canceled when the newer exact common file was
  found. The corrected manifest uses 75,022,336 for all six conditions × seeds.
  The same omission recurred in DGC Direct: all three seeds had a
  300,007,424-frame milestone and a newer 300,023,808-frame direct checkpoint.
  Its old candidate probes were canceled and the exact three-seed analysis was
  rerun at 300,023,808.
- **Impact:** Manual checkpoint selection can violate the poster's latest
  common rule despite apparent milestone completeness and waste Slurm time.
- **Improvement/status:** The corrected manifest and staged-input mapping are
  saved in the [poster data](06_experiments/data/poster_missing_analyses_20260926/).
  Extend the canonical inventory to union saved direct and retained milestone
  checkpoints, then compute the maximum common frame count across required
  StudySpec rows immediately before submission.
- **Acceptance:** An inventory fixture with a newer common direct checkpoint
  selects it over the older milestone; missing one condition at that frame
  falls back to the next fully shared checkpoint and emits exact source paths.

### Frozen graph buffers need an explicit estimand label — 2026-09-26

- **Evidence:** The poster frozen evaluator exports `control_edge_confidence` and
  `control_attempts`, but not `control_prospective_successes` or
  `control_prospective_attempts`. Passing those stored buffers to the generic
  graph-outcome renderer gave the colorbar the false label “Prospective hits /
  attempts.” The poster adapter now calls the ratio “Stored edge confidence /
  attempts” and keeps command interventions separate. The later 39-run gallery
  could not regenerate a historical graph panel with the local renderer because
  that checkout's function does not yet accept `ratio_label`; it reused the
  saved panel with its historical provenance instead.
- **Impact:** A graph buffer ratio could be mistaken for fresh rollout success
  or causal goal control; this changes the scientific interpretation.
- **Improvement/status:** The graph renderer accepts an explicit ratio label in
  the isolated analysis sources. Add named graph-evidence types to the
  canonical evaluator and export both stored and prospective counters when
  available. Refer to the [poster batch](06_experiments/results/A0_poster_analysis_20260926/batch_summary.md)
  for the corrected comparison.
- **Acceptance:** A frozen archive with only stored buffers produces a stored
  evidence panel and no prospective-success field; an archive with prospective
  counters produces a separately labeled prospective panel; a focused test
  rejects mixing the two numerators and denominators. The checked-in renderer
  also accepts the label argument used by the gallery, so a saved graph can be
  regenerated without selecting a different evaluator revision.

### Observation-panel recording assumed the retired NEMO2 workspace — 2026-09-26

- **Evidence:** The canonical manifest submitter and worker accepted the active
  `fr_xl1014-corridor-geometry` workspace, but `observation_panel.save_panel`
  still required the historical `fr_xl1014-train` prefix. Three 10k-decision
  common-panel jobs had to be stopped before their final save. The poster
  analysis also needed 33 selected checkpoints and configs staged into the
  active allocation because the worker validates inputs and outputs against
  one workspace root. The command-intervention Python and shell entry points
  independently retained the same old root and a fixed home-source `cd`;
  their first preflight failed before loading a policy, while the isolated
  environment-aware copy completed 201 trials in 5,000 decisions.
  The failure recurred in COSYNE recording job 8331634 on 11 October: it loaded
  a 100M checkpoint and ran until panel write, then rejected the active
  workspace path. Its [log](06_experiments/results/cosyne_2027_snapshot_peak_spread/common_panel_preflight_8331634.log)
  is archived.
- **Impact:** Repeated representation comparisons waste rollout time or require
  roughly 16.4 GB of duplicate checkpoint inputs when source checkpoints are
  read-only in another allocation.
- **Improvement/status:** Two isolated evaluator source copies now resolve the
  panel path against `INTRMOTIV_WORKSPACE_ROOT`; a real save/remove smoke passed
  in both. The shared isolated copy also uses the declared runtime source and
  workspace for interventions. The shared training checkouts are unchanged.
  The selected-input mapping and panel patch are saved with the poster batch.
  Generalize these contracts in the canonical evaluator and permit validated
  read-only checkpoint roots while keeping all output, cache, and temporary
  paths in the active workspace. The later historical CPD frozen extension
  staged 12 further small checkpoints solely because the evaluator validates
  input and output under one allocation; the read-only kernel runner now
  accepts the legacy checkpoint root while retaining active-workspace outputs.
  The COSYNE recurrence shows that the canonical source fix is still pending.
  Its 38 terminal models were nevertheless replayed on one previously validated
  10,001-observation panel, with identical occupancy verified in the
  [common-panel certificate](06_experiments/results/cosyne_2027_checkpoint_fields/common_panel_analysis/occupancy_certificate.json).
  New-panel recording still needs the canonical path fix and a smoke job.
- **Acceptance:** A panel save under a declared active workspace succeeds and
  a path outside it fails; a print-only manifest can read an immutable
  checkpoint in an older allocation while every writable path remains in the
  active allocation; focused evaluator tests, one Slurm panel preflight, and
  one command-intervention preflight pass.
  See the [telemetry workflow](04_implementation/reusable_place_field_telemetry.md).

### DMLab cache default and workspace path audit

- **Evidence:** The IntrMotiv `dmlab_params.py` parser enables the level cache
  by default but derives `dmlab_level_cache_path` from the process working
  directory. On NEMO2 the source checkout is under the home filesystem, while
  bulk caches belong in the allocated workspace. Qualified StudySpecs provide
  explicit workspace cache paths, but an unconfigured new run does not.
- **Impact:** Starting outside the standard StudySpec launcher can write
  generated level data to home, contrary to the NEMO2 storage policy.
- **Improvement/status:** Workflow 1.14 derives the fresh-run cache from
  `train_dir/runtime/dmlab_cache`, preserving saved and explicit paths. The
  parser and NEMO2 focused tests pass. A single pre-submission check covering
  all bulk output paths, including temporary files, remains open.
- **Acceptance:** A fresh parsed NEMO configuration places training output,
  level cache, spatial telemetry, and temporary files under the same allocated
  workspace; a legacy saved configuration loads unchanged. See the
  [cross-run default audit](04_implementation/global_defaults_audit_20260926.md).

### Online snapshot targets were absent from a submitted StudySpec — 2026-09-26

- **Evidence:** The frozen-DG control StudySpec requested 5M/20M/50M/75M snapshots through training arguments but omitted `telemetry.online_spatial_target_frames`. The canonical `collect-spatial` command rejected the existing 20M NPZs as unexpected. An analysis-only copy adding the four declarations collected 42 valid snapshots without changing training.
- **Impact:** Telemetry can be recorded correctly yet rejected by the study workflow, delaying paired analysis and giving the original StudySpec an incomplete analysis contract.
- **Improvement/status:** Workflow 1.14 now rejects missing or mismatched online
  spatial target declarations for new StudySpecs, including automatic runtime
  schedules; focused desktop and NEMO2 tests pass. The [campaign report](06_experiments/cued_reward5_transfer_20260925.md) retains the original and analysis-only fingerprints because published old studies are immutable. The split CPU/GPU batch also required workspace symlinks directly to each nested `00_RUN` summary directory for canonical online collection.
- **Acceptance:** A focused validator test rejects mismatched or missing target declarations when online spatial telemetry is enabled, and a corrected future StudySpec collects every requested snapshot without an analysis-only copy. See the [standard workflow](04_implementation/standardized_study_workflow.md).

### Frozen random DG needs normalization calibration — 2026-09-25

- **Evidence:** Both uncalibrated random-DG qualification paths froze fresh BatchNorm moments at zero mean and unit variance. The GPU run had DG density 0, silent-unit fraction 1, and no DG-active transitions despite completing normally. Source-DG controls retained active fields.
- **Impact:** A nominal random-representation control could become a silent-DG ablation, making any pretrained-DG advantage uninterpretable.
- **Improvement/status:** The isolated five-cue add-on now calibrates random DG moments from exactly one unlabeled learner minibatch before PPO updates, then freezes them. The CPU/GPU qualifications report random-DG densities 0.0127/0.0111, active-transition fractions 0.528/0.489, one moment update each, and unchanged DG weights. The four-run gate passed and all 12 production controls were submitted with a complete audited manifest. See the [campaign record](06_experiments/cued_reward5_transfer_20260925.md).
- **Acceptance:** Both architectures show nonzero DG activity, exactly one random-DG normalization update, no source-DG normalization update, unchanged DG projection weights, and external PPO reward parity before the paired production controls launch.

### Fixed-reward batch submission can hit the Slurm per-user job cap — 2026-09-24

- **Evidence:** The 42-run fixed-reward transfer print-only audit passed, but after Slurm accepted 21 CPU and 8 GPU jobs, the next GPU `sbatch` returned `QOSMaxSubmitJobPerUserLimit`. Seven CPU jobs also entered `NODE_FAIL` during prolog and were requeued. The new 100-day workspace had ample storage; this was scheduler capacity rather than a path or disk failure.
- **Impact:** An all-at-once launcher cannot guarantee that every StudySpec run is queued when unrelated long jobs occupy the account limit. A partial manifest must not be mistaken for a complete scientific batch.
- **Improvement/status:** The original helper was stopped and its 33 accepted jobs were cancelled after a reward-path error. The five-cue replacement passed qualification and reused the idempotent quota-aware approach: Slurm initially accepted 21 of 48 production jobs, then reported the same per-user QOS limit. The helper retried every 60 seconds and ultimately recorded all 48 accepted IDs. See the [five-cue campaign](06_experiments/cued_reward5_transfer_20260925.md).
- **Acceptance:** A future qualified study reaches a combined submitted audit with all intended unique jobs and its own study SHA-256. Cluster node failures are distinguished from training failures. Fold quota-aware submission into the canonical launcher only if this failure recurs.
- **4 November bounded submission:** The 23-cell cue-transfer qualification exceeds the H200 16-submission allowance. The canonical Sample Factory launcher now supports opt-in `--slurm_max_submit`, retaining untouched `pending_submission` rows for the existing resumer. A focused test submits two of three jobs, resumes only the remaining row, then resumes again without duplication; desktop and NEMO2 pass. This is a bounded-wave mechanism, not automatic crash recovery. If `sbatch` fails or a process is interrupted after scheduler acceptance, reconcile the accepted manifest with `squeue`/`sacct` before retrying. The existing resumer does not automatically retry `submission_failed` rows.
- **Completed prerequisites can expire from the live queue:** The 23 qualification jobs had all completed successfully before their audit gate was submitted; older IDs were no longer accepted in an `afterok` dependency. Gate `8563876` was submitted only after saving a timestamped `sacct` proof of `COMPLETED/0:0` for every unique canonical job ID. The receipt records the original prerequisite set and the absence of a live dependency. A future launcher should accept either verified completed accounting or live dependencies, and reject missing/failed prerequisites; do not equate an expired live ID with failed training.

### Single-value reward-source setting did not control PPO reward — 2026-09-25

- **Evidence:** In the active `DistanceLearnerReward` path, `rewards_external` preserved the environment signal but `buff["rewards"]` was overwritten with worker reward before GAE. The option reward manager sampled returns from the same internal stream. The September 24 fixed-reward batch set `advantage_reward_source=external`, but that setting was honored only in other learner paths.
- **Impact:** External reward could terminate episodes and appear in telemetry without directly reinforcing any of the seven intended learning arms. The partial 33-job batch was cancelled and must not be interpreted as a transfer result.
- **Improvement/status:** The corrected isolated source selects the explicit external stream before GAE in the single-value learner. Eight short CPU/GPU qualifications completed, and every arm's PPO-reward mean exactly matched separately saved external-reward mean, including positive-reward batches. The waypoint manager's fresh reward buffers gained counts after training. A telemetry-only follow-up preserves worker rewards separately for diagnostics.
- **Acceptance:** Focused tests cover explicit external, internal, and legacy selection; real qualification telemetry shows exact PPO/external equality at positive-reward steps; manager buffers start fresh. A full production study still requires source-control arrival evidence and held-out evaluator qualification first.

### Uninformed flat goal mixtures can remain effectively static — 2026-09-25

- **Evidence:** With exactly uniform goal logits and a zero-initialized FiLM table, short flat qualifications preserved row symmetry. Seed-specific small logit jitter removed exact equality, but the first 262,144-frame runs still showed little movement. Distinct fresh goal-effect rows then gave DG 51 scratch and DG-only logit movements of 0.00539 and 0.00227, while all DG 50 mixtures stayed bitwise unchanged despite actor and DG updates. In the DG goal-write core, recurrent PPO replay was using a stored, detached goal vector instead of the current mixture.
- **Impact:** A successful actor or DG update does not by itself show that reward identified a useful latent goal mixture. A flat transfer claim needs direct mixture-change and physical-success evidence over longer training.
- **Improvement/status:** The corrected StudySpec initializes every flat arm near uniform with matched seed-specific jitter and no nominated target ID. Fresh flat actors receive a small seeded, row-distinct FiLM table; full transfer still loads the source table. Fixed-task goal-write replay now uses the current differentiable mixture. Packed-replay tests and the established goal-write tests pass. The three-arm DG 50 real-training requalification completed with mixture movement in every arm, positive external-reward batches, and exact PPO/external reward-mean agreement. A real-GPU DG 51 learner preflight also completed with mixture and DG updates. Final production print-only review remains.
- **Acceptance:** At meaningful training milestones, report mixture entropy, total variation from initialization, goal-effect row diversity, and held-out reward success for each flat arm. If the mixture stays static, identify the actual gradient bottleneck before claiming learned address selection.
- **Graph-HRL recurrence, 8 October:** The finite prescribed-DG and episode-long FiLM studies also used the zero-initialized goal-to-modulation matrix despite `policy_initialization=orthogonal` for the surrounding linear layers. The completed finite study retained weak command-action sensitivity, while twelve episode-long C15 and three C05 jobs were cancelled before planned outcomes. A new explicit `hrl_film_goal_init=orthogonal` setting initializes orthonormal rows with a seed-specific local generator; a focused test verifies that all other decoder weights and the global RNG stream match the zero-initialized control. The reusable preflight improvement is to display and test the **goal-path initialization** separately from general policy initialization, including an initial command-response check. Accept when a print-only study review identifies the goal matrix mode and a focused actor test confirms distinct command effects without changing unaffected weights.


- **4 November matched-conditioning qualification:** Comparing the existing simplex and unrestricted task-vector flags exposed the same initialization issue in a second interface: only the simplex path received distinct fresh FiLM rows, while the free-vector path began with zero FiLM and identical cues. The new opt-in `fixed_task_goal_init=matched_cues` in isolated runtime branch `codex/cue-transfer-20261104` matches effective cue vectors, fresh FiLM weights, and initial policy outputs without changing legacy defaults. The [transfer design and release record](06_experiments/environments_transfer/cue_conditioned_reward_transfer_20261104.md) owns the factorial, hashes, and launch status. Acceptance: paired initial policy parity and nonzero per-cue gradients in focused tests; then positive external-reward learning, exact frozen DG/BN parity, and cue/worker movement on compute-node qualification before the first production batch. Status: local and NEMO2 focused tests pass; all four compute-node learners pass positive reward parity, cue/worker movement, exact frozen DG/BN, and exact checkpoint restoration. Native heldout repeatability and the canonical field artifact check also pass; twelve production jobs are accepted and queued with dependent evaluations scheduled. The launch record owns the exact scheduler snapshot. Use the [canonical study workflow](04_implementation/standardized_study_workflow.md), rather than treating CLI validity as equivalent to a controlled initialization.

### Unfreezing DG did not isolate external-reward representation learning — 2026-11-04

- **Evidence:** `DistanceLearnerReward` adds its main encoder-credit objective even when `use_internal=False` and `extra_encoder_losses=False`; `encoder_grad_coeff` controls that gradient. Frozen-DG pilot runs cannot update DG through either path, but simply unfreezing them would combine intrinsic and PPO learning.
- **Impact:** A claimed reward-only representation treatment can instead change two learning routes and BatchNorm moments together.
- **Improvement/status:** The [81-run expansion](06_experiments/environments_transfer/cue_conditioned_reward_transfer_20261104.md#expansion-to-81-training-runs) explicitly separates BN-only, intrinsic-only, PPO-only and joint updates. Workflow 1.15 audits the declared routes, observed gradients, weight changes and moment changes. Actual-source tensor checks and native learner audits pass all 23 new cells. Recovery gate `8563922` also verifies all 23 checkpoint restores and the common-age milestone panel. BN-only retains only the existing unit-row normalization roundoff, confirmed by exact CUDA replay with zero DG Adam moments; frozen DG remains bitwise strict.
- **Acceptance:** Real learner checkpoints and telemetry agree with each route, calibrated random DG changes moments exactly once, and frozen worker parameters remain exact. Reuse the [canonical qualification audit](04_implementation/standardized_study_workflow.md), not a new batch-specific tensor checker.

### Policy-input masks must use encoder component widths — 2026-11-04

- **Evidence:** Native intervention job `8563826` completed correct/shuffled controls, then failed before a zero-CA3 decision because validation equated the entire bypass with its depth component. The actual D51 layout is ten depth features plus three fixed map features; the existing input probe already obtains the depth width from the encoder.
- **Impact:** A hard-coded width can reject valid models or accidentally remove map information during a purported depth-only intervention.
- **Improvement/status:** The evaluator now uses encoder-reported component widths. Focused regressions verify that zero-depth preserves map features and zero-CA3 preserves the complete bypass. Native recovery job `8563886` completed both masks; its combined certificate validates all four protocols and reuses the original successful control CSVs. Failed evidence is retained, and the new immutable release is `1cf64679`.
- **Acceptance:** Both masks complete native trials, preserve the true reward site and declared unmasked channels, and produce a combined provenance certificate with the earlier controls. Use the [canonical evaluation workflow](04_implementation/standardized_study_workflow.md) and the [transfer release record](06_experiments/environments_transfer/cue_conditioned_reward_transfer_20261104.md).

### Checkpoint audits must reproduce the learner's LR restore transition — 2026-11-04

- **Evidence:** Two expanded qualification reloads restored model/buffers correctly but failed raw optimizer equality: the saved last-step LR was 0.000196875 (scheduled 0.0002 times valid-sample fraction 63/64). `Learner.init()` intentionally reapplies the saved scheduled LR after loading the optimizer.
- **Impact:** Raw dictionary equality can falsely reject a correct restart; calling the resulting dictionaries exactly equal would also be inaccurate.
- **Improvement/status:** Workflow 1.15.2 reports raw equality separately from the named learner-init restore contract. It reproduces the actual first-group LR guard and group scales, then compares the entire expected optimizer state exactly. Focused tests reject unexpected LR, Adam moments/steps, group scales, weight decay, or counter changes. Training behavior is unchanged.
- **Acceptance:** Every production condition has a valid checkpoint-bound restore certificate, with any LR reset explicitly recorded; old successful certificates retain their original job and release. Failed attempts remain in the [qualification record](06_experiments/environments_transfer/cue_conditioned_reward_transfer_20261104.md).
- **Runtime lesson:** Native environment construction consumed about 101 of 105 seconds per reload; model restoration took under a second. Reuse complete hash-verified certificates and run independent missing checks with bounded concurrency. A future shared environment-info contract could avoid repeated setup, but must validate observation/action compatibility and must not consume training seeds.

### Native reward-contact rediscovery mixed task validity with a biased controller — 2026-11-04

- **Evidence:** The September 25 five-cue report and current job `8563712` each found cue-3 contact but did not certify all five sites. `cued_reward5_engine_preflight.py` probes opposite actions sequentially without restoring state, comparing against a stale distance; opposite probes can cancel. It also attempts only 4–7 of 269 possible spawn locations per cue. The current run verified native cue changes/spawn exclusion and +10 terminal contact at seed 1292, then was deliberately stopped.
- **Impact:** A slow or failed all-site search does not establish a reward-level defect. Treating it as a release gate repeats expensive, inconclusive discovery despite unchanged task code.
- **Proposed improvement/status:** Replace rediscovery with recorded legal seed/action contact fixtures as they become available. For this release, retain the structural all-five-site checks, bounded observed native evidence, real external-reward learner checks, and matched-reset heldout qualification. All-five physical contacts remain uncertified; the [launch record](06_experiments/environments_transfer/cue_conditioned_reward_transfer_20261104.md) owns that limitation. No new controller or environment change was introduced.
- **Acceptance:** A bounded compute-node replay reaches each declared site using recorded legal actions and asserts cue, excluded spawn, +10 reward and termination, with source/runfiles provenance. Keep it within the [standard qualification workflow](04_implementation/standardized_study_workflow.md).

### Source graph transfer was restricted to frozen DG — 2026-09-25

- **Evidence:** The corrected fixed-reward study copied source graph evidence only in its frozen-DG `W_GRAPH` arm. Runtime validation rejected `transfer_graph=true` when DG was trainable, despite the existing graph updating and decaying edge evidence from online DG events.
- **Impact:** The worker-refinement and full-refinement arms could not test reuse of the source world model as intended.
- **Improvement/status:** The restriction was removed; the revised 48-run StudySpec copies source graph evidence in `W_GRAPH`, `W_WORKER`, and `W_FULL`, resets reward-goal values, and retains `W_FIXED` as an empty-graph ablation. Local transfer tests and both sites’ full-refinement configuration parses pass. The revised 48-run print-only audit passes under the new StudySpec SHA-256; the first qualification exposed an invalid short-run spatial window, and two corrected short cluster qualifications are running, and production remains paused for proofread.
- **Acceptance:** Completed: both trainable-DG graph-transfer jobs on NEMO2 passed after direct telemetry-config validation; the 48-run print-only audit passes under StudySpec SHA-256 `34f584957735f00b09e3d439e08444977a84aeaa2d15ea7ca7640b41fd162ca9`; graph evidence changed while reward-goal buffers began empty. General follow-up: validate spatial cadence compatibility in the canonical StudySpec validator before rendering short jobs.

### Reward-site screening lacks physical outcomes for prospective edges — 2026-09-24

- **Evidence:** The [four-run reward-site audit](06_experiments/environments_transfer/fixed_reward_site_candidate_audit_20260924.md) found many well-tested DG-event edges in the 75M–300M online snapshots, but no saved per-edge physical arrival positions. The 100k pose/activity samples can show where a DG target activates, while cumulative prospective success counts cannot identify where each commanded success ended. W&B hit advantages were recorded between, rather than exactly at, several saved spatial milestones.
- **Impact:** A high graph success rate or one diagnostic field peak cannot safely determine a fixed physical reward region. Repeated target IDs can refer to broad boundary responses, and joining unequal checkpoint ages can misrank candidates.
- **Proposed improvement/status:** Keep the existing graph and snapshot contracts. The fixed-reward source probe records per-trial minimum distance, region entry, cell contact, target ID, matched reset seed, checkpoint, and terminal pose. Across 40 starts, nominated versus shuffled exact-cell contact was 14 versus 13 for DG 50 and 6 versus 5 for DG 51; alternative DG 6, 19, and 45 commands did not improve the DG 51 site in a 12-start screen. A focused extension of the canonical matched-command evaluator now records physical arrival from exact replayed incoming-DG prefixes; two frozen Slurm probes are running. A reusable join to same-checkpoint field maps is still needed.
- **Acceptance:** For an immutable checkpoint, the standard intervention output supports a source-by-target physical arrival table with all trials and failures retained, exact checkpoint provenance, and a test showing that shuffled commands use identical starts. The corresponding reward-site report can identify at least one region with observed commanded-versus-shuffled arrival probability or explicitly report that none qualifies. Reuse the [telemetry workflow](04_implementation/reusable_place_field_telemetry.md).

### Offline place-field evaluator still assumes corridor grid — 2026-09-24

- **Evidence:** The six-cell easy-landmark `render-telemetry` manifest was valid, but frozen 500-decision preflight job `8185734` failed after checkpoint loading: `traversable_field_components` received a 19-by-19 field grid and a 9-by-9 geometry mask. `place_fields.py` defaults to grain 19 and retains corridor coordinate bounds, while the landmark level declares a 9-by-9 grid over `[100, 1000)` on both axes.
- **Impact:** No offline landmark NPZ or 10k frozen place-field sweep can be trusted yet. Online geometry-v2 snapshots and their canonical atlases are unaffected; overriding only the grain would leave the coordinate bins incorrect.
- **Improvement/status:** Workflow 1.14 derives evaluator grain and x/y bounds
  from verified geometry and applies them consistently to thresholded, raw,
  worker, and pre-threshold maps. Synthetic corridor and landmark tests pass
  locally and on isolated NEMO2 source. One-row native preflight job `8218673`
  completed with exit code zero, a 9-by-9 NPZ, verified `[100, 1000]` bounds,
  pre-threshold arrays, and a valid summary. The 12-row 10k plan passed
  print-only validation; all twelve 75M field NPZs and canonical summaries
  were generated in the 2026-10-06 production sweep. All twelve matched
  twenty-policy/twenty-random complete-episode jobs exited zero, and the
  checked report retains their 240 paired episode summaries.
- **Acceptance:** A 500-decision landmark job writes a 9-by-9 NPZ with verified bounds, geometry fields, thresholded and pre-threshold maps, no traceback, and a valid summary; focused v1 corridor and v2 landmark tests pass on the exact NEMO2 checkout. Then print/review the 12-row 10k plan before submission. See the [telemetry workflow](04_implementation/reusable_place_field_telemetry.md) and [landmark analysis](06_experiments/environments_transfer/easy_landmark_maze_qualification_analysis_20260924.md).

### Newer workflow cannot audit the historical landmark launch — 2026-10-06

- **Evidence:** Workflow 1.14 rejected the unchanged 1.12 easy-landmark `jobs.tsv` because it rendered an extra `--depth_sensor_inverse=False` argument for every depth-enabled run. The pinned 1.12 workflow audited the same submitted rich and neutral manifests successfully, including analysis-only StudySpecs whose training rows are unchanged.
- **Impact:** Running a recent `audit-submission` against a historical launch can report a false command mismatch even when the newer workflow preserves the intended pass-through depth semantics. This complicates provenance review and risks prompting needless edits to submitted StudySpecs.
- **Proposed improvement/status:** Open. Add version-aware audit compatibility for a documented, semantically identical historical default while retaining strict comparison of all actual training arguments. Keep the launch-era workflow available as the current workaround; use the verified 1.14 source only for its geometry-correct evaluator.
- **Acceptance:** A focused regression fixture audits the original 1.12 landmark `jobs.tsv` under the current workflow without changing the submitted StudySpec or hiding a real depth-mode mismatch. See the [standardized workflow](04_implementation/standardized_study_workflow.md).

### Stored controller replay was duplicated into evaluation checkpoints

- **Evidence:** The September 23 NEMO2 audit found 4.514 TiB of checkpoint files
  in the corridor workspace. Mature stored-state controller checkpoints were
  3.9--4.0 GiB because each serialized the 200,000-transition replay. Milestone
  and best artifacts contained the same replay even though model evaluation does
  not consume it; disk exhaustion caused PyTorch writer failures in active jobs.
- **Impact:** A 30-minute milestone cadence multiplied replay storage across
  conditions and seeds, exhausted a 4.6 TB workspace, corrupted in-progress
  checkpoint writes, and left some failed learners appearing `RUNNING` in Slurm.
- **Improvement/status:** Future controller releases now distinguish full
  `restart` checkpoints from lightweight `evaluation` checkpoints. One atomic
  rolling restart checkpoint retains replay for exact continuation. Milestone and best
  checkpoints omit replay, declare `replay_included=False`, and fail clearly if
  passed to the training-resume path. The canonical qualified desktop source and
  isolated easy-landmark source contain the change; the isolated NEMO2 source is
  synchronized. Existing artifacts were pruned on September 23 to at most eight
  milestones per run:
  63.962 GiB reclaimed on G500, 498.023 GiB from the old NEMO2 train allocation,
  and 364.802 GiB from the corridor allocation. Post-cleanup scans found zero
  violating milestone directories on G500 or the three NEMO2 allocations.
- **Recovery outcome (September 24):** Thirteen learners wedged by ENOSPC were
  cancelled and restored from their latest full rolling checkpoints. Every
  selected checkpoint passed memory-mapped `torch.load` with controller replay,
  optimizer, target-network, publication and RNG state present. The historical
  release trees lacked the storage fix, so the first exact-source recovery was
  stopped after proving all learners advanced. Two isolated recovery worktrees
  at the original commits received only the qualified checkpoint patch; the five
  focused tests pass in each. Recovery jobs `8176438`--`8176851` all published
  new weights, retained exactly one full rolling checkpoint per run, logged no
  storage or fatal errors, and raised corridor free space from 399 GB to 752 GB
  by pruning obsolete replay-bearing rolling copies.
- **Acceptance:** Five focused checkpoint tests pass in both desktop source
  trees and in the isolated NEMO2 checkout. Before production release, verify a
  real mature-replay save: the rolling checkpoint must reload exactly, the
  milestone must support the manifest evaluator, its size must remain near the
  model-only baseline, and resume from it must be rejected.
- **September 26 recurrence:** The pinned CA3 G500 release still produced roughly
  4.2 GB checkpoints. Its production root held 246 files (about 919 GiB), scratch
  reached ENOSPC, and the queue status stopped updating on September 25. Authorized
  pruning retained eight files per run in each follow-up production root, including
  each latest archive-complete rolling restart: 579.53 GiB removed on G500 and
  393.26 GiB on CPU. G500 free space then measured 575 GiB. This cleanup did not
  deploy a serializer fix or restart stalled jobs. Exact deletion manifests and
  frame-spacing limitations are linked from the
  [matched analysis](06_experiments/ca3_goals/ca3_followup_analysis_20260926.md).
- [ ] **Deferred revival: four G500 CA3 follow-up runs.** User requested stopping
  them on September 26 and postponing revival. EMA/DOM seed 123 and EMA/UNIQUE
  seeds 8, 99, and 123 were stopped as verified process groups; all 144 processes
  exited on SIGTERM. Preserve their checkpoints. Before revival, use an isolated
  source with the qualified lightweight-evaluation checkpoint fix, fully reload
  each retained restart checkpoint, verify optimizer/replay/RNG/progress, audit
  non-overlapping continuation commands, and budget disk headroom. Do not restart
  automatically. The source is `SF_hipposlam_ca3_state_goal_followup_g500_9fbdcdc3`;
  the batch is `ca3_state_goal_followup_20260923_g500_production_v2`. The exact stop
  inventory is `manual_stop_20260926.json` in the batch root.
- **Lesson:** Checkpoint roles are part of the storage contract. Scientific
  evaluation artifacts should not inherit mutable optimizer or replay state
  merely because they share a serializer with restart checkpoints.
- **September 26 default audit:** [Master revision `24280570`](https://github.com/xiaoxionglin/SF_hipposlam/commit/24280570880a4e33143b2d1c6901e625d2f262c3) counts pinned frame targets
  inside the milestone retention cap while preserving one recent unpinned
  artifact. This closes the remaining `keep_checkpoints=8` plus five pinned
  targets accumulation. Historical StudySpecs that explicitly request an
  1,800-second cadence still do so; their fingerprints are unchanged. See the
  [cross-run audit](04_implementation/global_defaults_audit_20260926.md).

### Study factors were not available as a flat W&B grouping key

- **Evidence:** The CA3 predictive active-goal StudySpec declared one
  seven-level `architecture` factor, but Sample Factory received only the
  factor's scientific arguments. W&B therefore required nested grouping over
  six configuration fields, while the canonical seed-independent condition
  existed only in the StudySpec and run name.
- **Impact:** Dashboard grouping was cumbersome and could obscure the intended
  seven-arm comparison, especially when several scientific parameters jointly
  define one architecture.
- **Improvement/status:** Workflow 1.11.0 emits metadata-only `study_id`,
  `study_condition`, and `study_base` configuration fields. New dashboards can
  group once by `study_condition` and pair by `seed`. It also emits exactly one
  `wandb_tags` value equal to the condition; Sample Factory duplicates this as
  `config.wandb_tags`, providing the requested flat-list grouping shortcut.
  The behavior is default for studies declaring 1.11 or later and configurable with
  `training.emit_tracking_identity`. Existing submitted specs remain unchanged
  to preserve their hashes and audited commands.
- **Acceptance:** Schema and expansion tests prove the versioned default and
  explicit override, identical condition identity across seeds, rejection of
  non-boolean configuration, and no command changes for existing studies. The
  runtime parser accepts the three fields. Local focused tests pass; synchronize
  and rerun them in an isolated NEMO2 checkout before using workflow 1.11 for a
  cluster launch.
- **Lesson:** Analysis identity should travel with the launched run rather than
  be reconstructed from scientific parameters or parsed back out of names.

### Fixed geometry lacked accessible-area telemetry and release-scoped assets

- **Evidence:** Historical coverage divides by decisions but not accessible floor
  area. Online and offline maps use different axis conventions. Native corridor
  qualification also exposed Q3Map buffer overflow with full-hash filenames and
  non-identical RGB after same-instance resets despite identical spawn poses.
- **Impact:** Wall-density comparisons could reward reduced floor area, transpose
  wall masks, collide in native assets, or invalidate causal reset comparisons.
- **Improvement:** Shared geometry archive/verification and normalized episode
  coverage, explicit axis adapters, short native map names with full hash checks,
  isolated runfiles, and fresh-engine prefix replay with exact state checks. See the
  [canonical workflow](04_implementation/standardized_study_workflow.md).
- **Status:** Implemented locally; native nine-map qualification passes. Source
  staged remotely. The old `train` allocation reported zero free bytes; a new
  `corridor-geometry` allocation reports 4.6T available and passed write/fsync.
  Capacity readings must be checked on the target workspace, not interpreted
  as filesystem-wide exhaustion. The IntrMotiv launcher and project policy now
  use this allocation by default; the CA3 predictive active-goal release copied
  its required Python runtime there and passed zero-leakage print-only audits.
  A first CA3 qualification wave nevertheless reached its terminal snapshot
  with an omitted online-spatial override and inherited the old full workspace.
  The canonical submission audit now requires explicit spatial output and
  workspace roots whenever online spatial telemetry is enabled, validates both
  against the StudySpec workspace, and has a regression test for this leak. The
  subsequent offline gate found the ordinary-job telemetry submitter still had
  a fixed old-workspace guard; it now accepts and propagates an explicit
  workspace root to the worker. A bounded contextual row also caught worker-only
  spatial diagnostics being scoped under contextual output; the evaluator now
  computes them only when worker activity exists. Run checkpoint-heavy release
  audits as compute jobs rather than loading multi-gigabyte checkpoints on the
  login node.
  Native qualification passed (8109095). First training attempts exposed the
  previously documented long-TMPDIR shared-memory failure; stopped outputs are
  archived, and the template now uses short paths plus a fail-fast socket probe.
  The Python evaluators now honor the worker's workspace-root override. Early
  real-model gates also exposed unused-seed cache interference and missing PPO
  terminal pose telemetry; evaluation bypasses training seed selection and the
  shared pose reader uses the certified terminal binding. The 4 November cue-transfer review found a separate legacy heldout path reading the next reset pose after PPO termination. Its isolated evaluator now emits blank terminal coordinates with `terminal_pose_valid=false`, preserving reward success and latency; two semantic fixtures pass. Native repeated-reset qualification passes for two complete trials repeated with identical seeds; the [release record](06_experiments/environments_transfer/cue_conditioned_reward_transfer_20261104.md) tracks deployment. A true terminal-coordinate claim still requires a pre-reset transport channel. All nine 2M runs,
  nine real learner reloads, three frozen evaluator gates and all 18 spatial
  snapshots passed. All three standard field jobs and bounded matched-command probes also passed;
  the 27-run production batch completed 100M frames per run. Full production
  evaluation is launched. The command worker was corrected to honor the isolated
  source, terminal binding and short workspace TMPDIR before that launch. Full
  intervention production then exposed a native lifecycle failure: 36 rows
  aborted with buffer-overflow exit 134 after repeatedly reconstructing DMLab.
  A one-engine seeded-reset repair was rejected by the exact-state guard on all
  36 replacement rows (8127269--8127304) and bounded qualification 8127266:
  same-seed resets were not observation-identical. The authoritative evaluator
  was restored. The remaining fix is bounded fresh-engine process shards with
  an audited merge; exact matching must remain mandatory. The easy-landmark
  75M four-source pilot `8282298` completed in 33 minutes after 102 fresh
  engine constructions, with 20 exact starts, 80 paired comparisons, no
  censoring, and no buffer overflow. All twelve four-source rows then exited
  zero, giving 952 paired comparisons with no censoring; two rich DGP rows
  had one source with four rather than five starts, and the missing repeat is
  explicit. This bounded analysis does not replace a process-sharded
  full-source panel. The odor/CA3 16-source, 15-target, three-repeat
  qualification `8306935` reached more than 500 fresh engine constructions
  without a native crash but hit its eight-hour Slurm limit before producing
  a summary. Both failures point to bounded source shards with explicit
  coverage and merge checks rather than a longer monolithic job. An
  [evaluation-only patch](hpc_runs/patches/odor_v2_exact_start_source_sharding_20261008.patch)
  now prints source IDs in each ordinary Slurm command and delegates each
  shard to the unchanged exact-start evaluator; six focused runtime tests
  passed. Its first four-source qualification, `8314863`, completed in 2h44
  with exact starts, frozen policy and graph, 4/4 sources, 12/12 starts, 180
  paired target comparisons, no missing starts or censoring, and no native
  crash. The remaining 159 ordinary jobs await a final print-only audit and
  submission; a complete audited merge remains pending.
  Evidence is tracked in the
  [corridor record](06_experiments/environments_transfer/corridor_geometry_20260919.md).
- **Acceptance:** Nine maps connected and nested, common spawns, exact replay,
  zero reward and 120-second timeout, no geometry/pose model input, compatible
  telemetry tests, nine 2M preflights and checkpoint-bound reload/evaluator gates.
- **Lesson:** Compile actual Lua maps before scheduling training; cached map
  summaries alone cannot expose engine limits or reset-history dependence.
  Bind reload proof to immutable checkpoint hashes; archive shortened spatial
  schedules before production reuses run identities. Apply short TMPDIRs to
  evaluation workers as well as training. Matched-command qualification also
  needs an explicit source-count bound: fresh-engine construction can dominate
  despite an 8k-decision limit. Use a declared one-source/five-repeat qualification
  panel; leave production intervention budgets unchanged. Make the exact replay
  comparison authoritative. Neither many native reconstructions in one process
  nor same-process seeded resets are safe; isolate bounded fresh-engine work in
  short-lived processes.


### Atlas figure recipes diverged between batches — standardized and verified

- **Evidence:** CPU2048's private renderer replaced Navigation8's colored
  trajectory segments, markers, and headings with a low-opacity blue overlay.
  The user requested the previous style and a common atlas standard.
- **Impact:** Batch comparisons differed in readability and encoding; duplicated
  plotting code let field scaling and silent-unit display diverge too.
- **Improvement/status:** Shared workflow 1.9.0 recipes with style identifier
  `segmented-atlas/v1`; CPU2048 adapter delegates all four atlas figure types.
  38 tests pass locally and in the isolated NEMO2 analysis copy. All 24 entries
  were regenerated after the user renewed OTP authentication. The shared
  training checkout remains unchanged.
- **Acceptance:** Remote tests pass; all 24 CPU2048 entries regenerated with
  unchanged run/checkpoint selection; representative F16/F64 renders visually
  checked; provenance records the new figure style. Numerical CSV hashes are
  unchanged; the existing figure URLs are preserved.
- **Lesson:** Reuse the renderer, not just the metric calculation. Keep the
  [figure contract in the canonical guide](04_implementation/standardized_study_workflow.md)
  authoritative, and use batched artists to retain clear segmented trajectories.
  Stage both canonical test StudySpecs, not only the main reference; a missing
  secondary fixture caused one avoidable failed verification run.

### Place-field contact sheets are too dense for reports — 2026-10-06

- **Evidence:** The standard easy-landmark F16 frozen field export is a 1200×1206
  PNG with 16 maps and very small per-unit labels. At an ordinary 1000-pixel
  report width, the labels and maps are too small to inspect; F64 sheets are
  denser. The canonical 75M online atlas also puts 16 maps on each 1608-pixel
  page and uses 8-point cue IDs, which become too small at report width. The
  rich 100M SCR/DGP field rerender reproduced the same issue. The production
  report therefore links the full-size atlas and leads with readable all-unit
  metric tables.
- **Impact:** The numerical field analysis is valid, but readers cannot check
  field shape or occupancy visually from the default contact sheet at report
  scale. A superficially complete atlas can conceal this display failure.
- **Proposed improvement/status:** Open. Add a paged publication/report layout
  to the canonical frozen-field summarizer and online atlas renderer, using a
  verified scalable font and fewer field panels per page. Preserve the
  underlying NPZ and CSV contracts.
- **9 October recurrence:** The canonical 150M episode-long F16 frozen sheet
  again rendered 14-pixel unit labels on a 1200-pixel image, too small for the
  unified result report. A report-size renderer now reads the unchanged NPZ,
  transposes and masks maps exactly as the canonical sheet does, and uses
  inspected scalable 22–32-point Matplotlib labels. The reusable canonical
  summarizer still needs the same presentation fix; no metric contract changed.
- **Acceptance:** A representative F16 and F64 page has labels equivalent to at
  least 12 pt at 1000-pixel viewing width, no clipping, and legible fields and
  occupancy mask after visual inspection. See the
  [telemetry guide](04_implementation/reusable_place_field_telemetry.md).

### Matched uniform-random coverage is recomputed per checkpoint — 2026-10-06

- **Evidence:** All twelve completed 75M easy-landmark frozen jobs each
  ran twenty fresh-engine uniform-random episodes after their policy episodes.
  All twelve `uniform_random_episode_coverage.json` files are byte-identical
  (SHA-256 `3ceb7cad0c5a734fc9c65463b78b42b4c9f47eb6122786ecc29522db8dc52eb5`):
  same verified geometry, reset/action seeds, action set, and coverage curves
  despite rich/neutral visuals and different checkpoints.
- **Impact:** Repeating the same random baseline consumed substantial cluster
  time and DMLab engine constructions while contributing no new evidence.
- **Proposed improvement/status:** Open. Let the manifest-driven evaluator
  reference one immutable random-coverage artifact for an exactly matched
  geometry, action set, frameskip, reset/action seed schedule, and episode
  protocol. Validate its checksum and write explicit reuse provenance in each
  derived comparison; retain the option to recompute for a genuinely changed
  environment contract.
- **Acceptance:** A focused test rejects mismatched geometry, action set,
  episode length, or seeds; a 75M landmark rerender produces the same paired
  coverage table while running the random baseline only once. See the
  [telemetry guide](04_implementation/reusable_place_field_telemetry.md).

### Spatial collector rejected declared late milestones — fixed in isolated analysis

- **Evidence:** CPU2048 collection on September 17 rejected a saved 150M NPZ;
  `expected_spatial_targets` filtered declared targets through a historical
  5M–100M list. This also made completeness checks ignore later expected targets.
- **Impact:** Valid long-running studies failed collection; a successful early
  snapshot collection did not establish completeness at the declared horizon.
- **Improvement/status:** Workflow 1.8.2 respects declared positive unique targets.
  33 desktop tests and three NEMO2 regressions pass. Deployed only in the
  CPU2048 workspace analysis copy; shared runtime deployment remains pending.
- **Acceptance:** 150M/300M declarations survive discovery; invalid/duplicate
  targets fail; original default behavior stays available when no targets exist.
- **Lesson:** Check target declarations and collector validation before inferring
  a stopped run from available analysis artifacts. See the
  [canonical guide](04_implementation/standardized_study_workflow.md).

### NEMO source consolidation — complete; live-release retirement pending

- **Evidence:** September 15 inventory found the canonical `SF_hipposlam` plus
  36 alternatives, many with uncommitted changes or no Git metadata. Three
  alternatives support 44 running/queued jobs; the remaining 33 are retirement
  candidates at inventory. There are 373 distinct differing source-file hashes.
- **Impact:** Fixes and qualified controller modules were missing from the main
  checkout, while repeated copies made source selection and cleanup ambiguous.
- **Improvement:** Integrate the latest qualified controller with newer shared
  Git history, canonical workflow and baseline modules; preserve superseded
  prototypes in a complete workspace archive. Use one main development checkout
  and retain separate releases only while jobs require their source.
- **Status:** All 37 original checkouts archived and checksum-verified under
  `/work/classic/fr_xl1014-train/IntrMotiv/source_retirement_20260915/`.
  Published branch `codex/nemo-consolidation-20260915` passes pinned hooks,
  583 desktop tests, and 573 NEMO tests (10 CUDA skips). All 33 inactive folders
  retired after a fresh checksum comparison and job checks. The three live
  release folders remain; their source hashes were verified unchanged. Shared
  publication-worktree metadata is locked against pruning. Desktop depth work
  is preserved on `codex/local-depth-preserved-20260915`; both canonical
  checkouts use the consolidated branch.
- **Published result:** [GitHub branch](https://github.com/xiaoxionglin/SF_hipposlam/tree/codex/nemo-consolidation-20260915),
  final documentation revision `c002faff2c6832f9b0ce63bc6401f95e9cb4718d`.
  The [canonical procedure](https://github.com/xiaoxionglin/SF_hipposlam/blob/codex/nemo-consolidation-20260915/docs/intrmotiv_source_consolidation.md)
  records lineage selection, archive contents, verification, and retirement.
- **September 15 hold:** `controller_cpu_selected_20260914`,
  `controller_rr1_20260913`, and `controller_stored_production_release_20260912`
  were retained for live jobs, pending a fresh dependency audit after completion.
- **October 7 retirement:** A fresh NEMO2 audit found 18 dated sibling
  `SF_hipposlam_*` source folders, including the three releases above, and no
  active Slurm job referencing them. All 18 complete folders, including dirty
  files and Git metadata, were copied to the active workspace at
  `/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/source_retirement_20261007/checkouts/`
  and passed an `rsync -naciH` comparison before removal. The inventory,
  verification, and per-folder retirement record are beside that archive.
  Only the canonical `SF_hipposlam` checkout remains in the home parent folder;
  the six active jobs use a separate workspace source. Two stale Git worktree
  registrations remain (`controller_cuda_20260912` and locked
  `controller_publication_20260912`): automatic approval review rejected
  unlocking the retention lock, so Git metadata cleanup is pending approval.
- **Recurrence and proposed improvement:** The September 15 consolidation was
  followed by 15 more dated source copies by October 2, making another manual
  archive and dependency audit necessary. Record each frozen source checkout's
  owning study, jobs, and retirement condition when it is created; close the
  record once jobs finish and a verified workspace archive exists. Acceptance:
  a future source-release audit can identify inactive copies and their archive
  provenance from this ledger without reconstructing ownership from folder
  names and Slurm history. Keep the procedure in the
  [canonical source guide](https://github.com/xiaoxionglin/SF_hipposlam/blob/master/docs/intrmotiv_source_consolidation.md).
- **September 26 default-branch integration:** Published
  [master merge `7d533391`](https://github.com/xiaoxionglin/SF_hipposlam/commit/7d5333911e7adc88f576208c71ed4edf0132fa6b),
  combining the latest CA3, transfer, frozen-DG, geometry, landmark, and replay
  work with canonical workflow 1.12.0. The tested and published tree hashes
  match. Pinned hooks pass; desktop tests: 702 passed, 2 skipped; NEMO CPU:
  689 passed, 15 skipped. Source snapshots, job inventory, and local merge
  history are preserved under the active workspace's
  `IntrMotiv/source_merge_20260926/`. Live NEMO checkout files remain unchanged.
  Acceptance is met for publication; switching live releases still requires
  their jobs to finish. See the updated
  [canonical procedure](https://github.com/xiaoxionglin/SF_hipposlam/blob/master/docs/intrmotiv_source_consolidation.md).
- **Reusable integration lesson:** Branch tips alone missed uncommitted runtime
  fixes. Inventory dirty files by content hash and compare against prior
  snapshots, then reconcile new lineages in an isolated checkout. Normalize
  formatting before three-way comparisons. Preserve the current batched
  planner when integrating older scalar implementations; mixed-cue tests caught
  this compatibility boundary. Use the exact published tree hash as the final
  authority. Black's process pool stalled inside the restricted environment;
  pinned hooks completed with normal process access. The connected GitHub app
  publishes verified trees when shell push credentials are unavailable.
- **September 22 workflow-skew finding:** The consolidated training checkout
  still carries workflow 1.8.1 while the vault's canonical analysis package is
  1.10.1. New CA3 readout StudySpecs therefore live with the canonical package,
  explicitly declare 1.10.1, and validate there; copying a study into the
  training checkout is not a safe substitute for synchronizing the whole
  versioned package. Before NEMO2 submission, synchronize
  `hpc_runs/intrmotiv_study/`, rerun its focused tests, validate both study
  hashes, and perform the ordinary print-only/audit review.
- **September 22 CA3 batch release finding:** The first valid CA3 StudySpecs
  still inherited unreachable preflight telemetry targets, an old W&B group,
  and analysis grouping that pooled all seven architecture cells. The runtime
  also computed readout losses without routing them to canonical scalar tags.
  The release now requires generated-config parsing plus a seven-arm 2M runtime
  audit covering exact reload, scalar presence/finite values, calibration-path
  execution, and manifest-driven alias telemetry before any 21-run production
  submission. Acceptance is an audited artifact bound to the deployed commit
  and StudySpec hashes; relative qualification performance never prunes cells.
- **September 22 CA3 follow-up release finding:** An archived graph-planning
  optimization patch no longer applied cleanly to runtime parent `a28ffee4`.
  The safe recovery was a semantic port of validated-path and all-edge gain
  caching, with active masks, generations, evidence, and thresholds retained in
  cache invalidation. The follow-up release is commit `2e808531`; 441 selected
  runtime/workflow tests pass with 10 environment skips, and diff-scoped Black,
  isort, and flake8 checks pass. Repository-wide pre-commit additionally finds
  a pre-existing `E402` baseline in `intrmotiv_study/render_geometry.py`; do not
  absorb unrelated formatter churn into a scientific release. Acceptance
  remains remote tests, print-only and submitted audits, exact reload evidence,
  and manifest-driven telemetry bound to StudySpec SHAs `2a6bb9f6...` and
  `68a0911f...`. See the
  [NEMO2 release record](06_experiments/ca3_goals/ca3_state_goal_followup_nemo2_release_20260922.md).
- **Acceptance criteria:** Matching published/canonical commit; focused tests
  pass on NEMO; inactive folders removed only after a fresh job/dependency check
  and checksum comparison; live source folders and all training data preserved.
- **Reusable lesson:** File hashes are authoritative for dirty snapshots;
  commits alone are insufficient. Compare ASTs to identify formatting-only
  differences, merge against the organized parent, and reuse the pinned hook
  environment at `/tmp/intrmotiv-precommit-env` on this desktop. Preserve shared
  Git worktree metadata while any retained copies refer to it. Neither shell
  had GitHub push credentials; the connected app published the tree, whose Git
  tree SHA was verified identical to the tested source before updating refs.

### G500 training qualification and resource-aware direct execution — in progress

- **Evidence:** Actual GPU training rejected legacy W&B `start_method` settings,
  then hit a CPU/CUDA sentinel mismatch in reward progression. The runtime's
  wall-clock limit reads a counter that is never advanced, and the existing
  process launcher returns success even when a child fails. See the
  [G500 DG qualification record](06_experiments/dg_representation/dg_neighborhood_g500_20260914.md).
- **Impact:** Environment smokes and apparent idle GPUs do not establish
  training correctness, useful concurrency, or reliable termination.
- **Improvement:** Isolated W&B/device fixes; StudySpec-derived fixed-frame
  profiler with five-second resource samples, real frame counters, process
  identities and failure detection. Reuse the
  [canonical study workflow](04_implementation/standardized_study_workflow.md)
  for the scientific matrix. `intrmotiv_study.direct` now preserves real child
  failure, resource admission, duplicate-start exclusion and manifest provenance.
- **Status:** 38 desktop regression tests passed (one CUDA skip), 9 G500
  CPU/CUDA tests passed, 4 direct-queue and 3 profiler tests passed, and 2
  metric tests passed. All four scientific preflights passed shared-panel and exact model/optimizer
  gates; 12 production runs launched with four GPU slots. Six remote evaluation/
  transition tests pass. Monitoring and production checkpoint evaluation remain active.
- **Acceptance criteria:** Qualified worker/batch/concurrency measurements;
  accurate child failure propagation; no duplicate starts or source mutation
  during active jobs; online W&B; matched four-arm preflights pass before the
  already-authorized production queue starts.
- **September 15 revision:** User stopped the initial production to qualify larger
  sampler geometry. Extend the existing profiler with environments/worker and
  paired four-arm selection rather than a duplicate benchmark. Five focused
  tests pass. The earlier worker comparison also changed batch size and was
  confounded; the new search fixes all learning settings and measures concurrent
  throughput plus resource peaks before a fresh scientific gate and production.
- **Measured bottleneck (September 15):** Completed `w32_e8_ep1` SELF-arm
  profile reports 739.09 s training, of which 730.51 s is
  `bptt_forward_core`; visual head 1.66 s, encoder losses 3.86 s, optimizer
  update 0.98 s. Inference forward is 706.75/709.15 s of policy handling.
  Core code iterates sequence steps and invokes HRL state updates. Profile
  that path before adding more samplers; these wall timers do not yet isolate
  individual CUDA kernels or synchronization. Source remains unchanged.
- **GPU-core resolution (September 15):** GitHub core commit `26827509` reduced
  G500 batch-32 manager latency from 547.50 to 6.30 ms/step. Its new CUDA
  profiler test exposed two hidden scalar reads from diagnostic slice clearing;
  local commit `48e6512f` replaces those assignments with `zero_()`. The combined
  remote suite passes 29 tests. Four-arm end-to-end aggregate throughput rose
  from 1,126 to about 19,347 frames/s under 32×8, splits 8 and two epochs.
  Very fast probes can finish before a fixed warmup window; derive fallback
  throughput only from distinct completed-batch counters over at least 20 s.
- **Mature-replay resolution (September 23):** The CA3 state-goal batch exposed
  two additional event-density-dependent synchronization paths that short
  probes missed. First, matched encoder credit read CUDA scalars once per DG
  event; vectorized interval validation and reward scatter reduced that phase
  from 4--7 s to roughly 0.02--0.04 s. Second, stored main replay checked the
  contextual selectable mask and anchor generation separately for every
  commanded row. Subphase telemetry isolated example construction at 4.86 s
  of a 5.20 s main update at 1.25M frames. A transaction-level snapshot of the
  two 64-element authority vectors reduced example construction to 0.03--0.06
  s and main replay to 0.30--0.43 s without changing eligibility semantics.
  The matched four-cell gate reached 17.75k aggregate FPS in a fully aligned
  mature 60-second window, 9.8% above the prior 16.16k reference; the sum of
  mature per-run medians was 16.11k, within 0.3% of the reference. The reusable rule is to run
  throughput gates beyond activation and replay maturity, emit subphase timing,
  and treat every Python boolean or integer conversion from a CUDA tensor in a
  per-event or per-row loop as a synchronization defect. Preserve authority by
  snapshotting small immutable vectors once per transaction; do not weaken the
  active-mask or generation checks.
- **Release-gate lesson (September 23):** Exact restore of a 4 GB checkpoint
  with 200k replay rows stored as many Python objects remained CPU-bound for
  about 24 minutes even though training throughput was healthy. Run independent
  reload certificates concurrently and start them as soon as each qualification
  cell finishes. A future checkpoint-format revision should store replay in
  columnar tensor blocks while preserving the exact-restore contract. Direct
  evaluator invocations must also pin the qualified source root in `PYTHONPATH`;
  otherwise executing `evaluation/place_fields.py` by path can import an older
  installed IntrMotiv package and reconstruct the wrong model. Evaluator workers
  need existing, isolated `TMPDIR` directories because DMLab does not create the
  configured parent itself. Release audits must also declare whether certified
  terminal-successor transport is part of the study contract: the state-goal
  follow-up intentionally rejects contextual terminal HER without raw successor
  CA3, while older controller studies retain the strict transport requirement.
- **Core device fix (September 15):** Local runtime now batches the non-probing
  topological manager and shared landmark bookkeeping on the state device,
  removing per-stream scalar reads from the active study's path. 106 focused
  tests pass; 10 CUDA tests are skipped on the desktop. Reference comparisons
  cover 192 configurations and nine edge-probing cases. See the
  [implementation, fixtures, and timing record](04_implementation/topological_manager_device_20260915.md).
  G500 source transfer was blocked by automatic approval review pending explicit
  export authorization; CUDA timing and end-to-end qualification remain open.
  Acceptance: device/oracle tests pass on G500 and a fresh isolated benchmark
  measures improvement before qualifying the next production source snapshot.
- **Lesson:** Select by completed-update throughput and full process lifecycle,
  not GPU memory alone or short-window FPS. Reuse compact resource summaries
  instead of loading checkpoints repeatedly for monitoring. Validate complete
  scientific configs, including recruitment-dependent flags and telemetry
  interval/max consistency and full-window warmup, before launch. A 100k-
  observation map window needs 800k frames at frameskip8; shorter preflights
  should use shared-panel checkpoint maps. G500 lacks `rg`; use `grep` there.

### Portable runtime bootstrap — verified; patcher cleanup proposed

- **Evidence:** G500 setup found a nonportable absolute DMLab wheel path in the
  runtime `requirements.txt`, plus a conda-only guard in the DMLab asset patcher.
  The desktop environment also reports torch/torchvision versions that are not
  an official matched pair. See the [setup record](04_implementation/g500_environment.md).
- **Impact:** Blind environment copying or requirements installation is not a
  reliable way to prepare a second GPU host.
- **Proposed improvement:** Reuse `setup.py`, the existing DMLab wheel and asset
  patcher, and a matched GPU package pair; record the verified environment and
  make the asset patcher accept an explicitly selected Python environment.
- **Acceptance criteria:** `pip check`, GPU/ResNet inference, custom DMLab
  reset/step, and focused runtime tests pass in an isolated target environment.
- **Status:** G500 environment complete after explicit source-transfer approval.
  All listed acceptance checks passed, including 68 focused tests. The existing
  patcher was reused with a command-scoped `CONDA_PREFIX`; removing its conda-only
  guard remains a proposed runtime-source cleanup.
- **Outcome:** A fresh matched CUDA environment and user-local Ubuntu SDL2 library
  worked. `ldd` isolated the only missing native dependency. Reuse the recorded
  activation helper, resolved package manifest and smoke script next time.

### Bounded progress and recovery for canonical online collection — open

- **Evidence:** On September 16, the Navigation8 screen's canonical
  `collect-spatial --require-complete --include-details` completed for all 54
  cached snapshots promptly. In contrast, its separate `collect-online
  --latest-common` process remained active without output after the initial
  connection returned; its destination directory remained empty. This repeats
  the long single-CPU collection behavior recorded in the standardized workflow
  after the September 11 DG-capacity scan.
- **Impact:** A complete spatial interim analysis can be delivered, but aligned
  TensorBoard metrics cannot be safely treated as available or repeatedly
  retried. Future batch reports waste remote I/O and leave ambiguous background
  collectors.
- **Proposed improvement:** Add bounded progress records and a resumable
  per-run cache with event-file provenance to the canonical collector, retaining
  exact latest-common semantics. Reuse the documented process backend only after
  its NEMO2 benchmark validates the progress/recovery contract.
- **Partial implementation (September 21):** Workflow 1.10.1 exports all selected
  scalar histories and source file metadata during the existing scan, and accepts
  an execution-only process-backend override. The corridor batch has 6.8 GB of
  events; the 27-run process collection completed in 10m22s with per-run
  progress and exports.
  Desktop and NEMO2 focused suites each pass 38 tests, including exact export
  contents and unchanged StudySpec settings. Plotting reuses CSVs instead of
  rescanning events. Automatic cache validation/reuse after interruption remains
  open; these exports are not yet a resumable loader cache. See the
  [canonical guide](04_implementation/standardized_study_workflow.md).
- **New evidence (September 24):** The CA3 state-goal follow-up has all twelve
  25M online spatial snapshots and ten 75M snapshots, but canonical
  `collect-online --window-low 25000000 --window-high 30000000` rejected
  `CA3FU_CTX_FIXED_DOM_H32_DDQN_HER_S99` because its discovered TensorBoard
  `train/env_steps` history ends at 5,865,472. Even a 5M--10M window fails.
  Its only event file under the
  expected `.summary/0` path was last modified on September 23, while training
  continued after checkpoint recovery. Some predictive-batch runs also have
  stale event files alongside later spatial snapshots. A checkpoint or NPZ
  horizon therefore does not certify scalar-history coverage. Before expensive
  repeated scans, inventory event-file recency and report per-run maximum
  `train/env_steps` from the same exact discovery path as the collector.
- **Additional acceptance criterion:** A preflight inventory reports each run's
  latest scalar step, file provenance, and gaps relative to requested windows;
  collection fails early with all affected run names and does not confuse
  post-recovery logging gaps with missing spatial or training checkpoints.
- **New evidence (October 7):** A direct `EventAccumulator` scan of all 40 live
  odor/CA3 runs, requesting every latest scalar tag, produced no result after
  more than two minutes and was interrupted. Scheduler and retained-checkpoint
  inventory checks completed in seconds. Avoid full event-history rescans for
  routine heartbeat health checks; use a bounded metadata inventory or the
  canonical collector when a reproducible scalar analysis is actually due.
- **Acceptance criteria:** A 18-run latest-common scan writes an observable
  per-run progress record, terminates or emits a recoverable partial state under
  a declared time bound, and a resumed collection does not reread already
  validated event histories.
- **Native-evaluation follow-up (November 27):** The original first-hit
  evaluator retains trial rows and trajectories until its final export. Long
  live evaluations therefore provide no durable complete trial blocks before
  completion and keep those traces in memory. Preserve the running original
  release; this finding does not authorize restarting it.
- **Scoped implementation/status:** The new candidate-only evaluator uses
  [complete-block journaling](hpc_runs/first_hit_control/block_journal.py).
  It writes and fsyncs each complete source/history command-by-target block,
  atomically updates its progress receipt, and releases heavy traces from the
  in-memory summary. Local fake-engine tests cover missing blocks, mutation,
  incomplete finalization and no automatic resume. This is separate from the
  still-open resumable online-collector cache above; use the
  [canonical reused-control workflow](hpc_runs/first_hit_control/ANALYSIS_PLAN.md#reusing-completed-controls).
- **Native acceptance boundary:** Partial files remain diagnostic only, never
  scientific aggregate inputs. Final output requires every declared block,
  frozen-model/source checks and a verified completed imported control; the
  reducer checks the final journal hash and complete panel again. Missing
  original blocks stay explicit, and no fresh collection, discovery or control
  rerun fills them. Native integration qualification is required before full
  use of the new release.
- **November 30 recovery:** Native job 8950237 ended with a buffer-overflow abort before final export. Sources 0–11 had certified paired results. Independent jobs for sources 13 and 14 also aborted after 93 minutes while source 12 completed on the same node. Their manifests contained no certified command outcomes. The native error message identifies an abort at engine setup; the failing C function is unknown. Short processes now use the successful sibling as a reference, reproduce the earliest required random-action discovery seeds, and publish exact-state, per-command results. Track active and interrupted work as physical cost separately from the declared logical panel. The final assembly passed signature, frozen-source, command and target-count checks. The two missing source panels required a four-seed, 2,007-decision scan. All 192 command packets were completed, and both original and stationary cohorts were verified over all 48 histories. [Completed command recovery](06_experiments/controllers/fixed_goal_first_hit_20261127/runtime/command_recovery/completed/retrieval.json) · [Failure receipts](06_experiments/controllers/fixed_goal_first_hit_20261127/runtime/original_source_recovery/diagnostic_2026-11-30T021923.json) · [Cohort assembly and retrieval](06_experiments/controllers/fixed_goal_first_hit_20261127/runtime/recovered_full_analysis/README.md)
- **Field measurement:** The interim stationary controller reached a DG winner 490 times. Only 13 of those winner events were inside one of that unit's reference half-peak activity components. Preserve first-event pose, sampled/outside and unmapped-bin counts. A continuous activity map alone cannot certify physical destination choice. [Field-specific test and attribution](06_experiments/controllers/fixed_goal_first_hit_20261127/multifield_command/README.md)
- **Memory-monitoring lesson:** The two-sample
  [native memory assessment](06_experiments/controllers/fixed_goal_first_hit_20261127/runtime/native_memory_assessment.json)
  separated Python RSS/PSS, anonymous/shared pages and cgroup file cache. Python
  RSS was approximately 1.05–1.07 GiB at the second sample, with little anonymous
  growth; the higher cgroup total in one shard mainly reflected file cache.
  Neither two samples nor observed `Lab.close()` calls prove a memory bound or
  native allocation reclamation. Inspect the enforced limit and OOM counters
  before interpreting scheduler memory totals as a growing Python heap; this
  assessment made no resource changes, cancellations or resubmissions.
- **Counter-semantics correction:** The monitor's historical
  `engine_initialization_lines` field counts `Map number:` log lines, not
  instrumented calls to `fresh()` or completed trials. The derived per-engine
  memory projection is withdrawn in the assessment; its raw measurements and
  original numbers remain preserved. Do not infer completion fractions or
  allocation-growth rates from this proxy. The new evaluator's certified
  complete-block journal supplies explicit trial progress instead.

### Slurm GPU resources must be visible in print-only artifacts — completed locally, 2026-09-22

- **Evidence:** The CA3 follow-up L40S print-only scripts omitted a GPU directive even
  though the launcher added `--gres=gpu:1` only when it later invoked `sbatch`.
- **Impact:** The saved script and ordinary print-only review could not prove that a
  GPU was requested; a submission audit checked commands and workspace paths but not
  this scheduler-side resource.
- **Improvement:** The shared launcher now exposes a conditional `GPU_DIRECTIVE`, the
  canonical NEMO2 template renders it, and CPU submission no longer emits
  `--gres=gpu:0`. A focused launcher test covers the rendered directive.
- **Status and outcome:** Nineteen focused launcher, StudySpec, and CA3 runtime tests
  pass remotely. The regenerated L40S scripts contain `#SBATCH --gres=gpu:1`, and
  jobs `8145197`–`8145200` were submitted with the same explicit CLI request.
- **Acceptance criteria:** Print-only and submitted artifacts agree on GPU count;
  CPU scripts omit GPU resources; the StudySpec submission audit passes.

### Canonical launcher submission mode must be explicit — documented, 2026-09-22

- **Evidence:** Calling `launch_nemo2.sh` without a mode generated valid scripts but
  submitted no jobs because the wrapper intentionally defaults to `--print-only`.
  The resulting audit had empty job IDs, `generated` status, and
  `submitted_complete=false`.
- **Impact:** A release operator can mistake a successful render/audit for a live
  submission, especially when the output directory is named `submitted`.
- **Improvement:** Always call the wrapper with `--submit` for the real launch and
  preserve print-only and submitted artifacts in distinct directories. Treat
  nonempty job IDs, `submitted` row status, and `submitted_complete=true` as the
  launch gate.
- **Status and outcome:** The CA3 follow-up release retained the mistaken generated
  directory as evidence, then submitted into `submitted_real`; CPU jobs
  `8147624`–`8147627` and GPU jobs `8147628`–`8147631` passed submission audit.
- **Acceptance criteria:** Future release checklists and automation prompts name the
  explicit mode and verify all three submission indicators.

For each finding, record:

- **Title and status:** proposed, in progress, blocked, or completed.
- **Evidence:** observed failure, duplication, bottleneck, or readability issue,
  with relevant file links or commands.
- **Impact:** how it affects users, future threads, reliability, or efficiency.
- **Proposed improvement:** the smallest reusable change, including existing
  modules or packages considered.
- **Acceptance criteria:** observable checks that demonstrate improvement.
- **Outcome:** changes made, verification results, and reusable lessons.

## Canonical References

- [Agent guidelines](AGENTS.md)
- [Standardized study workflow](04_implementation/standardized_study_workflow.md)
- [Reusable place-field telemetry](04_implementation/reusable_place_field_telemetry.md)

## Completed Improvements

### Keep COSYNE upload archives aligned with retained figure assets — 2026-10-16

- **Evidence:** The compact Overleaf builder still packaged superseded Figure 2 composites and the expanded builder copied 10 palette trial families after the selected Figure 1/2 pair was established. Dated ZIP backups also duplicated earlier whole-figure versions.
- **Impact:** An upload archive could silently reintroduce deleted historical figures and make the selected submission hard to identify.
- **Improvement/status:** Completed for the COSYNE draft. The [asset index](07_abstracts/cosyne_2027_submission_draft/README.md) names selected figures, evidence-bearing variants, and reusable source material; the [package builder](07_abstracts/cosyne_2027_submission_draft/build_overleaf_package.py) now includes the retained set and both ZIPs were rebuilt.
- **Acceptance:** Both package modes finish, `main.tex` references are present in each ZIP, and the removed historical composite and palette exports are absent. Future figure selection should update the index and package manifest together.
- **Reusable-asset follow-up:** The cleanup preserved 69 separate loose-canvas SVG cards and labels, 17 focused plot cards, standalone metric/goal icons, trajectory fragments, and both 40-run field-atlas scales. The [reusable asset index](07_abstracts/cosyne_2027_submission_draft/REUSABLE_ASSETS.md) now links these parts by topic with their source tables and protocol boundaries, and the root/abstract indexes expose it. Acceptance: every local asset link resolves and future figure work can locate a vector component and its provenance without opening an assembled COSYNE figure.

### Record partial training completions without changing study definitions — completed locally, 2026-10-12

- **Evidence:** COSYNE job 8335154 reached its 100M checkpoint while 14 jobs in the same fresh cohort were still running. The [catalog builder](06_experiments/cosyne_2027/build_run_index.py) previously assigned one hardcoded status to every run in that cohort.
- **Impact:** A cohort-wide status either hid verified results or marked incomplete jobs ready for analysis. Repeated manual CSV edits would be overwritten by the canonical builder.
- **Improvement/status:** The builder now reads a small [verified outcome record](06_experiments/cosyne_2027/verified_production_outcomes.tsv) keyed by submitted job ID, validates exit zero and a checkpoint frame at or beyond 100M, and retains StudySpec and manifest as the sources of run identity and factors. Individual completions can be added without changing study definitions.
- **Acceptance:** Rebuilding the catalog marks only recorded completed jobs `verified_100m`, leaves other incremental jobs pending, rejects duplicate, sub-100M, or wrong-run checkpoint records, and reproduces the same catalog on a second run.

### Native landmark manifest and review renderer — completed locally, 2026-09-23

- **Evidence:** Python-only geometry tests did not detect that the environment
  factory passed a corridor-only wall-removal setting to the landmark Lua level,
  or that the shared observation wrapper accessed an absent cue hash for v1
  maps. The real DMLab constructor and the six-command training-parser pass
  exposed both immediately.
- **Impact:** Without native and parser gates, a valid StudySpec could fail before
  its first episode, and a backward-compatible reader could still break the
  established corridor runtime.
- **Improvement:** Workflow 1.12 adds a native cue-manifest verifier, v1/v2
  wrapper tests, an opt-in rich/none DMLab test, exact parser coverage for every
  qualification row, entity-derived spatial dimensions and bounds, and a
  review-only renderer for all cue approaches.
- **Acceptance criteria and outcome:** Local tests verify identical geometry and
  starts, zero reward, exact timeout, privileged-field stripping, deterministic
  20-site manifests, dynamic 9-by-9 snapshots, and all six parsed commands.
  Twenty native views from the literal 11-by-11 map were rendered and inspected.
  NEMO2 suites and the submitted six-row audit pass; qualification jobs
  `8175373`–`8175378` are active in the dedicated easy-landmark workspace. See
  the [implementation record](06_experiments/environments_transfer/easy_landmark_maze_implementation_20260923.md).
- **Reusable lesson:** For new native environments, instantiate the engine and
  parse the rendered StudySpec commands before treating declarative validation
  as sufficient. Search validators and plotting code for inherited grid sizes;
  archive-derived bounds are part of the runtime contract, not merely plotting
  metadata. A software-renderer cold reset can also differ while textures warm;
  compare two stabilized resets when testing level determinism. Keep
  visual-review spawning in a separate level so production geometry and reset
  behavior cannot be changed by review tooling.

### Optional scientific dependency leaked into deployment — completed, 2026-09-23

- **Evidence:** The NEMO2 SFgit environment passed map construction but failed
  cue-aware analysis because `scipy.optimize.linear_sum_assignment` was not
  installed. Cue sites themselves were already fixed and archive-bound; only
  the post-training cue-to-DG-peak assignment depended on SciPy.
- **Impact:** Qualification could train successfully and then fail while
  producing required cue metrics.
- **Improvement:** Geometry v2 now contains a deterministic rectangular
  Hungarian assignment implementation with no optional runtime dependency.
- **Acceptance criteria and outcome:** Its total cost matches SciPy across 700
  randomized matrices spanning both rectangular orientations. All 53 canonical
  tests pass locally and on NEMO2, whose environment does not provide SciPy.
- **Reusable lesson:** Required artifact metrics must be exercised in the exact
  deployment environment; keep small foundational algorithms dependency-free
  when the training environment intentionally has a narrow package set.

### Explicit depth preprocessing contract — completed locally, 2026-09-14

- **Evidence:** `sample_factory/utils/normalize.py` applies fixed observation
  scaling even with `normalize_input=False`. The initial hard-coded inverse
  transform missed this and also changed historical configuration behavior.
- **Impact:** Depth units and old-policy inputs could change silently.
- **Improvement:** Shared `DepthEncoder` now defaults to legacy pass-through,
  with a single inverse switch and fixed gain; inverse mode restores fixed scaling
  and rejects running normalization of depth. See the
  [architecture reference](04_implementation/current_hrl_architecture_summary.md#optional-inverse-depth-response-local-runtime-2026-09-14)
  for parameters and usage.
- **Acceptance criteria and outcome:** 17 focused tests passed, covering old
  configs, exact legacy sampling, unchanged checkpoint state, CLI toggles,
  fixed preprocessing, saved mode/gain compatibility, explicit-switch precedence,
  invalid saved gains, normalization rejection, and norms.
  The original opt-in implementation was merged to GitHub `master` on
  September 26; the later default change is described below.
- **September 26 default audit:** [Master revision `24280570`](https://github.com/xiaoxionglin/SF_hipposlam/commit/24280570880a4e33143b2d1c6901e625d2f262c3) makes the new-run IntrMotiv parser select
  inverse depth when depth is enabled. Saved configurations retain their old
  response, including those without the inverse switch, and explicit CLI
  overrides remain available. The conditional depth sensor itself still
  defaults off. See the [cross-run audit](04_implementation/global_defaults_audit_20260926.md).
- **Reusable lesson:** Trace the full preprocessing path before changing an
  observation transform; test with the real normalizer. Reference-distance
  scaling is a heuristic until actual feature norms are measured. Search source
  file types first to avoid large saved experiment artifacts, and reuse the
  shared encoder rather than duplicating transforms across consumers. Expose
  only the experimental choice needed for new runs; keep arbitrary scaling
  constants fixed and migration support confined to saved-config loading.
- **Authoritative check:** Run
  `python -m pytest -q -p no:cacheprovider sf_working_directories/IntrMotiv/tests/test_depth_encoder.py`
  from the runtime checkout using the `SF_git` Python environment.
# Direct queue replacement must stop child process groups

- **Evidence:** Interrupting the DG throughput/search supervisor left four already
  launched 10M production trainers orphaned under PID 1. They retained roughly the
  full four-run memory footprint and held available RAM near 62 GiB, so the new
  direct queue correctly refused admission at its 72 GiB threshold. The same failure
  mode recurred in the CA3 state-goal timing-profile batch: a crashed supervisor left
  35 trainer and worker processes under PID 1, including an 11 GiB learner. Selecting
  processes by their exact pinned source working directory stopped all 35 cleanly
  with SIGTERM and released about 4.4 GiB of swap without touching production.
- **Impact:** Replacing an active preflight-to-production workflow can appear complete
  while its owned Sample Factory runs continue consuming workstation resources.
- **Proposed improvement:** Persist every launched child PID and creation time at the
  transition-supervisor level and install SIGINT/SIGTERM handlers that forward the
  signal to each verified child process group before exiting.
- **Status:** Open and recurring. The affected process groups were verified by exact
  pinned source working directory and stopped manually; cleanup manifests were saved
  with the active batch artifacts. Supervisor-level child-process cleanup is still
  required.
- **Acceptance criteria:** Interrupting a transition supervisor leaves no matching
  trainer, environment worker, or W&B child alive, while unrelated user processes
  remain untouched; an integration test covers the signal path.

# Direct queues should continue after isolated run failures

- **Evidence:** One 100M DG run hit a transient 99.90%-invalid PPO batch at 1.02M
  frames. The original queue left the other three runs healthy but marked all eight
  pending cells `blocked_by_failure`, wasting an available slot.
- **Impact:** A single seed-specific failure can stall an otherwise independent
  workstation study for hours.
- **Improvement:** The direct queue now records the failed cell, keeps healthy runs,
  and continues admitting pending cells. It raises after the queue drains so the
  failure remains visible. Admission reserves 55 GiB of host RAM per 32x16 run,
  derived from the completed G500 sweep, rather than the old 8 GiB estimate.
- **Status:** Implemented locally with focused queue tests; the recovery runtime is
  isolated from the source used by active runs.
- **Acceptance criteria:** A synthetic failed run is followed by a completed run;
  the final queue still reports failure, and four-run admission retains at least
  64 GiB of measured host headroom.

# Diagnose stalled Sample Factory learner progress in short NEMO2 qualifications

- **Recurring evidence, 10 October 2026:** Corrected-core encoder-wave job
  8322468 raised `Learner update invariant violated: fewer than two valid
  decisions reached PPO` near 0.5M frames. Workers stopped within 30 minutes,
  but Slurm still showed `RUNNING` and held 40 CPUs for about 16 hours; the
  verified failed allocation was cancelled. First-wave C15 job 8317714 had
  the same learner invariant and required manual cancellation. This adds an
  exception-aware shutdown requirement to the progress-watchdog proposal:
  a fatal learner exception must terminate the Slurm job promptly, and the
  health check must compare learner frames with wall time instead of trusting
  `RUNNING` or exit code alone.
- **Correctness root cause and isolated repair:** The generation barrier checked
  the full PPO batch for at least 2,048 fresh decisions, while C15 used two
  fixed, unshuffled minibatches. Fresh decisions could occupy only the first
  minibatch, leaving the second with fewer than two valid decisions and causing
  the loss invariant to abort. The [C15 recovery record](06_experiments/reward_credit/corrected_core_c15_failed_run_recovery_20261010.md)
  pins a minimal per-minibatch skip in an isolated source copy. Twenty-two
  focused tests passed on NEMO2. Two compute-node qualifications completed at
  2,064,384 frames with finite losses and exact final-checkpoint reload, and
  fresh 100M replacement jobs 8324628 and 8324629 were released without
  scientific argument changes. The 11 October COSYNE C15 constant-credit
  jobs 8327183 and 8327184 repeated the same invariant at 491,520 and 819,200
  learner frames. Both stayed `RUNNING` for about 19 hours after the learner
  died; they were canceled. A fresh isolated source received the same patch and
  passed 61 learner, push–pull, and StudySpec tests. Separately named
  replacements 8329014 and 8329015 were submitted after scientific-argument
  parity and manifest audits. See the [COSYNE recovery record](06_experiments/reward_credit/cosyne27_staged_push_pull_submission_20261010.md#completion-and-c15-recovery).
  Longer-run stability and the downstream scientific results remain to be
  checked at their declared milestones.
- **Evidence:** Odor/CA3 qualification jobs 8288060–8288063 all entered `RUNNING`
  and produced finite learner scalars. Their training-frame counters then stopped
  at 155,648, 155,648, 49,152, and 81,920 while Slurm still reported them running
  and actor sample counts continued to increase. The repeated observation spans
  four independent nodes. See the [odor/CA3 study record](06_experiments/ca3_goals/odor_goal_quality_40_run_plan_20261006.md).
- **Impact:** A `RUNNING` state and finite early metrics cannot qualify a training
  cell or justify admitting production runs if the learner has stopped advancing.
- **Root cause/status:** A local full-learner reproduction stopped at 28,672 frames
  with `mat1 and mat2 shapes cannot be multiplied (1x3843 and 3847x16)` in
  `_apply_dg_recruitment`: its endpoint telemetry called the old visual-only
  projection input after odor widened DG by four channels. The runtime now uses
  the same DG input builder in forward and recruitment telemetry, with a focused
  width/gain test. A corrected local ON/HEBB4 full-learner run completed at
  135,168 frames with exit code zero. Four remote qualifications used the old
  source and must be replaced after corrected-source NEMO2 tests pass.
  NEMO2 access resumed after the user's manual login. The four superseded jobs
  were cancelled, and corrected jobs 8290652–8290655 each finished with exit
  code zero beyond their 524,288-frame target. The corrected source passed 57
  focused remote tests; an early four-cell production gate then passed before
  all 40 declared cells were submitted. A reusable progress watchdog remains
  proposed because Slurm `RUNNING` alone did not reveal the earlier stall.
- **Acceptance criteria:** A short qualification either reaches its declared frame
  target or exits with an actionable phase and exception. A focused regression test
  reproduces any confirmed runtime defect without relying on wall-clock timing.

# Preserve behavior-time events and candidate evidence in learner-only modules

- **Evidence:** Review of the first odor/CA3 40-cell launch found that its CA3
  event filter paired a DG event with the acceptance flag one action late, and
  that candidate-subset normalization changed C15's frontier scores. Actor-side
  random draws could not be reproduced from a stored state, and command counts
  did not reveal which candidate sets the manager had seen. The first 40 jobs
  were cancelled from their audited manifest. See the [replacement study
  record](06_experiments/ca3_goals/odor_goal_quality_40_run_v2_20261007.md).
- **Impact:** A quality row could absorb an event from a rejected transition;
  differences attributed to candidate count could include a score-scale change;
  and saved results could not diagnose candidate exposure or replay a fixed
  candidate choice exactly.
- **Improvement/status:** The v2 runtime shifts the accepted mask to the action
  preceding the observed event, uses the unchanged global C15 score followed by
  a candidate mask, keys candidate and odor draws independently of process RNG
  state, and records the behavior-time candidate set in actor outputs. Focused
  tests passed locally and in the synchronized NEMO2 source (63 each). Four
  short NEMO2 qualifications reached 540,672 frames with exit code zero and
  finite scalars. Live DMLab episode state is still outside the checkpoint
  contract, so process restart does not promise an identical future trajectory.
  The accepted-only CA3 rule also excludes an event at the first observation
  of a rollout: its acceptance flag is stored with the preceding rollout.
  Action identity is unnecessary for this Hebbian update; the missing item is
  only the cross-rollout validity link. The current 40-run batch keeps this
  documented rule unchanged.
- **Acceptance criteria:** A fixed stored rollout gives identical CA3 buffers
  and candidate sets after restoration; rejection of the preceding action
  excludes its event; ALL uses C15's original score scale; and a full Slurm
  qualification records finite, nonempty candidate diagnostics in both odor
  and selection arms.

# Exclude online-spatial artifacts from exact study run discovery

- **Evidence:** At the corrected odor/CA3 study's 5M/10M/25M milestone, the
  canonical `discover_run_directories` reported two matches for every declared
  run. Sample Factory stored `RUN_/00_RUN` beside
  `RUN_/analysis/online_spatial/unbatched/RUN`; the latter has no training
  config or checkpoint and exists only as an online-spatial artifact.
- **Impact:** `render-telemetry` could not discover retained checkpoints after
  online snapshots began, despite all ten seed-99 cells having valid milestone
  files. Evaluation would stall or require a handwritten run list.
- **Improvement/status:** Workflow 1.14.1 skips folders below `analysis/` during
  exact run discovery and retains duplicate detection for actual run payloads.
  A focused regression test reproduces the collision. All 38 canonical tests
  passed locally and in the synchronized NEMO2 source; the StudySpec SHA-256
  and production training commands remain unchanged. The seed-99 partial
  manifest then rendered 30 declared 5M/10M/25M rows and passed evaluator
  print-only review.
- **Acceptance criteria:** Online-spatial artifact folders sharing a run name
  do not count as a second run; genuine duplicate run payloads still fail;
  `render-telemetry` and milestone-specific adapters resolve the exact
  workspace checkpoints without changing the study fingerprint. See the
  [canonical workflow](04_implementation/standardized_study_workflow.md) and
  [launch record](06_experiments/ca3_goals/odor_goal_quality_40_run_v2_20261007.md).

### COSYNE evidence plots need a final-size rendering path — 2026-10-11

- **Evidence:** The source analysis set contains 45 SVG candidate plots across
  online, frozen-policy, and common-panel results; most were rendered as
  roughly 7–9-inch analysis figures. Scaling them into a two-page letter
  abstract made source labels and factor cells hard to read. A first direct
  1.9-inch redraw clipped long axis labels and the three-line endpoint key.
- **Impact:** Evidence could be numerically complete yet visually unusable at
  the submission size. Organizing by data source also made the narrative order
  hard to review against the abstract bullets.
- **Improvement/status:** A cached-CSV-only [compact renderer](06_experiments/cosyne_2027/render_compact_figures.py)
  now generates final-size Arial 10-point plots with short in-panel
  titles, direct line labels, paired-seed dots, and factorized arms. The
  [question index](06_experiments/cosyne_2027/README.md#scientific-questions-in-outline-order)
  links them in outline order; source-analysis reports remain available.
  The [figure standard](06_experiments/cosyne_2027/FIGURE_STANDARD.md) records
  a 1.5 × 1.8-inch behavior-dot panel and up to 1.9-inch denser panels. The
  renderer records source hashes, font path, and physical sizes in its manifest.
  A control/experimental candidate now derives absolute decoder-1 values from
  the pinned probe tables and checks that their paired differences reproduce
  the archived difference table. This is a local study adapter because the
  standardized study and telemetry contracts already supply the underlying
  analysis tables. The [palette](06_experiments/cosyne_2027/COLOR_PALETTE.md)
  separates architecture, mechanism, landmark, and condition roles; the
  absolute candidate now uses gray open-square controls instead of C05 orange.
  An embedded SVG preview in the palette note avoids inline-HTML swatches,
  which Obsidian Live Preview may show as source rather than color. A subsequent
  color-role audit found C01 blue reused for pull and own-policy behavior, and
  C15 green close to CA3/landmark teal. The palette now reserves the three
  architecture hues for architecture comparisons; compact condition and worker
  plots use neutral markers, while the schematic push/pull recolor is pending.
  The [Figure 1/2 palette previews](07_abstracts/cosyne_2027_submission_draft/figure_palette_candidates/README.md)
  now compare the author-edited 7.5-inch figures with two colored alternatives
  and the standard's neutral solid-push/dashed-pull encoding. Exact source
  hashes and color substitutions are recorded, and the plotted data stay fixed.
  This makes the overlap visible at print size; promotion is pending the
  author's choice. Acceptance: apply the chosen role mapping in canonical
  figure sources and dependent icons, then inspect the final PDF and captions
  for consistent unit, architecture, and mechanism identities.
  - **14 October DG identity refinement:** The author favored the neutral-NG
    option but found its ochre and teal DG identities too close to UG and FG.
    Two hash-recorded vector variants now assign violet and rose to the DG
    identities emphasized by overlap and reliability; the second uses muted
    taupe and cyan for the remaining two. Review the full-size A2/A3 previews
    before promoting one mapping. The exact-replacement renderer retains the
    original layout and numeric data, and the expanded Overleaf package carries
    both options.
  - **14 October opposing-hue follow-up:** The author instead prioritized
    opposing DG identity hues and a strong push/pull distinction. Three more
    hash-recorded palettes compare RGB DG with magenta/teal or orange/violet
    mechanism pairs against CMY DG with the previous red/blue mechanisms.
    Direct two-page vector PDFs let the figures be reviewed without rebuilding
    the Overleaf ZIP. Re-exporting all palette variants had changed unchanged
    Inkscape PDF bytes, so the renderer now skips export when its SVG and PDF/PNG
    outputs already exist. A second render left the review-PDF SHA-256 hashes
    unchanged; the preexisting individual PDFs were restored to their original
    bytes. All five review PDFs have two pages; the figures remain 540 pt wide,
    with page heights of 136.8 and 231 pt.
  - **15 October role-priority correction:** D–F kept UG orange and FG green,
    although architecture-group contrast was less important than push/pull and
    DG identity contrast. The first G–I trial made NG/UG/FG too neutral; the
    revision retains slate NG and gives UG/FG secondary but distinct hues
    chosen around each option's push/pull and DG identities. The exact-color
    renderer and hash manifest produce direct, two-page PDF comparisons from
    unchanged figure sources. Before promoting a candidate, inspect the
    full-size figures and verify that all three group colors changed in both
    sources; a palette key alone does not prove that the actual panels changed.
  The submission-specific [grouped renderer](07_abstracts/cosyne_2027_submission_draft/render_submission_panels.py)
  now places cached seed-level contrasts into one final-width figure with
  9–10-point Arial text. It uses hash-verified lightweight peak coordinates for
  the largest baseline peak-area example (seed 8) and shows all five paired
  seeds alongside it. Its provenance manifest records the selected example,
  source hashes, physical sizes, and resolved font. Raw evaluator arrays remain
  in the NEMO2 workspace, outside the draft and Overleaf ZIP.
- **Acceptance:** The six compact PNGs have their declared physical sizes,
  verified scalable Arial, no clipped labels at 100% size, unchanged source
  CSV hashes, and one-to-one claim/source links in the question reports. The
  paired absolute values subtract to the archived seed differences.
  The grouped submission figure also compiles at 7.5 inches, keeps each
  plotted contrast legible at final page size, and labels the selected example
  as the largest observed pair.
  A later submission review found the composite had regressed to
  difference-only axes and oversized dot panels. The renderer now uses
  connected absolute control-versus-condition values in smaller panels,
  validated against the archived paired differences. The figure standard
  records that specific submission requirement to prevent another regression.
  A 12 October claim audit found that the submission's baseline-only decoder
  panel concealed available C05 and C15 pairs, while its pull panel omitted
  online DG information and the separate longer-PPO-credit comparison. The
  grouped renderer now plots every available fixed-worker decoder pair and
  distinguishes target-hit weighting from the joint discount/GAE intervention;
  the caption identifies shared replay, online summaries, and independent
  policy-driven frozen paths. For future claim additions, inventory the
  factor table and its evaluation protocol before choosing a representative
  panel; accept a composite only when every plotted comparison has a matched
  source row, an explicit control, and a stated sampling basis.
  A caption review found that `C05-T/C` ambiguously named a fixed worker
  setting in the push plots and a fixed encoder setting in the pull plots.
  The renderer and caption now use `C05-wT/wC` and `C05-eT/eC` respectively,
  while preserving the canonical `decoder_1` data key behind the displayed
  readout MLP layer 1 label. Future composites should audit factor suffixes
  across panels, then inspect the compiled PDF for heading collisions and
  caption pagination before packaging the Overleaf source.
  A subsequent [Figure 2 candidate gallery](07_abstracts/cosyne_2027_submission_draft/figure2_candidates/README.md)
  separates exploratory layouts from the compact submission package. Its
  renderer reuses the canonical panel source paths, checks paired arithmetic,
  and fails when axis limits would hide an observation. The first pass caught
  C15 detector-hit rates above 15 per 1,000 decisions that a prescribed-goal
  axis ending below 1 would have clipped; the comparison now uses a labeled
  log axis. For future figure trials, keep source-hashed candidate exports
  outside the upload ZIP and include a plot-range assertion before visual QA.
  A compact follow-up kept the 7.5-by-4.48-inch submission footprint while
  switching paired values to vertical axes and adding a paired-difference
  box-plot trial. The same renderer now emits both variants from the verified
  seed tables, with every seed overlaid on the box summaries; this matters
  because several groups contain only three or five pairs. At realistic
  1,000-pixel display width, a long box-plot key collided with the panel A
  heading and was removed. For future compact trials, inspect the rasterized
  figure at its actual reading size in addition to checking source dimensions,
  and put detailed mark definitions in the caption when a key costs panel space.
  During delivery, `origin/main` supplied two additional verified C15 pairs
  to the DG and downstream tables. Merging before the final render changed the
  C15 readout estimate from three pairs (two positive) to five pairs (four
  positive), so future figure updates should fetch and inspect source-table
  changes before freezing figure counts and captions.
  A further compact revision switched the submitted panels to paired-difference
  boxes with $\Delta$ printed on every vertical result axis. Compressing the
  narrow plots created room for an archived trajectory and two individual DG
  response maps. Those images belong to a separate C01 model, so the panel
  and caption explicitly distinguish the qualitative probe from the current
  common-replay intervention. The renderer hashes the original SVGs, crops
  only their visual tiles, and darkens the trajectory stroke for small-size
  viewing; rerendering at 1,000-pixel width is the acceptance check.
  The [loose Figure 2 canvas](07_abstracts/cosyne_2027_submission_draft/figure2_candidates/07_loose_canvas/README.md)
  now exports those candidate-06 panels as separately movable SVG/PDF/PNG
  assets, with every box retaining the smallest original 0.68-by-0.774-inch
  data axes. It adds a raw paired-value check for every box, the selected peak-location
  example, and 16 archived candidate metrics omitted for space. Its first
  contact sheet exposed titles and provenance notes extending into adjacent
  slots despite correctly sized plot axes. Wrapping titles on each card,
  moving protocol details to the index, and spacing the neutral inventory
  board fixed that without resizing the axes. The reusable acceptance check
  is to validate all paired arithmetic and source hashes, inspect individual
  assets at native size, scan the contact sheet for collisions, and keep the
  assembled inventory explicitly separate from the submitted figure.
  The 13 October layout follow-up split all raw-pair and peak-location
  scatter components onto a second canvas, leaving boxes, the online course,
  and archived maps together. Both boards now group assets by the tested
  intervention rather than only panel letter. For the push-ablation inventory,
  display source groups C01, C05-wT, and C15 while retaining the archived
  C05-wC source and candidate-06 comparison. The final display names are NG
  (no goal), UG (uniform goal), and FG (frontier goal), respectively; preserve
  the original IDs in data keys and filenames. The renderer records the label
  mapping, board membership, and display groups in the manifest. When changing a display
  selection, regenerate both boards and check that each plotted group has the
  expected paired-seed count, all scatter assets have moved, labels remain
  legible at native card size, and no source-table arm is silently discarded.
  The next main-canvas revision requested a larger fixed plot footprint while
  leaving scatter assets untouched. A `--main-only` render mode now checks
  source hashes before updating the 26 box components and main board; this
  avoids rewriting the companion scatter exports during iterative layout.
  Verify the actual rendered axes-label bounds, layer order, and file hashes
  before committing a size change, since the data-axes rectangle alone does
  not include tick and axis labels.
  The high-policy-credit worker comparison began as a verified 7.5-by-2.5-inch
  composite. Its full-width slot violated the canvas's equal-size plot standard.
  Replot its four source-hashed paired-difference metrics as independent cards,
  each with a measured 1.2-by-1.0-inch plot region including axis labels. Keep
  the hit-rate axis shared and the two graph-edge scales explicit. The original
  nested SVG viewports and full-card white patches also made editor selection
  bounds appear away from visible marks. Compose both boards as direct peer
  SVG groups without those patches, then query group bounds in Inkscape and
  inspect exported board previews. Retain the distinct high-credit protocol in
  the canvas index; the difference-only source does not support raw-arm scatters.
  A further editor check found that root-level groups alone were not convenient
  to select in the user's workflow. The renderer now puts each complete plot
  directly under one explicit Inkscape layer, strips the redundant Matplotlib
  figure wrapper, and exports fresh `*_editable.svg` filenames to avoid stale
  imported image objects. Verify the saved hierarchy as well as queried bounds;
  when composing another document, open the editable SVG and copy its plot
  objects rather than placing the whole board as an external image.
  A subsequent focused Figure 2 canvas exposed a stale FG online-hit summary:
  the archived conditional-hit CSV still had only two encoder pairs, although
  terminal manifests and six further completed run histories supported all
  five paired seeds. The narrow recovery read the six existing 90–100M
  TensorBoard histories with the established scalar tags, archived summed
  numerator/denominator counts with run paths and event-file metadata, and
  rebuilt the focused canvas with five FG pairs. This was a retrieval gap,
  not missing training. For future figure updates, compare each panel's seed
  keys against the latest terminal manifest before treating an archived
  analysis table as complete; refresh only missing summaries through the
  canonical collector or a small source-compatible adapter. Acceptance:
  every displayed box has declared seed keys and sample count, all added
  counts have finite aligned histories and a positive denominator, and the
  source-hashed figure regenerates without access to bulk event files.
  The [Figure 1 candidate gallery](07_abstracts/cosyne_2027_submission_draft/figure1_candidates/README.md)
  then tested the original architecture art at a larger 5.8-inch width beside
  a narrow spatial-information plot and four tiny archived response maps.
  Enlarging all small source-SVG fonts to 10 pt caused labels to collide with
  the existing modules. Candidate 3 instead masks only the original word-label
  regions and redraws the same names at 10 pt, keeping the source modules and
  arrows. The original small mathematical and matrix symbols remain. The
  1,000-pixel PDF preview caught a clipped B heading and overlapping map
  labels before delivery. Acceptance for a future strict-font variant is that
  the remaining embedded symbols are handled without module overlap or
  clipping, while the original architecture elements and submitted figure
  remain intact.
  A five-option DG example gallery exposed another layout trap: the earlier
  per-unit-scale SVGs have run-dependent canvas bounds. Fixed pixel crops
  included axis ticks or lost edge bins. The [gallery renderer](07_abstracts/cosyne_2027_submission_draft/figure1_candidates/render_place_field_options.py)
  now derives the four map bounds from each SVG's own axes patches and validates
  the square crops. Future candidate galleries should combine unit-level SI,
  mono score, activity fraction, and probe occupancy, then inspect full-size
  fields before treating a strict mono score as a compelling visual example.
  The later eight-unit-per-architecture [selection sheets](07_abstracts/cosyne_2027_submission_draft/figure1_candidates/place_field_options/eight_per_architecture/README.md)
  showed that high spatial score and high mono score still leave edge-weighted
  or multimodal maps. The reusable shortcut is to inspect the complete saved
  16-unit atlas first, exclude visually diffuse examples, then render choices
  with score, active fraction, run identity, and visited-bin count. Acceptance
  for any final example is an author-selected map whose visible footprint and
  provenance are accurately described in the caption; a request for eight
  choices does not imply that eight clean compact fields exist in every run.
  Stable selection IDs on both the sheets and CSV prevent ambiguous references
  when a DG number appears in more than one condition. A separate
  [unfiltered atlas index](07_abstracts/cosyne_2027_submission_draft/figure1_candidates/full_place_field_atlases.md)
  now links all 40 terminal 16-unit source PNGs, since a shortlist can
  otherwise be mistaken for the full available visual dataset. The canonical
  local checkpoint table supplied all condition/seed keys; 38 atlas paths
  matched its study folders, while the two C15 recovery PNGs were nested one
  level deeper under `field/summary`. Source hashes and that exception are in
  the gallery manifest. Future copies should derive identities from the
  checkpoint table and validate all 40 files before inviting visual selection.
  The original atlas renderer scales each run's 16 maps by their pooled 98th
  percentile and clips larger values. This can hide weak but structured units.
  A separate [per-unit min–max atlas set](07_abstracts/cosyne_2027_submission_draft/figure1_candidates/full_place_field_atlases.md)
  now uses the archived numerical NPZs, preserving occupancy and orientation;
  a reconstructed original tile matched its source PNG pixel for pixel.
  Printing each unit's raw range and active fraction beside the normalized map
  prevents a rare spike or low-amplitude unit from looking quantitatively
  comparable to a stronger map. For future visual selection, inspect both
  scales and the full metrics table; regenerate from NPZs rather than
  recoloring a clipped PNG. Acceptance is 40 paired atlases, 640 scale rows,
  verified source hashes, and no atlas omitted by the index generator.
  A later Figure 1 orientation audit found a presentation mismatch: the atlas
  raster puts increasing world $y$ downward, while the maze plan and Figure 2
  trajectories put it upward. Across all 40 atlases, vertically flipping the
  occupancy mask improved alignment with the maze wall pattern; the selected
  C15 seed-123 correlation rose from -0.04 to 0.42. The three Figure 1 fields
  are now vertically flipped at composition, leaving numerical maps and
  trajectories unchanged. Future figure composers should declare the world
  coordinate direction and compare occupancy against a known maze image before
  embedding fields. Acceptance is matching field, trajectory, and maze
  orientation in the rendered PDF.
  An author-supplied Figure 2 SVG crop clipped the tops of two vertical axis
  labels. A separate layout trial extends its viewBox upward instead of
  rescaling the plots, and embeds three exact crops from the indexed C15
  temporal seed-123 atlas. The original checkpoint atlas and indexed copy are
  byte-identical. For later manual SVG layouts, preserve editable plot groups,
  verify map identity and scale convention against the atlas index, then inspect
  the exported PDF at its intended width. Acceptance is no clipped text, a
  caption distinguishing qualitative own-policy maps from paired replay data,
  and explicit placeholder labels for any proposed metric illustrations.
  The Figure 1 v3 right-side candidate exposed a related selection constraint:
  C15 temporal seed 123 has two strict monofield units, but their maxima are
  only one grid cell apart. To show distinct peak locations without implying
  all examples are strict monofields, the candidate uses DG 4, 1, and 11 and
  records each unit's score, strict status, and maximum-response cell in its
  [manifest](07_abstracts/cosyne_2027_submission_draft/figure1_candidates/04_architecture_v3_dg_reward_fields_manifest.json).
  The renderer checks those cells against the indexed per-unit min–max atlas.
  Future field selections should balance the unit metrics with spatial spread
  of maxima and state that tradeoff in the caption. The final right-side
  composition keeps the v3 artwork at 5.41 × 1.90 inches inside a 7.5-inch
  figure by narrowing both course axes and moving per-field DG labels into
  the caption; PDF export at 540 × 136.8 points verifies that width. The v3
  top-left title leaves too little room for a panel letter. A later candidate
  inlined the original SVG elements, shifted only that title to place A on the
  heading line, and kept the source file unchanged. Its PDF preserves native
  paths and text alongside the original embedded scene and maze images. For
  further layout changes, import source SVG elements instead of rasterizing
  the architecture; verify unique IDs and render the complete composition,
  since transparent CA3 circles appear lighter over the page background.
  The reward curves in that compact right column span different raw scales.
  A separate [relative-reward variant](07_abstracts/cosyne_2027_submission_draft/figure1_candidates/05_architecture_v3_relative_reward_README.md)
  divides each condition's plotted five-seed mean and SEM by the arithmetic
  mean of its own 99 training-point means, recording the factors in the
  manifest. This makes the time courses inspectable on one axis without an
  absolute-scale comparison. The archived seed curves reproduce the stored
  mean and SEM, allowing a 1.5-million-frame Gaussian display smoothing to
  be applied per seed before recomputing the bands, rather than smoothing an
  already-aggregated SEM. Future reuse should label the denominator, the
  one-fold reference, and the descriptive treatment of its uncertainty.
  The next page-width trial placed three same-run maps in the first row's
  unused right margin, moved the push/pull rows closer, and spread the four
  result groups in each row without resizing them. This reduced the figure
  from 4.49 to 2.92 inches high at the draft's 7.5-inch text width. For later
  compact layouts, measure group bounds first, move complete SVG groups, and
  leave non-data icon proposals on a separate taller trial. Check the outermost
  headings and bottom tick labels after export; both clipped on the first pass.
  A later [NG/UG/FG icon gallery](07_abstracts/cosyne_2027_submission_draft/figure1_candidates/goal_policy_icon_options/README.md)
  reused the existing DG palette and vector export helper. Its 53-mm strips
  show that goal selection and pull eligibility need separate visual cues:
  FG changes the selector while retaining UG's goal-matching pull rule.
  Editable SVG groups and a width-matched preview keep the candidates easy
  to inspect without altering the selected figure. Reuse this pattern when
  placing an icon; acceptance is that FG never appears to make all frontier
  events eligible for pull and that the icon remains legible at final width.
  The [simpler selector trials](07_abstracts/cosyne_2027_submission_draft/figure1_candidates/goal_policy_icon_options/simple/README.md)
  made the shared mechanism clearer by showing one selected goal feeding
  both the policy and a destination gate for $\Delta_{i\to j}$, while moving
  NG/UG/FG mode descriptions out of the 53-mm icon. The first render's mode
  text and gate label collided; a width-matched preview exposed this before
  delivery. For reuse, keep condition definitions in the caption when the
  compact diagram shows the goal-conditioned circuit. Acceptance: the $j=g$
  test and NG's open gate are both stated, and the icon has no clipped text.
  The next layout check against the original [architecture v3 artwork](07_abstracts/cosyne_2027_submission_draft/architecture_v3.svg)
  revealed that a straight pull-output arrow loses its readout-over-event
  arrangement. Two elbow variants restore the blue upward return from a
  teal-framed $\Delta_{i\to j}$ toward the blue policy wedge, while keeping
  the goal selector connected to both. One uses the original colored event
  cue. Acceptance: both the SVG and a 53-mm render retain that arrow shape,
  the architecture frame styles, and a legible $j=g$ gate.
  A later review showed that placing $j=g$ directly on the blue return path
  made the comparison look like the path's source. The [side-gate trials](07_abstracts/cosyne_2027_submission_draft/figure1_candidates/goal_policy_icon_options/simple/gate_comparison.png)
  keep one blue $\Delta\to\pi$ path and use a separate comparator feeding a
  small multiplication node; the two-input version also draws $j$ from the
  event. Acceptance: at 53 mm, the path remains easy to trace, the comparator
  is visibly a modulation, and the caption explains NG's always-open mask.
  The [7.5-inch integrated trial](07_abstracts/cosyne_2027_submission_draft/figure1_candidates/06_architecture_v3_goal_gate_header_README.md)
  reuses that vector side gate and the existing course renderer, with both
  curves in B and three fields in C. The NG/UG/FG key fits vertically to the
  right of the icon. Its first render exposed an overlap
  between the vertical reward label and a shared x-axis label. Separate short
  x-axis labels and a lower reward-label anchor cleared the collision without
  shrinking the architecture or field tiles. For similar compact figures,
  inspect the final-width PDF after SVG composition; acceptance is distinct
  legend, icon, axes, and field maps with no clipped or touching labels.
  The later terminology pass replaced the architecture's three path-based
  delta glyphs with editable TS text and changed Readout to Policy only in
  this candidate; the icon likewise displays TS and Pol. The first TS render
  touched the adjacent event circles, so its text anchors moved left while
  the shorter Policy heading was recentered over its wedge. Keep these
  substitutions scoped to the selected layout and verify the exported PDF
  rather than regenerating earlier candidates with altered labels.
  The author then edited the 06 SVG directly. That SVG is now the canonical
  base; the PDF and PNG should be exported from it, and the renderer refuses
  to overwrite an existing goal-gate SVG. Generated alternatives require a
  new output stem. Acceptance: SVG checksum remains fixed during exports,
  PDF and PNG reflect the edited layout, and future generator runs cannot
  silently replace the author's changes.

### COSYNE Overleaf package omitted figure choices — 2026-10-12

- **Evidence:** The first two-page package contained only `main.tex` and the
  seven PDFs already selected for the draft. It omitted the SVG originals,
  alternative COSYNE plots, and raster-only field, graph, and trajectory
  examples, so panel choices still required searching the repository.
- **Impact:** Editing the submission in Overleaf could not be done from the
  uploaded project alone; choosing another result panel required a separate
  asset search and conversion.
- **Improvement/status:** The draft's `build_overleaf_package.py` now collects
  the COSYNE SVG library, exports matching PDFs, includes PNG-only examples,
  and writes a grouped asset index. It checks that every figure referenced by
  `main.tex` is present before replacing the ZIP.
  The rebuilt package also includes the grouped renderer, lightweight
  inputs, and provenance manifest, so the selected composite can be
  regenerated without storing raw evaluator arrays.
- **Acceptance:** Import the ZIP as a standalone Overleaf project, compile
  `main.tex`, and verify that the indexed alternative paths can replace a
  current `\includegraphics` target without downloading another asset.
- **Follow-up evidence and impact:** After the submission source was
  repackaged as a compact upload, the builder still wrote its expanded library
  to the compact ZIP path. A routine figure refresh could replace the selected
  upload with a much larger historical archive.
- **Follow-up improvement/status:** The builder now refreshes the compact
  package by default and writes the expanded library to a separate path with
  `--full`. Fixed archive timestamps make unchanged inputs byte-stable.
- **Follow-up acceptance:** The compact ZIP preserves the current
  PDF/SVG pairs and compiles with its own `main.tex`; both rendered pages match
  the source draft. The dated full backup remains historical and is not
  presented as current figure content.
- **15 October active-path follow-up:** The manuscript now includes
  `figures/Figure1.pdf` and `figures/Figure2.pdf`, while the compact builder
  still indexed only the standalone `Figure1.pdf` and `Figure2.pdf` paths.
  Its reference check correctly stopped packaging. The builder now includes
  the active figure paths and documents them in its asset index; the selected
  Figure 2 PDF was copied to the active manuscript path. Acceptance: both
  ZIPs contain byte-identical active Figure 2 and standalone Figure 2 PDFs,
  and the reference check passes with the current `main.tex`.
- **15 October archive-size follow-up:** Adding one editable Figure 2 trial
  left the compact ZIP at about 21 MB and raised the full historical ZIP to
  53.7 MB. The remote accepted the push but warned that the full archive
  exceeds its recommended 50 MB file size. Repeatedly committing expanded
  archives will increase repository weight. Status: recorded for a focused
  package cleanup; retain the current compact upload. Acceptance: either
  reduce the tracked full archive below 50 MB while keeping its indexed
  choices, or store historical bulk archives outside Git with a verified
  retrieval path and keep the active compact ZIP in the repository.
- **16 October figure-refresh follow-up:** Regenerating the selected Figure 2
  through the palette builder also produced 85 untracked auxiliary files for
  discontinued palettes and intermediate renders. They had to be removed
  before committing the selected figure. A selected-palette-only build mode
  would make routine typography fixes faster and less error-prone. Status:
  recorded; no workflow change made during the figure edit. Acceptance: the
  selected build regenerates Figure 2 and its manifests without producing
  unrelated palette files, while the full comparison mode remains available.

### Common-panel layer replay crosses occupancy-axis conventions — 2026-10-12

- **Evidence:** COSYNE C05 layer preflights 8343829 and 8343830 reproduced the
  archived DG mean spatial score exactly but failed a direct occupancy-array
  equality check. The panel had 10,001 observations and 242 visited bins in
  both representations; the archived `place_fields.npz` occupancy equaled the
  shared spatial-contract occupancy **after transpose**, with zero count
  difference. Axis-corrected preflight 8343831 then passed its per-unit DG
  score and occupancy checks. This surfaced while reusing the identical panel
  for CA3 and decoder analyses.
- **Impact:** An unqualified equality assertion rejects valid replay output;
  a silent axis mismatch could misplace spatial maps despite matching totals.
- **Improvement/status:** The new [layer replay](hpc_runs/common_panel_layer_probe.py)
  explicitly verifies the transpose and all DG unit scores. The convention is
  documented in [reusable place-field telemetry](04_implementation/reusable_place_field_telemetry.md).
  A versioned canonical occupancy-axis field in future evaluator NPZs remains
  open; preserve the legacy schema when reading old artifacts.
- **Acceptance:** An asymmetric-map regression fixture verifies the conversion,
  every C05 layer replay matches archived DG occupancy and per-unit scores,
  and future source readers declare the axis order before joining maps.
  The same validation also passed for all 18 C01/C15 original terminal
  replays (ordinary jobs 8343832–8343833 and the 16 reviewed follow-ups),
  confirming reuse across the three architectures.

### Retain reproducible peak-coverage summaries with spatial snapshots — 2026-10-13

- **Evidence:** The pinned high-policy-credit C05/C15 worker spatial exports at
  `a26852f` contain active-map cosine, distinct peak-bin counts, single-field
  fractions, and nearest-neighbor peak distances, but no per-unit peak
  coordinates or Gaussian effective-area values. The companion
  [representation plot](06_experiments/reward_credit/results/cosyne27_worker_regimen_boxplots_20261013/README.md#additional-dg-representation-measures-at-high-policy-credit)
  originally contained only clustering proxies. The 20 matching 100M-frame
  high-credit NPZs were reopened in the allocated NEMO2 workspace; their
  lightweight [peak-input archive](06_experiments/reward_credit/results/cosyne27_worker_regimen_boxplots_20261013/high_credit_peak_snapshot_inputs.json)
  now retains each occupied-bin mask, eligible dominant peak, active fraction,
  and source NPZ hash. Its pooled 318-bin support and 100-unit Gaussian area
  reproduce the [paired peak-coverage results](06_experiments/reward_credit/results/cosyne27_worker_regimen_boxplots_20261013/high_credit_representation_pairs.csv).
  Follow-up inspection found that the archived nearest-peak distance included
  one low-activity C05 peak per snapshot that the area calculation excluded at
  its 0.25% activity cutoff. Recomputing both measures on identical peak sets
  changes the C05 mean spacing difference from +67.2 to +8.3 DMLab units.
  The completed five-seed C01 flat-policy study reopened ten more 100M-frame
  NPZs and reused that exporter through a thin
  [NG adapter](06_experiments/reward_credit/results/cosyne27_c01_flat_policy_reward_20261015/collect_ng_peak_inputs.py).
  Its [30-arm provenance](06_experiments/reward_credit/results/cosyne27_c01_flat_policy_reward_20261015/figure2d_shared_mask_provenance.json)
  verified that adding NG leaves the pooled 318-bin UG/FG mask unchanged.
- **Impact:** The comparison now measures spatial peak coverage directly;
  distinct-bin counts alone could have missed clustering. The 53 KB summary
  regenerates the figures without another remote NPZ read, while raw NPZs
  remain in the allocated workspace. The [peak-location sheets and diagnostic](06_experiments/reward_credit/results/cosyne27_worker_regimen_boxplots_20261013/README.md#why-coverage-and-nearest-peak-distance-appeared-to-disagree)
  now expose cutoff sensitivity and seed-level variation instead of relying on
  the group means alone.
- **Improvement/status:** Completed for this high-credit cohort through the
  [snapshot-input collector](06_experiments/reward_credit/results/cosyne27_worker_regimen_boxplots_20261013/collect_high_credit_peak_inputs.py)
  and reusable canonical peak-area function. A general canonical spatial
  collection export of eligible peak coordinates and shared-mask provenance
  remains proposed for future studies; do not copy this cohort adapter into
  another study. Follow the [reusable telemetry policy](04_implementation/reusable_place_field_telemetry.md).
  C01 is a second use of the same remote export contract; promote eligible
  peaks, activity, occupied-bin masks, and NPZ hashes into the canonical
  spatial collector when that contract is next revised, then retire the thin
  cohort adapters.
- **Acceptance:** All 20 declared seed/arm snapshots have pinned paths and
  SHA-256 hashes, the archived inputs regenerate the five paired values per
  family, and an independent direct-NPZ calculation agrees with the archived
  values. The archived all-eligible spacing is reproduced from the coordinates
  within 0.0001 DMLab units, and the revised spacing uses exactly the peaks
  used for area. Preserve the mask hash, cutoff, blur width, and NPZ hashes in
  the comparison metadata.
