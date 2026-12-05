# Action-conditioned CA3: 80-run DMLab execution record

**Status, 5 December 2026: exactly 80 production jobs were submitted once after
all release audits passed. At 01:02:59 UTC all 80 were RUNNING, at 34.28–51.38M
of 75M frames, without reported errors or stalls. A subsequent SSH authentication
failure stopped the watcher without retry. Manual OTP reconfirmation is required
to resume remote monitoring; production completion and full analysis remain
unverified. No production efficacy result is established.** The separate fixed-data
composition test completed: rank-2 tags have higher unseen eight-action
prediction error than the parallel register (paired difference 13.67, 95%
interval 9.81–17.60). See the [complete offline report](fixed_data_composition/README.md);
this is not a production policy or control result.

This is the execution/result owner for the
[authorized handoff](../../../05_plans/ca3_action_transport_dmlab_handoff_20261113.md).
This execution has not edited the originating handoff. GPT-6-Astra with `xhigh` reasoning
owns runtime implementation; the execution coordinator owns the canonical
study, audit, common-panel diagnostics and this record.

## Scientific comparison

The [StudySpec](../../../hpc_runs/studies/ca3_action_transport_80_20261113.study.json)
is the sole production matrix: eight conditions, each with ten matched
learning seeds, for exactly **80 production cells**.
The qualified budget is 75M frames per cell on 32 CPU cores with 64 GiB and a
48-hour limit. The released StudySpec fingerprint is
`337e1f96d640092920e6c15be41892fdb795edefc7f10f16e05d19f974230571`.

| Condition | Memory | Predictive head | Role |
| --- | --- | --- | --- |
| BASE | Original scalar CA3 | None | Current C15 architecture under the common fixed-DG regime |
| SCALAR | Original scalar CA3, action in prediction head | Linear | Auxiliary-only control |
| PAR_LINEAR | Expiring parallel action register | Linear | Explicit ordered action-history control |
| PAR_MLP | Same parallel register | MLP 64 | Readout nonlinearity contrast |
| TAG_R1 | Per-action rank-1 tags | Linear | Rank contrast without assuming rank 1 is order-blind |
| TAG_R2 | Per-action rank-2 tags | Linear | Primary transport candidate |
| TAG_R2_MLP | Same rank-2 tags | MLP 64 | Readout nonlinearity contrast |
| SHARED_R1 | Shared rank-1 tags | Linear | Commuting action-order control |

The scalar auxiliary uses the same one-step DG/bypass supervision as the other
six auxiliary arms, reusing the existing active/zero loss kernel. This refines
the handoff's existing-auxiliary arm to avoid conflating memory with a different
prediction horizon or loss. Shared rank 1 replaces command path integration:
the existing command integrator also changes passive-graph admission, which
would confound this memory comparison.

Shared rank-1 commutation removes action order within DG-silent intervals.
Intervening DG injections can still preserve event timing; this is not a claim
that all histories become order-blind.

All arms retain the reduced five-action corridor task, frozen ImageNet
`layer2_resnet18`, F16/R8/L64 scalar CA3, target-ID FiLM commands, C15 manager
and graph rules, worker reward, optimizer settings and observation budget.
PPO sees the added memory features; only the sensory auxiliary trains the
transport maps. The maps transform tag coordinates, never DG rows or ages.
Full age-indexed storage implements overlap and expiry.

Production is conditional on **one common learned DG checkpoint**, frozen
together with its BatchNorm statistics. The ten seeds replicate worker and auxiliary initialization/optimization;
they do not replicate DG pretraining. Sample Factory initializes environment
streams by `env_id` 0–63, shared across conditions and learning seeds.
These are paired fits with common reset-stream seeds, not independent layouts.
The source candidate is the retained C15 TEMPORAL seed-99 100,007,936-frame
checkpoint listed in
[the canonical retained-checkpoint manifest](../../results/cosyne_2027_checkpoint_fields/available_terminal_manifest.tsv).
Its exact path is in the StudySpec. Remote hash/configuration, unchanged projection/BN and nonzero sensory activity
passed the release gates.
The workers are freshly trained under the same original goal-command
interface and matched settings/seeds. Seed labels do not imply bitwise identical
worker tensors across differently sized memory inputs; this is **not a pretrained-worker transfer test**.

The main on-policy training arms share settings and seeds. Their trajectories
can diverge when their policies diverge, so these are not identical-data fits.
A common factual observation/action panel supplies matched evaluation data.
Pure mechanism-capacity claims additionally require matched-data fitting;
paired online reward alone cannot establish those claims.

## Causal and gradient contract

For state $X_t$, candidate action $a_t$ first shifts the scalar memory and
transports tags, with finite expiry. The predictor reads this advanced state
before the target observation $u_{t+1}$ is injected. Acting-state updates use
the previous action that produced the current observation, including the
reset sentinel. No physical position or supplied heading enters training.

The auxiliary replays within each learner sequence using detached numerical
boundary states and detached observed sensory targets. Unlike the previous
detached-source auxiliary, interior tag transitions remain differentiable.
Invalid gaps and episode termination break the causal chain. Truncated replay
does not credit actions before the stored boundary. PPO consumes detached
memory features and trains the worker rather than the action maps.

Action identity/timing is asserted exactly on every valid learner pair. The
reported difference between replayed tags and stored actor states can be
nonzero after learning because asynchronous actors used earlier transport
parameters and the detached replay boundary retains its numerical history.
Frozen-parameter replay parity passed the native mechanics gate. Training
replay-error telemetry is monitored separately and is not described as an
exact current-parameter reconstruction of the entire pre-boundary history.

Each auxiliary predicts post-threshold DG plus the changing worker bypass.
The declared active-coordinate Smooth L1 coefficient is 1 and zero-coordinate
coefficient is 0.1; bypass Smooth L1 coefficient is 1. Recursive prediction
rectifies DG only at assimilation, then advances both DG memory and bypass.
Predictions for unexecuted actions are hypotheses until their outcomes are
observed in an executed matched-start intervention.

## Qualification and release gates

| Gate | Current evidence/status |
| --- | --- |
| Synthetic reference | 20 tests pass across action transport, kinematic inspection and parallel-register modules; the saved synthetic result remains distinct from DMLab |
| Canonical workflow, matrix and reuse controls | 51 tests plus 14 negative subtests pass; exactly 80 unique cells and ten pairs per contrast |
| Common-panel diagnostic | Six focused tests pass: episode/invalid boundaries, sparse active errors, train-only baseline, recursive windows, workspace/symlink checks and Python 3.10 provenance hashing |
| Runtime mechanism/core/learner | [Full suite log](qualification/runtime_tests.log): 576 passed, 15 skipped |
| Actual runtime parser for all eight arms | Passed for all 80-cell production conditions and all eight short qualification cells; inherited recruitment-only goal-adapter reset disabled |
| Local native DMLab smoke | 80 real decisions and one actual learner auxiliary update pass with cached ImageNet trunk and an explicitly once-calibrated random-DG fixture; this does not qualify the declared learned DG source |
| Source checkpoint and native sensory activity | Hash/config verified; learned-source native gate 9011145 passed |
| Compute-node short qualification and exact reload | First eight were audited/cancelled at zero frames; all eight Mesa-corrected jobs completed 0:0. All eight terminal audits/reloads, 16 spatial snapshots and the native sensory/control gate passed |
| Resource/storage/queue audit | Native write/fsync and resolved cache/temp roots pass; source/history audited; corrected qualifications used 19.1–21.2 GiB, finishing 1.05M frames in 10m46s–17m20s |
| Production launcher print-only audit | Passed: 80 exact commands, source/path/duplicate audits and 85 remote focused tests |
| Production submission | **80/80 distinct receipts; submitted audit passed** |

The restored project worktree is `/tmp/intrmotiv-ca3-action-80-20261204`, branch
`codex/ca3-action-transport-80-20261113`, based on project commit `11c950a`.
The clean runtime mirror was `master` at `206ee833`; runtime changes are
isolated at `/tmp/intrmotiv-ca3-action-runtime`, branch
`codex/ca3-action-transport-20261113`. Preserve the original checkouts.

The [runtime branch](https://github.com/xiaoxionglin/SF_hipposlam/tree/codex/ca3-action-transport-20261113)
was committed and pushed at
`78478e17f3f7b1562471aaf7768ed864aee352c4`; `git ls-remote` matched that SHA.
The [project branch](https://github.com/xiaoxionglin/IntrMotiv/tree/codex/ca3-action-transport-80-20261113)
contains the studies and this durable execution record. Both isolated working
trees were clean after their implementation commits. The original runtime
mirror remained clean at `206ee8330f048b910c19ea9b82e6215a58a63c8d`.
The originating chat added its delivery receipt independently on project main;
this branch does not overwrite that receipt.

The [original local validation](study_validation.json) bound the superseded draft fingerprint
`7ffacbbb1229821e835f505099cc46f4fe99a66d919fe26ba150d213be6aa63e`
to 80 actual Sample Factory command expansions. The separate
[qualification StudySpec](../../../hpc_runs/studies/ca3_action_transport_qualification_20261113.study.json)
contains eight 1,048,576-frame cells and has fingerprint
`4f908120eee94b572b7a6bc1674c2cc849512c26e8aa20276fb4129f1b2406f3`.
Those original drafts were not submitted. [Current candidate validation](qualification/remote_20261204/candidate_validation.json) binds the revised 1.16.0 studies. Adapter command expansion is not a remote launcher
print-only/submission audit. The final release must revalidate these drafts.

The [resource audit](qualification/condition_resources.json) records actual
parser/core dimensions. Baseline/scalar state has 1,252 floats per stream,
parallel state 1,607, and tag state 5,796. Parallel memory adds 355 worker
features; tag memory adds 64. Per-action rank-1/rank-2 maps have 40/80 trainable
parameters; shared rank 1 has 13. Linear prediction heads have 33,495 scalar,
43,790 parallel and 35,351 tag parameters. Thus these are matched scientific
settings, not equal state/parameter/compute budgets. Short compute-node runs finished in 10m46s–17m20s at 19.1–21.2 GiB peak RSS.
These startup-heavy timings are qualification observations, not a controlled
architecture throughput comparison.

The user confirmed manual OTP login on 4 December, and automated access
succeeded. The first remote source/checkpoint, storage and queue/history audit
found no submitted action-transport production rows. The allocation has about
1.2 TB free and expires on 28 December. The shared runtime has unrelated edits
and remains untouched.
Do not submit unrelated old plans or resubmit jobs `8306935`/`8314863`.

Workflow 1.15.3 tightens explicit write-path audits without changing the v1
StudySpec schema. The remote shared checkout is documented as older; release
must synchronize the canonical package into an isolated source checkout and
rerun focused tests. Lexical audit does not replace remote symlink resolution,
capacity/write-fsync checks and inspection of job cache/temp environment.

The reconciled canonical/runtime package also retains graph-export and
explicit discovery options; their combined suite passes 51 tests plus 14
subtests. [File hashes](workflow_source_hashes.json) confirm the two local
package copies match. The native fixture exposed missing installed level Lua;
the existing `prepare_runfiles` staged repository assets in isolation, and
both StudySpecs now pin the release runfiles path explicitly.

The final [native certificate](qualification/native_auxiliary.json) and
[log](qualification/native_auxiliary.log) bind the script and StudySpec hashes.
All 80 factual source/target pairs are valid; all five actions have support,
transport and head gradients are nonzero, both update, and replay discrepancy
is zero. Actual-image DG outputs are invariant to other batch members in this
fixture, and all encoder weights/BN buffers remain bitwise unchanged. This
certifies mechanics, not a prediction gain, planning result or production run.
The reset seed actually used by the native engine is recorded; the wrapper's
ignored `reset(seed=...)` keyword is not treated as a seed certificate.

Before production, bind the final StudySpec SHA-256, runtime commit/source
hashes, source checkpoint/config hashes, parser certificate, native
qualification/reload artifacts and launcher `jobs.tsv`/`submission.json`.
Audit queue/history and existing receipts for these identities before the
single submission. Keep all qualifications in separately named namespaces;
they are not additional production cells. Changes before release require a
fresh print-only review. Do not change a submitted StudySpec.

## Remote continuation on 4 December

[Machine-readable status](qualification/remote_20261204/status.json) records
receipts and open gates. The learned source checkpoint and config hashes are
now bound in both draft studies. They match F16, threshold 2.43, instruction
coefficient 9, raw depth and the intentional frozen ImageNet layer-2 trunk.

Native gate `9010908` ended with 623 passing, four failing and 15 skipped tests
before reaching its rollout. The failures were exact report comparisons in
the existing normalization-audit fixture, which computed its expected visual
features in a different batch partition. The revised test uses the same two
three-image batches and retains exact capture/report and unchanged-state
assertions. A compute-node diagnostic records the actual numerical difference.
The failed log is preserved. No production learning code was changed by this
fixture correction.

Revised native gate `9011145` completed with exit 0:0 in 7m15s. Its suite
passed 639 tests with 15 skips. The [native certificate](qualification/remote_20261204/native_auxiliary.json)
loads the declared learned source, checks 80 factual transitions with all five
actions, and verifies nonzero updated transport/head parameters, exact frozen
encoder/BN and zero replay error. DG activity was 0.02083. This is a mechanics
qualification, not a trained prediction or control result.

The eight 1,048,576-frame training qualifications were then submitted once as
`9011288`, `9011289`, and `9011291`–`9011296`. The
[submitted audit](qualification/remote_20261204/submitted_audit.json) binds all
eight receipts to qualification fingerprint
`e5c78f341b8bf72bbe20b207b3dd82477b34c7c798c30b7962ea68d30282e245`
and runtime commit `1a32768c5104fd6f5be06cf55625275771307cf9`.
They remain separate from the 80 production cells. A dependent audit job, `9011352`,
will check frozen/learned tensors, eight exact learner reloads and all declared
online spatial snapshots, then render the telemetry manifest.

The eight short runs subsequently stalled before their first learner update.
A compute-node inspection identified an exclusive `flock` on Mesa's shared
shader-cache database. A saved cancellation audit verified zero learner frames
in every row; only those eight jobs and dependent gate `9011352` were cancelled.
Their manifests, logs and zero-frame checkpoints are retained. The corrected
template disables Mesa's on-disk shader cache, without changing training code
or learning settings. The separately named
[replacement qualification](../../../hpc_runs/studies/ca3_action_transport_qualification_mesa_20261204.study.json)
has workflow 1.17.0 and SHA
`2ecc43c7edfe13b8b5259e221fae8ba68aad76bd4ab677a9314a14256ff22bbe`.
It is an operational replacement, not another production matrix. Runtime
`cfeb91c4afe7ca0e0a3b0ddaa4193067f414c69e` is pushed and remote-verified.

The corrected qualification passed 72 remote workflow tests and its print-only
review, then submitted exactly eight new rows with receipts `9011800`–`9011803`
and `9011805`–`9011808`. Dependent tensor/reload/spatial gate `9011814` is queued.
The earlier eight cancelled qualifications remain excluded from scientific
results. Production still has zero receipts. This recovery changes only the
renderer cache environment, study/output identities and analysis applicability.

The canonical matched-command evaluator now optionally records factual action
words and sensory outcomes for every exactly replayed branch. Recursive model
forecasts use only the branch's initial memory and executed word. Terminal
reset observations are excluded. Physical target regions come from independent
calibration episodes and remain distinct from detector hits; silence and
coincident field peaks are preserved. Twenty-one focused local evaluator tests
pass. These analysis changes still require native qualification and are kept
separate from the source currently running the eight training qualifications.

Workflow 1.17.0 adds explicit metric applicability for production: the original
baseline has no auxiliary statistics. Local real-event tests keep that absence
explicit while still rejecting missing metrics in supervised arms. This
analysis-only update leaves training modules unchanged. The running
qualification release remains frozen at 1.16.0; the
[1.17 candidate](qualification/remote_20261204/production_candidate_1_17.json)
will receive a fresh remote print-only review before production.

The prelaunch review also found that the draft did not enable initial
checkpoints. Both unsubmitted studies now request them. Workflow 1.16.0 adds
a fixed-DG action-memory audit using the canonical tensor/source checks. It
requires frozen encoder/BN equality, fresh optimizer state, learned worker and
critic, learned declared map/head parameters, finite auxiliary telemetry and
actual action/active-event support. Exact reload and physical-control analysis
remain separate gates. The superseded 1.15.3 print-only audit remains archived.


All eight replacement training jobs completed with exit 0:0. Their elapsed
range was 10m46s–17m20s and peak reported memory was 19.1–21.2 GiB.
The initial post-training audit
(`9011814`) incorrectly required source worker-command compatibility for a
DG-only transfer. Revised audit `9012049` then exposed the graph's intentional
positive-infinity unavailable-state buffers. Both failed reports are retained.
Workflow 1.17.1 exempts only the goal-decoder check for DG-only initialization
with fresh workers and accepts the three explicit graph sentinels only while
their entries are unavailable. All sensory/source/tensor checks remain strict;
NaN, negative infinity and nonfinite learned parameters still fail. The
third audit (`9012101`) identified reset source recruitment/version counters.
Compute diagnostic `9012120` confirmed that all source sensory tensors were
exact, all eight complete encoders stayed frozen, and all declared learned
modules changed. The audit now records those six zero-initialized counters
separately and retains strict equality for every other source encoder tensor.
Gate `9012139` completed with exit 0:0 in 1m33s: all eight
[formal tensor audits](qualification/remote_20261204/terminal_audits/training_tensor_audit_v4.json),
[eight exact learner reloads](qualification/remote_20261204/terminal_audits/reload_summary.json)
and all 16 declared online spatial snapshots passed. These are audit corrections,
not changes to the eight completed training runs.

Native field qualification `9012091` completed with exit 0:0 in 20m54s,
recording one 10k-decision common factual panel through the canonical ordinary-job backend. Dependent evaluator gate
`9012107` completed with exit 0:0 in 17m50s after 24 focused tests, all eight
terminal sensory models and the prespecified rank-2 matched-command smoke.
Its [certificate](qualification/remote_20261204/final_native/evaluation_native/certificate.json)
verifies identical encoded sensory features, frozen models/graphs, pose exclusion
and four exact starts. Eight executed branches generated 16 cross-scored rows
with no censoring. This short mechanics smoke had zero detector/physical entry
lift; it is not evidence for useful control or a production efficacy result. Independent calibration
found supported physical cells for all 16 DG targets, with 15 distinct cells;
coincident destinations are retained. It does not authorize
or count as production training. The separate 32-decision cache gate `9012268` passed in 49s with unchanged
action repeat 8. The loader already registers cache-free environment factories;
the patch makes the legacy-map configuration explicitly agree with that
behavior. No earlier seed-cache consumption is inferred from this check.
The shared command panel uses independently calibrated DG targets, fixed
prefix seeds/action words and a fixed horizon across arms; it does not select
a different command set from each arm's learned graph. Physical region entry
and DG detector hits have separate denominators and paired contrasts.

## Immutable production release

The single submission on 4 December uses runtime commit
`998bdcee482f4f2d899a95a02f6ae7c0dc93869c` and workflow 1.17.1. All learning
source is byte-identical to the completed eight-arm qualification release
`cfeb91c4afe7ca0e0a3b0ddaa4193067f414c69e`; later changes concern evaluation,
audits and the released specification. The submitted StudySpec must remain
unchanged. Both source branches were pushed and their remote hashes verified.

The [canonical submitted audit](production_release/submitted_audit.json) records 80 distinct job IDs between 9012389
and 9012471, with gaps belonging to other submissions. Use its explicit list,
never a numerical range. The release control directory is
`/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/production_20261204`.
The [release adapters](production_release/) preserve the print-only review,
exclusive submission marker and receipt-based health checks while delegating
the actual matrix and submission to the canonical StudySpec/Sample Factory
backend. Interrupted or failed cells require a separate audit; these adapters
must not be rerun as an automatic retry.

## Analysis completion ledger

All production components remain open; the separate qualification artifacts
certify execution mechanics.
Online statistics alone are interim.

Full-source matched-command execution must use bounded fresh-engine process
shards and an audited merge, as required by the recorded native lifecycle
failures. Reuse a single outcome-independent common prefix panel across all
models to avoid repeating source discovery, preserve identical starts and
keep each model within its declared decision cap. This is evaluation work,
not an additional production training matrix. The existing source-sharding
patch and native receipts in `infra.md` are the authoritative starting point.
Recent main commits `10cd0e57` and `fefc7eb7` certify another consumer of the
same native replay backend; they do not supply a persisted common prefix panel.
Their stop-time warning is respected here by scoring every command over the
same fixed physical horizon instead of ending at its own goal.
The implemented evaluation extension (`b15ee962`) passes 37 focused local
tests. Native gate `9012584` completed successfully in 19m32s: five child
processes, six nonempty source prefixes, exact BASE/TAG_R2 replay and complete
cross-score denominators. It collects first exclusive
source witnesses within prespecified random-action prefixes, then selects the
earliest seed witnesses per source without consulting command outcomes.
Execution reuses the same physical starts for every model, reconstructs each
model's own recurrent state, and merges only complete declared trial shards.
Physical-entry identification bounds retain terminal unknowns in a fixed
denominator. Production training source and the submitted StudySpec are frozen.
The first process-backend gate (`9012559`) stopped before native collection
because its donor qualification manifest still declared graph-derived targets.
It passed all 37 focused tests. Corrected gate `9012584` uses an explicitly
reviewed analysis-only override: three sources, two repeats/targets, eight
discovery seeds and a 64-decision horizon. The original qualification and
production StudySpecs remain unchanged. The gate requires multiple native
child processes, nonempty prefixes and both BASE and TAG_R2 checkpoints.
The geometric-context sidecar (`0edae3a1`) separately passes 14 local tests;
native gate `9012757` passed in 3m10s, including archived-map/pose
agreement, both predictor loads, frozen state and identical encoded senses. Its wall labels are geometric proximity, and
its loop labels are quantized pose revisits, without claiming native collision
flags or exact route aliasing.

Workflow 1.18.0 adds complete-denominator prediction aggregation. The adapter
requires all 80 reports and the canonical terminal manifest, retains undefined
forecasts and intentional no-predictor arms, and resamples paired learning
seeds for uncertainty. The combined local workflow/evaluator suite passes
100 tests plus eight subtests. Training remains pinned to workflow 1.17.1.

Full common-prefix discovery job `9012756` completed with exit 0:0 in 1h15m17s.
It used 480 fixed reset seeds
(31000–31479), at most 128 decisions each, and four bounded child processes.
Its donor is the prespecified short BASE seed-99 checkpoint, sharing the same
frozen DG. The analysis-only fixture protocol is hashed
`6b32993b6a224d9f75718d27cc532e3caad04275349e9fd6de543aaf8ce1e716`;
no command outcome participates in source selection. The complete production
control protocol remains 16 possible sources, eight repeats, three target
commands and a fixed 256-decision horizon. All 128 declared starts are present
and nonempty (prefix lengths 1–122); all 30 discovery children passed. The sealed
panel SHA is `0cadd1ae7b77a7d8215da8bcc9dee8bdefc270d08c43930b9074cf399f7ae5b3`.
Its worst-case per-model budget is 184,108 decisions, below the declared 250,000
cap. [Certificate and immutable panel](analysis_release/receipts/common_prefix_complete_20261204/)
are retained; no source is silently dropped.

For terminal sensory analysis, use horizons 1/2/4/8/16/32/64 and source stride
eight on the fixed common panel and on each separate 10k-decision own-policy
panel. Calibration uses the first two episode IDs; test windows use subsequent
episodes and never cross resets. These choices precede inspection of production
efficacy. Silent gaps are reported separately at 8–70 decisions (a factual landmark
trace can survive) and at 71 or more decisions (the finite trace has expired).
The latter cannot by itself test whether transport retains an extant landmark
anchor. Frozen DG maps are identical functions across arms; own-policy field
differences can reflect occupancy and sampling, not representation plasticity.

The control-result adapter requires the same sealed prefix panel, complete
trials and all 80 terminal identities. It separates physical entry from DG
hits, retains initially satisfied targets and terminal censoring counts, and
reports sensory errors conditional on observed outcomes separately when any
future outcomes are unavailable. Condition identification intervals are not
misrepresented as differences of their lower endpoints.

| Component | Required analysis and current missing input |
| --- | --- |
| Sensory prediction | Common factual panel; DG active/zero/event and bypass errors, horizons 1/2/4/8/16/32/64, state-only fitted baseline, zero/persistence/train-frequency controls, action support. Production checkpoints are progressing; terminal model evaluation is pending. |
| Counterfactual prediction | Exact-start executed alternative commands with frozen models; recursive sensory predictions along each executed action sequence, shared-start certificate and failed/censored trials. Not supplied by a predicted branch alone. |
| Place fields | Manifest-driven 10k-decision evaluations, seed 99 at five ages and all ten terminal seeds; thresholded/pre-threshold maps, silence, active-only cosine, information and peak diversity. Declared terminal checkpoints are pending. |
| Trajectories | Occupancy and segmented paths, reset boundaries, matched checkpoint and terminal summaries. Common-panel and own-policy trajectories stay distinct. |
| Graphs | Complete directed attempted/unattempted edge support, reliability/connectivity and prospective outcomes. Graph confidence is separate from physical success. |
| Goal control | Frozen matched-start alternative target commands using the existing backend, physical arrivals versus detector hits, action change, time, failures/censoring and source/goal exposure. |

`evaluation.ca3_action_prediction` reuses the existing observation-panel
collector and model loader. Its CLI requires a Slurm job and explicit disjoint
training/test episode IDs; no forecast crosses a terminal or invalid gap.
Frequency and fitted affine state-only controls see training episodes only.
The ridge diagnostic is not claimed to match production parameter or compute
budgets. All arms must produce the same encoded-sensory hash on a common panel
before their prediction errors are compared.

Wall/contact, free-space, repeated-landmark and loop/route-merging strata must
be recorded or derived under a declared evaluation-only protocol. Missing
labels are reported as missing, not inferred from an arbitrary zero-displacement
threshold. Action words absent from the panel's calibration episodes do not
prove absence from the earlier online training history; a genuinely held-out
composition claim needs the corresponding training-support audit/refit.

Terminal audit `9012787` is queued with success dependencies on the exact 80
training receipts. It will verify frozen tensors and learning updates, collect
all 400 declared spatial snapshots, and render 112 field, 40 trajectory and
80 control manifest rows. Online curves use the canonical latest shared logged
step and a 5M-frame window; the exact shared endpoint is recorded. An initial
pending audit (`9012785`) was withdrawn at zero execution to correct its
assumption that periodic summaries necessarily end at exactly 75M frames.
No training job or training budget changed. Early availability audit `9013074`
confirmed every applicable declared analysis tag in the eight prespecified
seed-99 cells; this checks instrumentation, not efficacy.

The complete field-to-prediction gate `9012776` passed in 28m05s: canonical
per-row recording, archived-floor masks, seven prediction horizons, unchanged
model/graph state and pose exclusion. This qualifies the terminal analysis
path and does not supply production efficacy evidence.

The strict composition diagnostic uses **20 separately recorded offline fits**:
PAR_LINEAR and TAG_R2 with the ten declared learning seeds. It adds zero
production DMLab runs. The existing frozen evaluator exports the fixed common
panel as DG/bypass features, executed actions and episode boundaries; position
and heading are excluded. Export job `9013729` passed in 1m50s. Offline fit
job `9013914` completed all 20 fits with exit 0:0 in 16m44s, with protocol SHA-256
`320903c4a70b42da09fe22024e26005015b78b9fbc7592ccba6cec730c25322f`.
The fit protocol uses complete episodes 0–7 for training and subsequent episode
IDs for testing, 100 chronological passes, recurrence 64, and the same Adam
settings and canonical sensory replay loss. Only fresh memory/predictor
parameters are fitted; no worker, manager, encoder or policy update occurs.
All five actions and all DG identities must have training support. Exact action
word sets are audited before fitting, with no episode crossing and conservative
inclusion of chunk-boundary words. Of 347 scored eight-action test windows,
263 words are absent from all fitting episodes; one- and two-action words have
complete fitting support. The primary offline endpoint is active DG
error on unseen eight-action compositions; other horizons are diagnostics.
This tests capacity on one fixed dataset, not production-policy improvement.
Local and remote focused suites pass 16 tests, including unchanged fitted
weights after held-out observations are perturbed. The analysis adapter keeps
all 20 fit receipts and leaves complete contrasts undefined when a fit fails.
Aggregation `9014494` completed with all ten paired seeds. The
[offline report and editable figures](fixed_data_composition/README.md) separate
the primary unseen-composition result from all-window recursive diagnostics.
The later known-static-instruction check (`9014708`, 54s) re-evaluates the same
20 frozen weights with zero optimizer steps. It preserves every original result
and still favors the parallel register; holding fixed context does not remove
the recursive instability.

Field figure gate `9014555` passed in 24s using existing qualification data.
The StudySpec-driven renderer rejects missing/duplicate selected conditions,
uses archived wall coordinates, respects episode boundaries and exports editable
SVG/PDF plus legible PNG. Four views were visually checked: thresholded and
pre-threshold maps, trajectories and stored graph evidence. This replaces the
legacy hardcoded-label plotter for this study without claiming that historical
plotter has been rewritten.

## Reproduction and continuation

Remote access failed after the last [verified 80-row health snapshot](production_release/last_verified_health_20261205.json).
The active watcher exited with code 1 and made no automatic retry. Do not retry
SSH until the user explicitly confirms another manual `ssh nemo2` OTP login.
After confirmation, make one bounded access check, audit the original receipts
and dependent terminal audit, then continue the
[prepared terminal-analysis sequence](analysis_release/README.md). Never rerun
production submission. The terminal evaluation jobs have not yet been submitted.


Use `/home/xiaoxiong/miniforge3/envs/SF_git/bin/python` locally. From the project
worktree:

```bash
python -m pytest -q hpc_runs/test_intrmotiv_study.py hpc_runs/test_ca3_action_transport_study.py
python -m hpc_runs.intrmotiv_study validate hpc_runs/studies/ca3_action_transport_80_20261113.study.json
python -m hpc_runs.intrmotiv_study render-runs hpc_runs/studies/ca3_action_transport_80_20261113.study.json --output /tmp/ca3_action_transport_80_runs.json
```

Use the existing Sample Factory launcher, then canonical `audit-submission`;
after actual receipt use `--submitted`. Follow the
[standard workflow](../../../04_implementation/standardized_study_workflow.md)
and [telemetry contract](../../../04_implementation/reusable_place_field_telemetry.md).
Keep bulk panels, NPZs, checkpoints, logs, caches and figures in the allocated
workspace; copy selected lightweight evidence here.

The efficient approach was to inspect canonical StudySpecs and live runtime
contracts, reuse the existing loss/collector/launcher and isolate both source
trees. Two concrete infrastructure issues were found: lexical path escapes
and the panel writer's retired-allocation restriction. Their fixes and remaining
remote acceptance gates are tracked in the existing entries in
[infra.md](../../../infra.md). Native execution, not parser success or model
selection, remains authoritative for claiming the 80 runs started.
