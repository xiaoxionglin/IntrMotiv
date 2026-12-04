# Standardized IntrMotiv Study Workflow

## Status

Current implementation: **1.17.1** (fixed-DG action-memory qualification, plus writable-path, transfer and checkpoint audits; deployment evidence in `hpc_runs/intrmotiv_study/LATEST.md`); study schema:
**`intrmotiv/study/v1`**. Canonical code: `hpc_runs/intrmotiv_study/`.
Reference study: `hpc_runs/studies/graph_stabilized_recruitment.study.json`

The tested NEMO2 1.14.0 source is under
`/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/source_merge_20260926/global_defaults_v114/hpc_runs/intrmotiv_study/`.
The compatible 1.14.1 discovery fix was tested in
`/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/source_odor_ca3_v2_20261007/hpc_runs/intrmotiv_study/`.
The live checkout at `/home/fr/fr_xl1014/SF_git_XXL/SF_hipposlam/` remains on
workflow 1.10.1 while running jobs use it. The vault copy is the versioned
source of truth; synchronize a release checkout and run focused tests before
using a new workflow component. Consult `LATEST.md` for deployment status.

This is the default workflow for new training batches, repeated online
analysis, and place-field telemetry. It preserves the existing Sample Factory
launcher and the established NEMO2 telemetry evaluator as execution backends.
The study specification is the shared source of truth above both backends.

Version 1.13 makes inverse depth the default for fresh runs with depth enabled.
For a study declaring 1.12 or earlier, the workflow renders
`--depth_sensor_inverse=False` when depth is enabled and no depth-mode switch
was declared. This keeps historical study meanings and fingerprints intact.
A study declaring 1.13 uses inverse depth by default and may explicitly pass
`--depth_sensor_inverse=False` for a pass-through control. Saved training
configs retain their prior depth response on resume.
For an unchanged depth-enabled 1.12 landmark launch, run `audit-submission`
with its pinned 1.12 workflow: 1.14 renders the explicit compatibility switch
and rejects the original command text. Keep the submitted StudySpec immutable.
The [infrastructure tracker](../infra.md) records the general version-aware
audit fix; the verified 1.14 evaluator can consume manifests rendered by the
pinned workflow.

Version 1.14 defaults fresh IntrMotiv runs to eight roughly evenly spaced
evaluation milestones across the planned `train_for_env_steps`, including the
final target. An explicit positive `save_milestones_sec` without explicit frame
targets retains the older wall-clock cadence. Use an empty
`checkpoint_frame_targets` to disable frame milestones or provide a custom
comma-separated schedule. Pre-1.14 StudySpecs that omitted frame targets render
an explicit empty setting, and saved configurations retain their original
schedule. New StudySpecs enabling online spatial telemetry must declare
`telemetry.online_spatial_target_frames` matching the runtime snapshot targets.
The shared automatic cadence is defined in `spatial_contract.py`. New DMLab
level caches resolve under `train_dir/runtime/dmlab_cache`; on NEMO2 the
training directory must be inside the allocated workspace.

Version 1.12.0 keeps StudySpec and online/offline NPZ schemas at v1 while adding
optional map-geometry v2 cue fields. A v2 artifact must bind its entity layer,
reserved wall faces, orientations, adjacent accessible cells, cue identities,
render mode, palette/assets, and layout seed. Native Lua output is verified
against that archive on reset and removed before observation normalization.
Use separate complete-Cartesian StudySpecs when production and a smaller paired
control have different seed sets; do not encode a sparse matrix in condition
names. Cue-aware analyses must retain unmatched cues and units and report both
raw site coverage and the capacity-normalized denominator declared by the
geometry module.

Geometry v2 readers infer entity height and width. For the native 11-by-11
easy-landmark map, the accessible mask and spatial grain are 9 by 9, bounds are
`[100, 1000)` on both axes, and cue floor bins use the entity-derived row-to-world
orientation. Do not reuse corridor defaults of grain 19 or maximum coordinate
2000 when a v2 archive declares other dimensions. Geometry v1 corridor
artifacts retain their established 19-by-19 interpretation.

Version 1.8.2 fixes spatial discovery at late milestones: declared telemetry
targets are no longer intersected with historical 5M–100M defaults. A collector
failure at 150M is a validation defect, not evidence that training stopped.
Use the explicit `online_spatial_target_frames` override when online and offline
targets intentionally differ. Preserve the StudySpec fingerprint and verify
the imported module path when running an isolated analysis copy.

## Why this exists

Previously, reusable launchers performed the expensive work, but each batch
still recreated its condition matrix, run-name parser, terminal-window loader,
aggregation, seed-paired contrasts, checkpoint manifest, and provenance
metadata. That duplicated code and allowed training, analysis, and telemetry
to disagree about condition identities.

The v1 workflow moves repeated mechanics into one package. A new study should
normally contribute:

1. one reviewed `*.study.json` file;
2. optionally, a thin Sample Factory experiment module;
3. only genuinely novel scientific diagnostics or plots.

## Metrics that apply to selected conditions

Use optional `analysis.metric_where` for metrics that have no scientific
definition in some arms. Each metric maps to an exact selector over the run
identity, factors or metadata. For example, auxiliary losses select
`{"memory_auxiliary_enabled": true}` when the memory factor declares that
boolean. Validation rejects unknown metrics/fields and empty selections.

`collect-online --latest-common --export-histories` requires all applicable
histories. Inapplicable cells receive `metric__applicable=false`, NaN values
and zero observation counts. They contribute no finite auxiliary contrast.
Missing applicable data still fail the strict collection gate. These rules
avoid treating an absent loss as a zero-valued result or requiring an auxiliary
metric from the original baseline.

## Codex-efficiency rule

The main optimization target is repeatable agent work, not cluster runtime. A
future task should not re-inventory historical launchers and analyzers before
ordinary batch work. It should:

1. read `hpc_runs/intrmotiv_study/LATEST.md` and the selected `*.study.json`;
2. run the canonical CLI commands for validation, submission audit, analysis,
   and telemetry planning;
3. inspect the generated manifests and only the exceptions they report;
4. reuse standardized CSV and NPZ outputs when writing the scientific report;
5. inspect or create new implementation code only when the study cannot be
   represented by the current versioned contract.

This keeps routine work mechanical and leaves Codex reasoning for scientific
design, novel diagnostics, failures, and genuine schema extensions. Do not
repeat repository-wide searches merely to rediscover commands already captured
by this workflow.

For controller migrations, qualify the actual runtime model before creating the
study matrix. Preserve tracked modifications and required untracked modules in
an isolated source copy; save complete parent configs and checkpoint/source
hashes. Check imported module paths: missing package markers can make a local
snapshot silently import an older editable installation. Use Sample Factory's
`prepare_and_normalize_obs` for replay so instruction/action channels retain
their required integer types. Distinguish module tests, model parity, full
learner preservation, and environment preflight in qualification records. The
current worked example and remaining gates are recorded in
`06_experiments/controllers/intrmotiv_full_system_controller_20260912.md`.

After rendering a heterogeneous controller matrix, pass one command per unique
arm through `parse_dmlab_args` from the same source that Slurm will import.
The 8 October episode-long DG qualification passed StudySpec validation and
submission audit but its legacy arm failed because a FiLM-only reset flag was
inherited from the common arguments. Parser preflight caught the corrected
four-arm production matrix without starting DMLab. Keep a failed submitted
qualification fingerprint intact and declare any corrected cell separately.

For a mean-matched constant worker-hit bonus, calibrate against the temporal
hit reward in that *same architecture and source release*. Weight each logged
`intrmotiv/hrl/control/correct_reward_magnitude_mean` by its corresponding
`intrmotiv/hrl/control/correct_count` over the declared reference window;
exclude blocks with zero correct hits. Convert the resulting mean through the
runtime reward scale and distance-bonus coefficient, then pin the reference
StudySpec, job, event-file hash, event count, and constant in a lightweight
calibration artifact. C05's constant is not a substitute for C15's, even when
the resulting values happen to be close. See the [COSYNE C15 calibration](../06_experiments/reward_credit/results/cosyne27_staged_push_pull_20261010/c15_worker_calibration_20261012.json).

For PPO credit-horizon comparisons, render and inspect both `--gamma` and `--gae_lambda`. The original fresh COSYNE C05 studies explicitly set gamma 0.99 but inherited Sample Factory GAE lambda 0.95; the longer-credit test explicitly sets 0.999 and 0.99. Within each regimen, pair worker-reward contrasts by seed. Across those regimens, describe a joint horizon change unless lambda-matched controls are also trained. Keep the submitted original StudySpecs immutable. See the [C05 longer-credit qualification](../06_experiments/reward_credit/cosyne27_high_discount_hit_timing_20261012.md).

When allocating a new NEMO2 workspace, check `df` on that exact workspace and
verify a small write/fsync. Workspace-specific capacity reporting can show the
old allocation as full while a new allocation has space. Update the StudySpec's
`workspace_root`, every output/cache path, and `online_spatial_workspace_root`
together; also update Slurm temporary/cache variables, preserve parent provenance,
then validate and regenerate print-only plans. Allocation does not migrate data.

For fixed-DG action-memory studies, explicitly enable
`--save_initial_checkpoint=True` before rendering the launch plan. Use
`python -m hpc_runs.intrmotiv_study.action_memory_audit STUDY BATCH_ROOT --output REPORT`
to check immutable initial/terminal tensors, the declared source, and sensory
learning telemetry. This reuses the source and tensor audit primitives without
requiring an external-task-vector model. A passing mechanics certificate does
not establish improved prediction or physical control.

For shortened qualification runs that retain production identities, use
`python -m hpc_runs.intrmotiv_study.checkpoint_reload` to certify an immutable
copy of each final checkpoint through the real learner initialization path.
For external-reward transfer and declared scratch controls, additionally run
`python -m hpc_runs.intrmotiv_study.transfer_audit STUDY BATCH_ROOT --output REPORT`.
It uses the declared run identities and source-checkpoint SHA-256 to check the
initial transfer, fresh critic, declared DG/BatchNorm plasticity, worker and cue-table
updates, checkpoint progress, and positive-batch external/PPO reward parity.
Version 1.15 distinguishes frozen DG, once-calibrated random DG, BN-only
adaptation, PPO-only, intrinsic-only, and joint DG learning. Declare
`ppo_dg_gradient` and `encoder_grad_coeff` explicitly when unfreezing DG; the
main intrinsic objective remains active unless its coefficient is zero.
Observed gradient routes and changed/fixed tensors must agree with the treatment.
Version 1.15.1 allows only machine-precision effects from the learner's retained
unit-row projection in BN-only controls: already-unit rows, bounded elementwise
and directional differences, fresh Adam state, exactly zero DG moments and no
weight decay. Frozen-DG checks remain bitwise strict. Preserve failed earlier
audits and identify the revised auditor version; do not change submitted studies
to conceal the failure.
An initial checkpoint and source config are required; terminal weights alone
cannot establish initialization. This audit qualifies learning mechanics, not
downstream task success. The [cue-transfer pilot](../06_experiments/environments_transfer/cue_conditioned_reward_transfer_20261104.md)
also matches effective cue inputs and initial policies before comparing task
parameterizations, preserving the source action timing and depth preprocessing.
For DG recruitment with fixed, unshuffled PPO minibatches, test the actual
per-minibatch valid-decision count after generation filtering. A batch-level
fresh-decision threshold can pass while one minibatch has no fresh data. A
compute-node qualification should advance beyond any previous learner failure
point; a `RUNNING` scheduler state alone is insufficient evidence of progress.
The certificate binds model/buffer, optimizer-state and counter restoration to
its checkpoint SHA; DDQN also checks target, replay and publication state.
Version 1.15.2 distinguishes raw dictionary equality from the pinned learner's
actual initialization contract: it loads the optimizer and saved `curr_lr`, then
conditionally reapplies `curr_lr` with group scales. A last minibatch's temporary
valid-sample LR reduction can therefore disappear while Adam moments remain
exact. The certificate reports raw equality as false in that case and requires
the entire expected post-initialization optimizer state to match exactly.
Unexpected LR, group, moment or counter differences fail. Check the versioned
runtime implementation instead of changing training behavior merely to satisfy
raw dictionary equality; this supersedes the earlier recommendation to preserve
the temporary last-step LR at initialization.
Use `evaluation_preflight` on Slurm for each controller family to check fresh-engine
prefix equality, frozen state, privileged-input exclusion, and complete matched
policy/random episodes. Evaluation must disable the training level cache's
unused-seed selection so declared reset seeds remain authoritative and evaluation
does not consume training seeds. Preserve terminal pose via the certified binding.

After collecting a complete shortened spatial schedule, archive its NPZ tree
with a recorded path mapping before production reuses the batch identity; otherwise
the production collector correctly rejects unexpected preflight targets. Keep
checkpoints and all qualification evidence. Require an ordinary manifest-driven
place-field smoke job before release. Both Python submitters and workers must
honor `INTRMOTIV_WORKSPACE_ROOT`; use short workspace-root `tmp/<job>` paths
for multiprocessing sockets, including evaluation workers.

## Analysis completion standard

For every IntrMotiv training study, produce linked **place-field, trajectory,
graph, and control analyses** as part of the standard result. A request to
"analyze the data," "analyze the runs," or "analyze the results" invokes all
four components without requiring the user to name them, unless they explicitly
narrow the scope. Online coverage, losses, goal hits, and other scalar summaries
are interim evidence, even when all training runs have finished.
Schedule the declared checkpoint evaluations during the original study workflow;
when their data become available, finish all four analyses and update the
study's result report and the [experiment index](../06_experiments/README.md).

The completed analysis must include:

| Component | Minimum evidence to inspect and report |
| --- | --- |
| Place fields | Manifest-driven 10k-decision checkpoint maps, including thresholded and pre-threshold views; silence/activity, spatial information, active-only map similarity, peak diversity, mono-field structure, visited-bin support, checkpoint course, and replicated terminal seeds. State the denominator and occupancy limits of each metric. |
| Trajectories | Occupancy and segmented paths from selected representative runs, plus across-condition checkpoint and terminal summaries. Preserve reset/segment boundaries, report visited support, and distinguish policy-driven checkpoint comparisons from a fixed-trajectory drift test. |
| Graphs | Complete available directed-edge support and outcomes, including attempted versus unattempted edges, reliability/connectivity or reachability, and their checkpoint and paired-condition changes. Use consistent scales for representative graph maps. Keep stored confidence, prospective hits, and matched-start intervention success as distinct quantities. |
| Control | For goal-conditioned policies, execute alternative commands from matched starts with frozen checkpoints and a common observation budget. Report commanded versus alternative-command physical arrivals when goals have spatial targets, detector hits separately, action changes, time to arrival or hit, failures and episode censoring, goal exposure, and source/goal coverage. Compare paired seeds and checkpoint ages. Retrospective goal-label shuffles, online hit rates, and graph-edge confidence are not substitutes for executed command interventions. |

Use the StudySpec to select conditions, seeds, and checkpoint ages. Apply the
canonical `collect-spatial` and manifest-driven place-field postprocessors
described below and in the [telemetry guide](reusable_place_field_telemetry.md);
reuse retained snapshots before launching any extra rollouts. Distinguish
online training evidence from frozen-checkpoint evaluation. Put a concise
interpretation, limitations, and direct figure/table links for **each** of the
four components in the result report. Keep bulk NPZs, full plot sets, and
graph-edge tables in the allocated workspace; copy selected readable figures
and lightweight summaries into the vault. Inspect figures at report size.

For conditional hit diagnostics such as `correct_reward_magnitude_mean` and
`correct_elapsed_mean`, do not average per-update means across zero-hit learner
updates. Export metric histories, join each conditional mean with
`intrmotiv/hrl/control/correct_count` at the same step, and use that count as
the weight. Report the summed hit count and distinguish repeated learner-batch
observations from independent matched-start arrival trials. When evaluating
only one checkpoint age from a multi-age telemetry manifest, filter the
generated manifest for postprocessing; keep the submitted StudySpec and its
fingerprint unchanged.

If a component does not apply (for example, no graph module or no commanded
goals), explain why in its section. If a required artifact is missing, identify
the missing input and next action, and keep the analysis status open. Do not
infer a zero graph from absent edge evidence or mark the study analysis complete
from the components that happen to be ready first. Continue pending components
within the authorized task as declared jobs or snapshots finish; do not create
a recurring monitor unless requested.

## Source-of-truth hierarchy

1. The study JSON defines bases, factors, seeds, run names, arguments, metrics,
   contrasts, and telemetry protocol.
2. `StudySpec` validates and expands it. Its SHA-256 fingerprint identifies the
   exact reviewed definition.
3. Sample Factory remains authoritative for generated training commands and
   Slurm submission records.
4. The manifest-driven place-field evaluator remains authoritative for raw
   rollout artifacts and spatial metrics.
5. Batch reports interpret generated outputs; they must not redefine the
   experimental matrix.

Never maintain a second handwritten list of the same runs. Historical scripts
may remain as thin compatibility adapters, as demonstrated by
`hpc_runs/graph_stabilized_recruitment_manifest.py`.

## Study schema

A study declares:

- `schema` and `workflow_version`;
- a stable `study_id`, description, and exact expected run count;
- complete base configurations or an explicitly marked historical
  `supplemental_args` matrix;
- ordered factor levels, including command arguments and human-readable labels;
- paired seeds;
- workspace-only training paths;
- TensorBoard metric names, analysis windows, grouping, and explicit linear
  contrasts;
- the place-field protocol, checkpoint targets, trajectory seed, terminal
  seeds, and manifest metadata.

Factor contrasts are written as explicit weighted cells. A term must select
exactly one row within each declared paired cell. The analyzer fails on an
ambiguous or missing cell instead of silently averaging over an omitted
factor.

`training.mode` has two values:

- `sample_factory`: the specification contains the complete command and can be
  converted directly into a `RunDescription`;
- `supplemental_args`: a historical or transitional specification whose base
  command bundles live elsewhere. The Sample Factory adapter deliberately
  refuses to submit it as a complete study.

New studies should use `sample_factory`.

### Flat tracking identity (1.11.0)

New Sample Factory studies declaring workflow 1.11 or later emit tracking
identity by default. The expanded command records three non-scientific fields
in the saved configuration and W&B config:

- `study_id`: the owning StudySpec;
- `study_condition`: the rendered, seed-independent condition name;
- `study_base`: the declared base configuration.

It also emits exactly one `wandb_tags` value equal to `study_condition`.
Sample Factory stores that list both as the W&B run tags and as
`config.wandb_tags`. Therefore, either `study_condition` or
`config.wandb_tags` provides one flat group per cell, identical across seeds;
use `seed` for paired replicates. Do not add unrelated tags to this generated
field, because W&B groups the complete list rather than its individual items.
These fields do not alter model, environment, optimizer, or controller behavior.

Studies declaring an earlier workflow version retain their commands exactly.
An explicit `training.emit_tracking_identity` boolean can override the
versioned default. Enabling it changes rendered commands and therefore requires
a new StudySpec fingerprint and a fresh print-only review.
Do not edit an already submitted StudySpec merely to add tracking identity;
keep its recorded hash and commands immutable.

If a reusable Python base factory cannot be represented as a complete argument
bundle, `build_run_description(STUDY, experiment_builder=...)` is the supported
extension point. The callback may construct the base command but must preserve
the study-generated names and order. Matrix expansion must not move back into
the adapter.

The machine-readable structural schema is
`hpc_runs/intrmotiv_study/study.schema.json`. Runtime validation remains
authoritative because it also checks Cartesian-product counts, rendered-name
uniqueness, template fields, and workspace containment.

## Standard lifecycle

### 1. Define and validate

Create the study under `hpc_runs/studies/`, then run:

```bash
python -m hpc_runs.intrmotiv_study validate \
  hpc_runs/studies/my_study.study.json

python -m hpc_runs.intrmotiv_study render-runs \
  hpc_runs/studies/my_study.study.json \
  --output /tmp/my_study_runs.json
```

Review the count, unique names, arguments, paths, workflow version, and study
fingerprint. Preserve the rendered plan with the experiment record or NEMO2
submission metadata.

### 2. Connect to Sample Factory

A new NEMO2 experiment module should be only a thin adapter:

```python
from pathlib import Path

from hpc_runs.intrmotiv_study import load_study
from hpc_runs.intrmotiv_study.sample_factory import build_run_description


SPEC = Path(__file__).with_name("my_study.study.json")
STUDY = load_study(SPEC)
RUN_DESCRIPTION = build_run_description(STUDY)
```

Use the established launcher for print-only review and submission exactly as
described in [the NEMO2 batch guide](../hpc_runs/BATCH_SUBMISSION.md). The workflow package does not call `sbatch`
for training and does not replace `jobs.tsv`, `submission.json`, or
`scancel.sh`.

If the fingerprint changes after print-only review, repeat the review before
submission.

Audit either the print-only or submitted launcher manifest against the same
study. Add `--submitted` after a real submission to require numeric job IDs and
`submitted` status for every row:

```bash
python -m hpc_runs.intrmotiv_study audit-submission \
  hpc_runs/studies/my_study.study.json WORKDIR/jobs.tsv --submitted \
  --output WORKDIR/study_audit.json
```

The audit requires the exact run matrix, study arguments in every generated
command, matching `--experiment` names, unique job IDs, and workspace-only
training and Slurm paths.

Version 1.15.3 additionally checks explicit DMLab cache, W&B and spatial
workspace arguments and rejects parent traversal in writable paths. These
checks are lexical; before remote submission, resolve symlinks and verify
every generated script's temporary/cache/log environment on that host.
Read-only checkpoint paths may remain in historical allocations.

When synchronizing, compare file hashes and inspect code differences as well
as version strings. The November action-memory preparation found runtime-only
graph-export/discovery options beside older checkpoint restoration logic.
Release 1.15.3 reconciles those options with canonical scheduled-LR auditing;
the default excludes generated analysis directories, with explicit `legacy`
discovery retained for historical diagnostics.

For a shortened training preflight, validate all coupled cadence constraints,
not only the shortened frame target. Also check that the spatial artifact window, measured in observations,
can fill within the horizon divided by frameskip; otherwise snapshots remain
pending even after their target frame. The stored-state 262k-frame trial exposed
this with the inherited 100k-observation window. Use an explicitly declared
short-trial window or a sufficiently long horizon. In particular, an online-spatial snapshot
maximum must be at least one snapshot interval and divisible by that interval;
override the interval together with the maximum when the production cadence is
longer than the smoke run. Rerun a failed preflight in a new batch/output
namespace so incomplete event files or configs cannot be mistaken for the
corrected run. A strict legacy-checkpoint smoke should instantiate the model and
advance frames; print-only argument validation cannot exercise state-dict
compatibility.

### 3. Collect and analyze online metrics

From the NEMO2 source checkout:

```bash
python -m hpc_runs.intrmotiv_study collect-online \
  hpc_runs/studies/my_study.study.json \
  /work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/MY_BATCH \
  /work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/analysis/MY_ANALYSIS
```

Use `--window-low` and `--window-high` together for a synchronized window.
Without them, each run uses its declared terminal window.
TensorBoard histories are loaded with a bounded thread pool; set
`analysis.max_workers` in the study when the default of four is inappropriate
for the filesystem or event volume.

When one StudySpec is launched into separate CPU and GPU batch roots, make a
workspace-resident analysis directory with one symlink per declared run name,
pointing directly to the nested `00_RUN` directory that contains `.summary/0`.
Point `collect-online` at that directory. A symlink to the outer `RUN_`
container does not expose the expected summary path to the collector. Record
the actual batch roots and symlink mapping in the analysis report.

Standard outputs are:

- `per_run.csv`;
- `condition_summary.csv`;
- `paired_contrasts.csv`;
- `paired_contrast_summary.csv`;
- `analysis_manifest.json`, including schema, version, and study fingerprint.

`analyze-csv` applies the same validation and statistics to an existing
standardized `per_run.csv`. It requires exactly one row for every declared run.

For prediction metrics with possible nonfinite forecasts, the shared Python
APIs `summarize_records` and `linear_contrasts` support
`require_complete=True` from workflow 1.18.0. They retain expected and missing
replicate counts and leave aggregate moments undefined when any declared
replicate is unavailable. Callers must still materialize the complete cohort;
this option cannot infer records absent from its input. Existing callers keep
their default finite-subset behavior.

The action-transport adapter `hpc_runs/ca3_action_transport_analysis.py` verifies
all declared reports and the canonical terminal checkpoint manifest before
using this mode. Common-data comparisons require identical panel and encoded
sensory hashes. Active-event and coordinate errors use their actual support,
and uncertainty resamples learning seeds. Own-policy results remain a separate
data regime. Deploy and qualify analysis changes in a separate source release;
never change a submitted training StudySpec to adopt a newer analysis version.

### Reusable scalar histories (1.10.1)

Add `--export-histories --loader-backend process` when learning curves or multiple
windows are needed. The collector writes one `histories/<run>.csv` with every
selected event (`tag`, `step`, `wall_time`, `value`) plus input event-file paths,
sizes and modification times. Export disables scalar reservoir sampling. Keep
repeated steps and choose any subsequent aggregation explicitly. The collection
manifest records the executor override and export path; the original StudySpec
and training fingerprint remain unchanged. This avoids rereading TensorBoard for
plots, but is not yet an automatic resumable input cache or a tamper-proof digest
of the source event files.

### Latest shared-step comparisons (1.7.0)

Optional `analysis.loader_backend: "process"` in locally staged 1.8.0 uses
spawned workers bounded by `analysis.max_workers`; the default is `"thread"`.
The CLI reports each finished run, and the manifest records the backend.
A September 11 full-batch threaded scan remained at one CPU after about 30
minutes and was stopped without results. Process loading addresses Python
thread contention, but full-batch speedup is unmeasured. Forty-three focused
tests pass locally, including real-event backend equivalence; deploy and test
on NEMO2 before use. Changing this study analysis option requires the usual
fingerprint preservation, print-only review, and submission audit.


Directory discovery in 1.7.1 recognizes `RUN_/00_RUN` as a launcher container
and one actual experiment when the container has no experiment payload. It
still rejects genuine duplicate runs. This fixes the DG-capacity batch's 27
false duplicate matches; 41 canonical/common-window/study tests passed locally
and on NEMO2.

Before a multi-gigabyte `--latest-common` scan for a new study, verify declared
tags against enough initial events to include episode and online-spatial
summaries (the first few batches are insufficient). In the DG-capacity study,
graph summaries use `intrmotiv/hrl/summary/…`, and the across-arm replay check
is `intrmotiv/hrl/behavior_replay_mismatch`; the memory-only replay tag is absent
in worker-only runs. Group by both base arm and capacity. Correcting these
analysis declarations changes the StudySpec fingerprint, so preserve the
launch fingerprint, regenerate print-only rows, and audit them against the
original submission to prove training commands are unchanged.

Failed strict scans currently wait for other threaded loads and discard their
histories. This caused expensive repeat reads during the September 11 interim
analysis. A future general improvement should validate tag coverage early and
cache selected histories with event-file provenance, while preserving exact
common-window semantics; do not recreate event readers in each report.

For repeated “check again at the latest steps” requests, use:

```bash
python -m hpc_runs.intrmotiv_study collect-online \
  hpc_runs/studies/fixed_reward_transfer_repeat8.study.json \
  /work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/intrmotiv_fixed_reward_transfer_repeat8_20260910 \
  /work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/analysis/frt8_latest_comparison \
  --latest-common
```

The high endpoint is the minimum latest event step across all declared runs'
step and metric histories. The low endpoint is `max(0, high - terminal_width)`.
For this study the width is 10M environment frames. This is global environment
progress, not optimizer updates or wall time. The command rejects a simultaneous
explicit window, missing required histories, and empty/nonfinite window means.
It retains all scalar events in this mode (no reservoir sampling), loads each
event directory once, and retains only the declared histories for aggregation.
The resulting means remain event-sample means, as in the existing collector.

`per_run.csv` records each run's actual maximum and the exact common window;
`analysis_manifest.json` records collection mode, step tag, scalar sampling,
schema, workflow version and StudySpec SHA-256. Use a new output directory for
each snapshot that must be preserved. For condition-level interpretation, use
StudySpec condition/base identities and pair seeds against the declared control;
check the study's `analysis.group_by` before interpreting `condition_summary.csv`
(an empty list means an overall summary).

Reusable lesson: the previous transfer check read all 21 histories twice to
first discover endpoints and then collect a fixed window. This repeated I/O and
parsing took minutes and sampled long histories under the old scalar cap.
Prefer the single-pass common-window option; use recorded TensorBoard event
steps, not checkpoint filenames or W&B run ordering, as the alignment evidence.
A shared endpoint does not establish convergence or account for pretraining cost.

### 3a. Collect compact online spatial snapshots

On NEMO2, invoke the documented training/analysis interpreter directly:
`/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python`. The login default Python
may lack NumPy; `dmlab0` uses Python 3.8 and cannot import this workflow.
For late-training outlier audits, screen cached per-run metrics first, then
validate candidates with these longer snapshots. Keep latest-10k W&B scalars
separate from latest-100k snapshot metrics, and inspect selected maps: many
unique peak bins or a high single-field fraction can still describe several
units concentrated in one region. See the
[2026-09-08 outlier audit](../06_experiments/syntheses/late_training_outliers_20260908.md).

Training stores scalar-only W&B monitoring over the latest 10k samples plus
compressed latest-100k behavior snapshots at 5M, 25M, 50M, 75M, and 100M
frames. In addition to aligned raw
behavior data, new v1 snapshots cache evaluator-compatible maps, multilevel
field components, complete available graph buffers, prospective edge outcomes,
and deterministic graph diagnostics. Analyze them without rendering the full
batch:

Before submitting a study, match `telemetry.online_spatial_target_frames` to
the training argument `--online_spatial_snapshot_targets` when it overrides the
standard target list. The collector validates snapshot identities against the
StudySpec and rejects a correctly written but undeclared target. Preserve the
submitted StudySpec unchanged; if a historical study omitted the declaration,
use a separately fingerprinted analysis-only copy and record both hashes.

```bash
python -m hpc_runs.intrmotiv_study collect-spatial \
  hpc_runs/studies/my_study.study.json \
  /work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/analysis/online_spatial/MY_BATCH \
  /work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/analysis/MY_SPATIAL_ANALYSIS
```

On a crowded NEMO2 login node, set `OPENBLAS_NUM_THREADS=1`,
`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `NUMEXPR_NUM_THREADS=1` before
starting analysis. The 75M source-distance spatial collection otherwise failed
during NumPy import when OpenBLAS attempted 60 threads; the identical command
completed with those limits. This affects analysis process resources, not the
saved snapshots or training settings.

The default is CSV-only and writes `per_snapshot.csv`,
`snapshot_inventory.csv`, `condition_summary.csv`, `seed_summary.csv`, and an
`analysis_manifest.json` containing workflow version, study SHA-256,
completeness, and exact paths. Add `--require-complete` for a final batch audit.

Figures require explicit exact run names; optional targets restrict them
further:

```bash
python -m hpc_runs.intrmotiv_study collect-spatial STUDY SNAPSHOT_ROOT OUTPUT_DIR \
  --plot-run GSR_C05_D4_H5K_S99 --plot-target 25000000
```

This renders paginated thresholded-DG contact sheets and a segmented
occupancy/trajectory panel under `OUTPUT_DIR/figures/`. It never uploads them.
The controlled manifest-driven checkpoint rollout remains the authoritative
scientific place-field and map-stability evaluation.

Add `--include-details` to write `per_unit.csv`, `per_field.csv`, and
`graph_edge.csv`. Cached maps and graph scores are validated against raw/map
and graph-buffer recomputation before those tables are accepted; no DMLab
rollout is run. Older v1 snapshots without optional cached details remain
loadable and their spatial details are recomputed from the retained raw arrays.

### Standard atlas figures (`segmented-atlas/v1`, workflow 1.9.0)

Use the shared functions in `hpc_runs/intrmotiv_study/spatial.py` for online
snapshot atlases. Batch adapters should only select declared runs/checkpoints,
provide human-readable condition/seed/frame titles, and assemble links. Do not
copy the plotting code into a new batch script. Existing historical exports
are not silently reinterpreted; record the figure-style version on regeneration.

| Figure | Standard encoding |
|---|---|
| Place fields | All allocated units, including silence; 16 per page; activity divided by each unit's own peak; fixed 0–1 color scale; gray unvisited; silence labeled explicitly. |
| Occupancy + trajectories | Original Navigation8-style colored independent segments, start circles, end crosses, and sparse heading arrows. Colors distinguish fragments in storage order, not speed, elapsed time, or a common episode. Occupancy uses observation counts with its own labeled scale. |
| Individual segments | Up to four non-singleton fragments selected at evenly spaced indices; no behavior-based selection; full common arena bounds; green start circle and orange end cross. |
| Directed graph outcomes | Source rows, target columns; prospective hits/attempts on fixed 0–1 scale; unattempted masked gray; include all attempted edges, not just reliable ones. Missing graph evidence is not a zero graph. |

Entry points: `render_place_field_contact_sheets`, `render_occupancy_trajectory`,
`render_trajectory_segments`, and `render_graph_outcomes`. Common scalable fonts,
PNG/PDF exports, coordinate units, and explicit colorbar meanings are mandatory.
Trajectory fragments are split at segment-ID changes and terminal flags; never
join repeated IDs across separate storage spans. Batched line/scatter artists
preserve the preferred colored style without thousands of plotting calls.

Normalize field shape explicitly: the old canonical contact-sheet implementation
independently autoscaled panels while showing only the final panel's colorbar.
The new shared 0–1 scale fixes that ambiguity; it is not an amplitude comparison.
Offline pre-threshold maps retain their own signed/absolute interpretation and
must not be passed through thresholded peak-normalization without disclosure.

Tests: `python -m unittest hpc_runs.test_atlas_figures
hpc_runs.test_spatial_target_declarations hpc_runs.test_intrmotiv_study`.
Run them locally and in the isolated NEMO2 analysis copy before regeneration.
Include both reference fixtures (`graph_stabilized_recruitment.study.json` and
`ca3_memory_novelty_goal.study.json`) and `graph_stabilized_recruitment_manifest.py`
when staging that suite. All 38 tests passed locally and remotely for CPU2048.
CPU2048's thin adapter is `06_experiments/render_cpu2048_analysis.py`; reuse
the original collected tables/spec copies so a style-only rerender does not
silently change the comparison checkpoint or included seeds.

### 4. Generate place-field telemetry manifests

After the required checkpoints exist, run from the authoritative NEMO2
checkout so `build_place_field_sweep.py` is importable:

```bash
python -m hpc_runs.intrmotiv_study render-telemetry \
  hpc_runs/studies/my_study.study.json \
  /work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/MY_BATCH \
  /work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/analysis/MY_TELEMETRY
```

This discovers each declared run by exact name, reuses the authoritative
checkpoint selector, enforces workspace paths, and writes:

- `analysis_manifest.tsv`;
- `trajectory_manifest.tsv`;
- `intervention_manifest.tsv` when the study declares the compatible
  `target-control-intervention-v1` protocol;
- `study_manifest.json` with the study fingerprint.

Since 1.5.0, `telemetry.intervention.where` can select an exact subset using
RunSpec context (for example `{"cell_control": "goal"}`). Unknown fields and
empty selections fail. The selected checkpoint is included for every selected
seed, independently of the smaller ordinary place-field seed subset. Omitting
`where` preserves all-run intervention behavior. This avoids duplicate run lists
and ensures extra goal-probe seeds use the same checkpoint inventory.

Since 1.6.0, `telemetry.intervention.target_frames` may contain multiple sorted,
unique positive frame targets. The manifest requires exactly one row per
selected condition, seed, and target. Test manifest generation with a synthetic
checkpoint inventory before training: study expansion alone cannot demonstrate
that a new telemetry protocol is executable. The DG-capacity study exercises
all 27 runs at both 75M and 300M, producing 54 intervention rows.

Then use `evaluation/submit_place_field_sweep.py` for its required print-only
preflight and ordinary-job production submission. Postprocess with the existing
summarizer, manifest analyzer, trajectory plotter, and stability tool documented
in `reusable_place_field_telemetry.md`.

For historical field-map replay, verify the effective evaluation level in the
archived job log as well as the training config. The current evaluator preserves
the saved `env`; earlier evaluators could override a saved `fixedlength` level
with the nonfixed version. If they differ, use a separate immutable evaluation
config sidecar and manifest, record the single changed field, and compare maps
only under the same effective level. A command-line parser bootstrap `--env`
does not override the saved config in the current evaluator.

### Weights-only transfer runtime gates

Validate the actual source config against the destination's frame repeat and
ordered action interface before launching. Compatible tensor dimensions do not
establish compatible control semantics. For a timing-only rerun, compare every
expanded command against its parent, allowing only the declared timing and
namespace changes. `hpc_runs/audit_fixed_reward_transfer_preflight.py` derives
repeat from RunSpec and supports source-interface checks for the repeat-8
transfer study.

For a StudySpec that initializes selected modules from an older checkpoint,
hash the declared source checkpoints and run one ordinary-job preflight per
design cell before production. The preflight must exercise the actual launcher
and old checkpoint format, check the declared load scope, and compare terminal
tensors exactly for every frozen module. Freezing a normalization layer includes
its running statistics; setting only its parameters to `requires_grad=False` is
insufficient when the module remains in training mode.

Do not assume a frame-zero checkpoint exists. If the backend first saves after
training has begun, verify selective initialization and fresh excluded modules
with focused tests and explicit runtime load logs, then use terminal checkpoints
only for properties that must remain invariant. Record this limitation in the
study report rather than treating a tuned terminal tensor as evidence of its
initial value.

## Extending the standard

When a later task needs another repeated capability:

1. check this package and guide first;
2. add a general component here with focused tests;
3. make new fields optional when the old interpretation is unchanged;
4. bump the implementation minor version for a compatible feature or patch
   version for a fix;
5. update `LATEST.md`, `version.py`, this guide, and a real reference study;
6. retain existing artifact meanings and study-file validity.

A study authored against an older compatible 1.x implementation remains
loadable. A study requiring a newer implementation, or one with a different
major workflow version, is rejected rather than partially interpreted.

Study-specific visualization or causal analysis may remain outside the package,
but it should consume standardized CSV/NPZ outputs and must not reimplement
run discovery, checkpoint selection, path validation, or basic aggregation.

Create a separate workflow only when the study cannot reasonably preserve the
v1 run, analysis, or telemetry contracts. Record the concrete incompatibility
and either add a versioned adapter or introduce a new schema with migration
notes. “This batch is unusual” is not by itself sufficient reason to fork the
core.

## Current boundaries

### Direct GPU workstation profiling (2026-09-14)

G500 uses ordinary processes, not Slurm. The resource profiler under
`hpc_runs/hosts/g500/` consumes a validated StudySpec and exact RunSpec, records
all profiling overrides separately, samples host resources, and requires real
completed learner frames. Scientific studies remain canonical. Resource
profiles are not scientific preflight substitutes. See the
[G500 qualification record](../06_experiments/dg_representation/dg_neighborhood_g500_20260914.md)
for current evidence and the pending compatible direct-process audit adapter.
This adds no StudySpec schema or package-version change.

### Future graph-planning runtime prerequisite (2026-09-11)

Before the next new batch using topological/waypoint planning, incorporate the
[validated graph-planning optimization](graph_planning_optimization_20260911.md)
into that batch's source checkout and rerun its focused tests. It is currently
staged, not deployed to the active DG-capacity batch. Preserve the source
revision/diff in the ordinary print-only review and measure end-to-end FPS in
the usual Slurm preflight; synthetic graph-function timings are not training
throughput measurements. This source-only optimization does not change the
StudySpec or workflow contract.

Cache derived graph quantities by their actual effective inputs: current
policy synchronization may bypass tensor mutation counters. Check exact
selection and recurrent-state equivalence against archived source, including
graph updates and checkpoint reloads. For FPS diagnosis, inspect 60-/300-second
rates and cumulative frames; 10-second rates can read zero between learner
counter updates.

Version 1.x standardizes definition, collection, analysis, and telemetry
planning. Slurm submission, monitoring, cancellation, and raw place-field
execution intentionally remain with the established launchers. Generic figure
recipes and automated report/index assembly are suitable next components, but
scientific conclusions should continue to require explicit review.

### Goal-conditioned memory deployment lessons (2026-09-10)

Once a command affects recurrent writes, force it before the core during both
learner replay and interventions. A decoder-only override tests a different
policy. Keep canonical detection separate, and verify alternate commands from
identical observations and recurrent starts. Reuse the observation-panel and
matched-command evaluators; the real DMLab smoke passed on an ordinary Slurm job.

Explicit frame-zero checkpoints must be requested. Fresh IntrMotiv runs now
default to the eight-point frame milestone schedule; rolling and wall-clock
saves do not guarantee that inventory. The runtime supports
`save_initial_checkpoint` and `checkpoint_frame_targets`.
Save each target at the first learner batch crossing it, preserving actual frame
counts in standard milestone filenames. Resume does not backfill earlier targets.

For stored-replay controllers, distinguish restart state from evaluation state.
Only one atomic rolling restart checkpoint should contain the physical replay.
Milestones and best checkpoints are evaluation artifacts and must omit replay,
declare `replay_included=False`, and reject training resume. This avoids copying
several GiB of replay into every scientific target while preserving exact resume
from the rolling checkpoint. Submission review must budget that full restart
checkpoint separately from lightweight evaluation checkpoints.

Check telemetry aliases before interpreting an absent audit signal: validation
success is `intrmotiv/hrl/validation/success_rate`, while waypoint routing remains
a raw `train/hrl_planning_waypoint_navigation_fraction` tag. Use initial/terminal
tensor comparisons to verify frozen visual trunks including normalization buffers.

For a time-limited preflight resume, check the telemetry ring as well as the
checkpoint. The current ring is not checkpointed. A retained-100k snapshot at
repeat 4 needs at least 400k fresh valid frames after resume; resuming too close
to a snapshot/terminal target may leave that artifact pending even when the
model reaches its frame target. Preserve old logs and checkpoint hashes when
requeueing, and inspect the actual runner's timer semantics rather than assuming
wall-clock progress is restored with optimizer/model state.

### Recurrent off-policy preflight lessons (2026-09-11)

Derive preflight length from aggregate decisions and all delayed cadences.
With 16,384 warmup decisions, one update per 64 decisions, and a target copy
every 1,000 updates, a 250k-frame/repeat-4 preflight cannot reach the first copy.
The DDQN diagnostic uses 500k frames and checks physical resets separately.

Keep multiprocessing TMPDIR paths short while staying inside the allocated
workspace. The first isolated DDQN jobs (8055861/8055862) failed at forkserver
startup with `AF_UNIX path too long`; `/work/classic/fr_xl1014-train/tmp/ddqn_JOBID`
leaves room for Python's generated socket suffix. Preserve the failed artifacts
and use a new run namespace after corrections.

When deploying canonical tests into an isolated runtime, include their reference
StudySpecs. A missing `graph_stabilized_recruitment.study.json` caused fixture
errors on the initial copy; the unchanged tests passed after copying fixtures.
Use the [DDQN batch record](../06_experiments/controllers/intrmotiv_ddqn_her_implementation_20260911.md)
for exact source, tests, manifests, and the distinction between frozen-reference
control and future adaptive-DG work.

The DDQN production startup records subsequently measured about 0.123–0.127 s
for prefix reconstruction plus batch preparation and 0.020–0.031 s for the
learner update. Future optimization should batch independent prefix histories,
verify full-history and target-network equivalence, and measure the same
components again. This is a measured infrastructure bottleneck, not evidence
that the scientific loss should change; do not patch active jobs mid-comparison.

### Full-system replay qualification (2026-09-12)

Before finite actor-history qualification, check SF's
`decorrelate_envs_on_one_worker`: its startup random-action walk happens before
inference sees any observations. The first full-system controller preflight
correctly failed with `Actor history missing at non-reset decision`. Use the
existing switch set to `False` consistently across comparison arms when the
contract requires the first policy decision at a physical reset; retain ordinary
worker startup delays. Record this explicit startup difference in StudySpec and
parent-delta classification. Do not weaken the missing-history check or silently
clear memory. Preserve failed artifacts and use a fresh batch namespace.

For isolated checkouts, inspect the rendered Slurm script, not only its command
arguments: the historical template hardcoded the original source directory.
`SLURM_SUBMIT_DIR` keeps execution in the reviewed checkout when the canonical
launcher is invoked from that root. Keep multiprocessing TMPDIR short and under
the allocated workspace. NEMO2 lacks `rg`; after that discovery use `grep` for
remote logs instead of repeatedly retrying ripgrep.

Profile full requested replay updates including backward before claiming batching
is faster. The full-system 256-position waypoint test spent most CPU time copying
and zeroing gradient tensors. One indexed history gather and internal 16-history
batches reduced measured cost without changing the 256-position mean loss or
optimizer clock. This is a desktop measurement; the 2M Slurm gate must establish
actual cluster throughput and HER overhead. Preserve plain/tensor replay
checkpoint serialization for the established weights-only place-field loader.

For controller runtime audits, call the established evaluator's
`place_fields.load_checkpoint_dict`. Bare PyTorch `weights_only=True` rejects
original PPO NumPy scalar metadata after best-performance reporting starts;
the existing loader already has the narrowly scoped allowlist. Check live
counters and required frame completion before repeatedly loading large replay
checkpoints. A zero HER count before the manager has any active landmarks or
positive option budgets is an unmet qualification gate, not by itself a replay
transport bug. Confirm both context labels and fresh DG parameter changes before
changing the scientific objective.

## Controller qualification lessons (2026-09-12)

Use both Slurm log streams and generic exception/traceback detection: a crashed
learner can leave the enclosing job RUNNING, and a fixed exception-name list
misses `torch.OutOfMemoryError`. Long replay searches must select compatible
examples under no-grad before constructing the fixed TD batch, otherwise one
accepted example can retain each large candidate batch's backward graph.
Reuse SF's existing heartbeat signal at completed-work boundaries for long
controller transactions; do not disable the watchdog or send unconditional
background heartbeats that could hide a blocked operation.

A checkpoint's learner-init equality certificate should be bound to its immutable
file SHA and include PPO too. Completed bounded PPO runs need exact reload proof,
not extra training past their horizon. SF's worker SIGINT handlers and
`LearnerWorker.on_stop` provide the controlled full-checkpoint shutdown path;
verify that path and exact reload evidence before maintenance. The worked record
is `06_experiments/controllers/intrmotiv_full_system_controller_20260912.md`.

The first real `render-telemetry` qualification exposed legacy hardcoded
checkpoint targets. Version 1.8.1 passes StudySpec targets into the existing
selector, preserving legacy defaults. Test the actual runtime bridge, not only
manifest construction from a fabricated inventory. In isolated source checkouts,
the evaluator shell must resolve its own source and put that root on PYTHONPATH.
Safe private mmap reduces CPU audit RSS for replay-bearing checkpoints, but
Python metadata parsing still dominated the measured load time (50–55 seconds);
avoid repeating full checkpoint audits when compact counters suffice.

### Replay batching qualification lesson (2026-09-12)

Profile a restored real checkpoint before changing replay execution. GPU gate
8057321 showed discarded history assembly and repeated manager reachability
work dominated neural execution. Early current-label screening may accelerate
candidate search, but keep the original batch geometry for main/HER gradients
and target values: changing GPU batch shapes can perturb float32 outputs.
Require exact rejection/event/boundary labels, then compare model, optimizer,
main/HER RNG and update clocks after complete transactions from the same
checkpoint. Gate 8057324 demonstrated bitwise-identical states and a 2.23×
speedup. This is stronger evidence than relaxing forward-value tolerances.
Use the existing SF graceful stop/save path for deployment, wait for all old
jobs to terminate, capture immutable full-state baselines, and reuse canonical
print-only/audit plus `resume_slurm_submission.py`; never mutate active source.

### Exact graph optimizations

Before profiling graph-heavy controller reconstruction, check whether a helper
recomputes reachability per candidate edge. For a fixed directed graph, adding
$(u,v)$ connects the old predecessors of $u$ to the old successors of $v$;
subtract already reachable pairs. Reuse one reflexive transitive closure across
all candidates in that selector call. Validate against an independent BFS oracle
on cyclic and acyclic graphs, then compare complete optimizer transactions,
including model buffers and RNG states. The 2026-09-12 qualification passed
373 runtime tests and bitwise GPU transaction parity, reducing its three-update
profile from 55.00 to 28.42 seconds. Keep active source immutable and reuse the
existing checkpoint-preserving restart and submission audit workflow.

### Controller reconstruction and optimizer ownership gates

Two R4 failures on 2026-09-12 require stronger controller qualification. First,
fixed parameters and normalization do not guarantee identical discrete DG
labels when encoder batch geometry changes. Regrouped examples reproduced a
recognition mismatch at a saved checkpoint. Fixed 256-row encoder chunks for
both screening and history reconstruction eliminated the mismatch across
13,824 selected positions. Reuse Sample Factory observation preparation and
the original encoder; discard repeated-row padding outputs, and never loosen
recognition thresholds to hide a numerical inconsistency.

Second, a detached slice of a concatenated output can still produce zero
gradients in an upstream parameter. Adam then advances that parameter through
existing momentum. Test ownership with nonzero optimizer history: STOP replay
must leave DG parameters **and optimizer state** unchanged; fresh DG-only steps
must leave controller parameters and optimizer state unchanged. Bind detached
DG parameters at the private replay functional-call boundary, and suspend
non-DG parameter gradients during the fresh DG-only transaction, restoring
original flags afterward. The parent PPO path remains unchanged. Inspect actual
Adam step counts in checkpoint/runtime audits, not only declared update counters.
Retire contaminated preflights and qualify the corrected system from fresh state.
GPU gate 8057345 passed 101 complete updates and a target refresh with unchanged
STOP DG parameters and online buffers; three-parent fresh-step checks preserved
DG weights, normalization buffers and Adam updates exactly.

## Direct GPU workstation execution (G500, experimental adapter)

`python -m hpc_runs.intrmotiv_study.direct STUDY --source SOURCE --gpus 0 1 0 1`
prints a StudySpec-derived direct Sample Factory manifest. Repeated GPU indices
specify multiple slots on one GPU. Pass the printed manifest SHA to
`--execute SHA` after review. The adapter retains workflow/schema 1.8.1/v1
contracts and is deployed only to the isolated G500 DG checkout; NEMO execution
continues to use its established Slurm backend.

The adapter records source and study fingerprints, exact arguments, physical
GPU assignments, PID/create-time, real exit status, W&B links and host resource
samples under `output_root/direct_execution/`. It requires online W&B, rejects
implicit resume or duplicate starts, waits for RAM/GPU headroom and blocks queued
runs after failure. It checks completed frame counts as well as process exit;
Sample Factory's generic process launcher return code alone is insufficient.
Credentials are passed over SSH stdin by `hpc_runs/hosts/g500/launch_study.py`,
then inherited through the environment; never print or persist them.

Focused checks: `python -m pytest -q hpc_runs/intrmotiv_study/test_direct.py
hpc_runs/hosts/g500/test_profile_training.py` (7 passed). The resource callback
currently uses the G500 profiler's Linux/NVIDIA probe; generalizing host admission
is deferred until a second direct-execution host needs it. See the
[active DG launch record](../06_experiments/dg_representation/dg_neighborhood_g500_20260914.md)
for the scientific gate, current paths, and recovery rules.


## Fixed-geometry studies (1.10)

Keep map seed separate from learner and episode seeds. A verified archive owns
entity layers, SHA-256, accessible masks, bounds, spawn cells, and geometry
statistics; `geometry.py` derives these from the actual Lua-generated map.
Runtime reset checks the full map hash and strips the geometry observation.
`runfiles.py` stages release-specific scripts without modifying installed assets.
Use short native map names: full SHA filenames can overflow Q3Map's legacy
buffers. Keep the full hash in cache namespaces and artifact metadata.

Raw coverage metrics retain their historical meaning. Additional episode metrics
normalize unique accessible cells and decision-weighted coverage AUC by the
verified accessible area. Missing terminal poses hold the last coverage value;
invalid-pose counts are reported. The optional geometry mask is `[y,x]` even in
offline artifacts, whose historical rate maps are `[x,y,unit]`; explicitly
transpose before combining them. Online detail maps use `[y,x,unit]`.
`geometry_field_components_half_peak` uses unsmoothed occupied floor and
four-neighbor connectivity, separately from historical smoothed metrics.

Real-engine gates must recreate the Lab for exact observation/prefix comparisons,
matching the existing causal evaluator. Same-instance episode resets can retain
renderer animation history despite matching spawn poses. Check geometry across
ordinary resets separately. Never relax the exact-start causal gate.

The place-field submission tool supports `--coverage-episodes 100` and optional
`--random-coverage`; its existing ordinary-job worker passes these through.
Select terminal SAT rows for the nine random controls and terminal non-SAT rows
for policy-only episodes, using StudySpec identity, never run-name parsing.
Qualify a complete episode and frozen model/graph state before production.
