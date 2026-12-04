# Reusable DG Place-Field Telemetry

## Purpose

**Interpretation check, 2026-09-10:** the canonical `_spatial_information`
returns `sum(p * rate * log2(rate / mean_rate))`, retaining an activity-amplitude
factor. It is not normalized bits per activation; multiplying a unit's activity
by a positive constant multiplies this score by that constant. Preserve the
existing metric contract and call it an amplitude-weighted spatial score when
comparing gains/gates. A future normalized metric must be added compatibly,
with unit-level mean activity and gain-scaling tests. Also distinguish latest-10k
W&B summaries from retained-100k snapshots, and verify paired-seed assertions
against saved numbers. See the [technical briefing and concrete discrepancies](../06_experiments/syntheses/02_architectures_losses_place_fields_trajectories_and_graphs_20260910.md).

This is the standard offline workflow for diagnosing whether IntrMotiv DG
units form active, spatially distributed, and reasonably stable receptive
fields. Use it across flat, HRL, manager, loss, threshold, and update-schedule
variants instead of writing batch-specific `enjoy` scripts.

The [analysis completion standard](standardized_study_workflow.md#analysis-completion-standard)
requires place-field, trajectory, graph, **and goal-control** sections in every
IntrMotiv training-study result. Run this manifest-driven field protocol,
inspect segmented occupancy/trajectories, collect the available directed-graph
evidence, and execute matched-command interventions for goal-conditioned
policies. A completed field sweep alone does not close the study analysis;
record a genuinely inapplicable component or missing artifact explicitly and
keep pending work visible until it is resolved.

## Landmark-aware optional contract (workflow 1.12.0)

Geometry v2 snapshots may add cue IDs/types, wall cells and orientations,
adjacent accessible cells, rendered flags, cue-layout seed/hash, and fixed
asset identifiers. These are privileged evaluation fields: the environment
wrapper verifies native Lua geometry and cue manifests, captures pose for
telemetry, and removes all three before policy normalization. Geometry v1
snapshots and evaluators remain valid.

For cue-aware maps, `collect-spatial --include-details` writes a
`cue_assignment.csv` that uses a one-to-one minimum traversable-geodesic
assignment. It preserves unmatched cues and active DG units. Summaries include
visited cue-adjacent fraction, active-unit nearest-cue distance, raw coverage
of all reserved sites, capacity-normalized coverage using
$\min(20,\text{active DG units},\text{visited cues})$, and separate decal and
colored-wall results. A neutral control retains the same reserved sites but
marks every cue unrendered, allowing physical-site comparisons without
claiming replicated cue causality from a single learner seed.
For a later cue-position question, first inspect the saved `per_snapshot.csv`
and `cue_assignment.csv` together with the fixed map archive. The assignment
already records visited sites, cue type, matched unit, and geodesic peak
distance; count only `within_one_cell` rows whose `cue_visited` is true, or use
the canonical `cue_peak_match_count`. The rich and neutral layout hashes differ
because rendering differs, so compare cue IDs and physical floor/wall positions
rather than requiring equal layout hashes. Render selected retained NPZs only
when field shapes are needed; this avoids another DMLab evaluation.

Occupancy, trajectory, and field figures overlay cue identity and type on top
of the existing wall layer. Do not infer cue coding from proximity alone:
report silence, spatial information, map similarity, distinct peaks, visitation,
distance, and assignment together. In particular, a 20-site maze intentionally
exceeds an F16 DG, so one-unit-per-cue is not an acceptance condition.

The workflow separates four questions:

1. **Activity:** do DG units cross threshold during a sufficiently long probe?
2. **Selectivity:** do active units carry spatial information?
3. **Diversity:** do different units peak in different parts of the map?
4. **Stability:** do field maps persist across checkpoints on shared occupancy?

Online minibatch density and usage entropy cannot answer these questions. A
policy can have healthy online DG activity while all units respond to the same
few locations.

Training has two privileged-pose monitoring paths. Episode coverage/viewpoint
metrics consume `(x, y, yaw)` from `info`. Compact online spatial telemetry
stores the exact behavior-time pose and thresholded DG activity in a bounded
learner-side latest-100k ring buffer. W&B scalars use only the latest 10k
samples so monitoring remains responsive, while milestone maps and artifacts
use the complete 100k window. The pose key is removed before device
conversion, normalization, encoder calls, and policy calls; it cannot affect
actions, rewards, or gradients. W&B receives grouped scalars only.

At 5M, 25M, 50M, 75M, and 100M frames, each policy atomically writes one
compressed `intrmotiv/online-spatial/v1` NPZ under the workspace analysis root.
Snapshots contain pose, thresholded DG activity, actions, terminal flags,
segment IDs, policy versions, cadence metadata, evaluator-compatible maps,
multilevel place-field diagnostics, and available controllability/recruitment
graph buffers and diagnostics. They deliberately exclude RGB, recurrent state,
continuous pre-threshold logits, and model parameters. Resumes begin at the
next target strictly after the restored frame and never backfill or overwrite
valid files.

At 16 DG units, a full snapshot is expected to occupy roughly 1--1.5 MB after
compression and the in-memory ring buffer roughly 10 MB per policy. The ring
buffer avoids copying the retained history on every learner batch.

Trajectory segment IDs split at rollout boundaries, explicit terminals,
invalid-sample gaps, and configurable large unmarked relocations (250 DMLab
units by default). This prevents environment resets/teleports without a done
flag from inflating path lengths or drawing false map-crossing lines.

W&B adds only three field summaries (mono-field fraction, mean primary-to-
secondary peak distance, and median nearest-neighbor dominant-peak distance)
and two graph headlines: directed reliable global efficiency and grounded
controllability. Small-world propensity and the other detailed graph measures
remain milestone/post-hoc diagnostics.

Use `python -m hpc_runs.intrmotiv_study collect-spatial ...` for batch CSVs and
explicitly selected figures. These online diagnostics complement but do not
replace the 10k manifest-driven checkpoint protocol: they are policy-driven
training windows and cannot establish fixed-trajectory map stability or
pre-threshold selectivity.

For historical poster extensions, read the retained online NPZ before
requesting new telemetry: `pose`, `dg_activity`, `actions`, `segment_id`,
`occupancy`, `rate_maps`, and `field_mono` support DG fields, trajectories,
occupancy flow, and mono-field peaks directly. When present, the separate
`control_*` stored and prospective arrays support explicitly labeled directed
edge and source-command analyses. For a C15 lineage survey, reuse
`06_experiments/render_c15_variants.py`: it expands the original validated
StudySpecs, uses their declared contrasts through the shared pairing engine,
and keeps retained windows, terminal scalars, frozen probes, and bounded
command trials separate. The report records missing raw inputs explicitly.
`render_graph_outcomes` accepts `ratio_label`, `figure_scale`, and
`formats=("svg",)`; stored confidence is never renamed prospective success.
The pure DG kernel calculation uses lazy environment imports, so saved-map
rendering does not require a compatible training runtime.
The snapshot does not contain RGB history or
aligned CA3/decoder-1 traces. Reuse an existing common observation/action
panel for downstream-layer replay, and audit direct plus milestone checkpoint
files first. If no exact frame is shared across every required condition and
seed, label a common-age snapshot as developmental rather than presenting it
as a latest-checkpoint architecture contrast.

For a cross-run spatial/control survey, reuse saved canonical per-snapshot
CSVs and archived probe summaries through
`06_experiments/render_all_run_spatial_scatter.py`. Select the latest available
saved age per run and protocol, check duplicate exports for metric agreement,
and preserve source hashes and a pinned input bundle. Keep online windows,
frozen-policy probes, and common-history representation measurements in
separate point rows. Report absolute active peak-bin count with its DG-capacity
denominator, and preserve the distinction between mono-fields divided by
eligible units and mono-fields divided by all units. Inspect family and
capacity strata before interpreting pooled associations. The adapter can
expose wall-removal probability directly in corridor figures, with architecture
and layout-seed strata verified from the StudySpec; geometry contrasts require
a shared saved age and preserve the total-grid coverage denominator. It can
replot from its `--source-bundle` without reading a checkpoint or launching an
environment; the [cross-run poster survey](../06_experiments/results/A0_poster_analysis_20260926/cross_run_scatter/report.md)
records the metric mapping and scope.

## Executed sensory branches and calibrated physical targets

The action-transport evaluation extends the existing matched-command backend.
`target_control_interventions.py --record-sensory-branches` records each
verified branch's initial state, executed actions, sensory outcomes and
recursive predictions. Use the ordinary manifest runner with
`INTRMOTIV_RECORD_SENSORY_BRANCHES=1`; bulk branch NPZs stay in the allocated
workspace. A terminal step is censored because the batched wrapper may return
the next episode's reset observation. The diagnostic does not claim that
predicted actions were executed unless their branch was actually replayed.

`ca3_action_prediction.py --calibrate-target-regions FILE` writes optional
physical destination cells from the declared calibration episodes only.
Cells require ten visits, use occupancy-normalized activity, and retain silent
units and coincident peaks. These are bounded evaluation destinations, not a
claim that every DG unit has one place field. Pass the provenance-bound JSON
with `--target-regions FILE` or the manifest runner's
`INTRMOTIV_TARGET_REGIONS` variable. Report actual region entry, starts already
inside a region, missing targets, detector hits and episode censoring separately.

For cross-architecture command comparisons, set intervention metadata
`common_target_panel=true` with a positive `physical_horizon`, and provide at
least three independently calibrated targets. The evaluator selects a common
cyclic target set and fixed random prefix seeds/action words instead of
model-specific graph pairs. Reports retain prefix hashes and the command-panel
source. This option changes evaluation only; training graph admission is intact.

Training and ordinary field/control evaluation templates disable Mesa's disk
shader cache to avoid the observed shared database lock on the distributed
filesystem. This changes caching only; the fixed visual trunk and rendering
settings remain unchanged. The [action-transport execution record](../06_experiments/ca3_goals/ca3_action_transport_dmlab_20261113/README.md)
tracks local tests and pending native qualification of these additions.

## Authoritative Locations

NEMO2 source checkout:

```text
/home/fr/fr_xl1014/SF_git_XXL/SF_hipposlam/
  sf_working_directories/IntrMotiv/evaluation/
```

| Component | Role |
| --- | --- |
| `place_fields.py` | Loads one checkpoint, runs DMLab, and writes raw spatial arrays. |
| `submit_place_field_sweep.py` | Validates a manifest and submits one ordinary Slurm job per selected row. |
| `run_place_field_sweep_single.sh` | Executes one zero-based manifest row inside an ordinary Slurm job. |
| `run_place_field_sweep_array.sh` | Compatibility wrapper for historical or already queued arrays only. |
| `build_place_field_sweep.py` | Provides retained-checkpoint discovery and nearest-checkpoint selection. |
| `summarize_place_fields.py` | Produces standard per-artifact metrics, DG maps, and pre-threshold maps. |
| `analyze_place_field_manifest.py` | Adds active-only diversity metrics and replicated terminal/trajectory tables. |
| `plot_place_field_trajectories.py` | Produces five-checkpoint contact sheets and trajectory figures. |
| `map_stability.py` | Compares occupancy-weighted maps with a final reference checkpoint. |
| `target_control_interventions.py` | Runs frozen-policy, frozen-graph target interventions from exclusive source events and writes ordered-pair trial records. |
| `run_target_control_intervention_single.sh` | Executes one 75M intervention-manifest row as an ordinary Slurm job. |

The derived analyzer is also mirrored in this vault at
[[../06_experiments/analyze_place_field_manifest.py|analyze_place_field_manifest.py]]
so its metric implementation remains visible with the reports.

All raw and generated telemetry data must be written below:

```text
/work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/analysis/
```

Do not write DMLab rollout artifacts, logs, caches, or temporary files into the
NEMO home checkout.

## Standard Protocol

Unless a report states otherwise, use:

- 10,000 policy decisions per checkpoint; the evaluator currently records
  10,001 occupancy samples because the endpoint is inclusive;
- stochastic policy actions, matching previous candidate telemetry;
- seed 99 at checkpoints nearest 5M, 25M, 50M, 75M, and 100M frames;
- seeds 8 and 123 at the final checkpoint;
- the same environment, grid size, action stochasticity, and rollout length
  for every condition in a comparison;
- one short ordinary Slurm preflight before the production jobs.

This is seven tasks per architecture. It gives a five-checkpoint trajectory and
a three-seed terminal result without evaluating every seed at every checkpoint.
Use all-seed trajectories only when seed-specific dynamics are the research
question.

Two thousand decisions are not enough for normal field-diversity evaluation.
They can detect total silence, but often leave too much of the map unvisited.

## Frozen-policy behavior comparison (October 2026)

The [poster-cohort field-expression study](../06_experiments/dg_representation/behavior_field_expression_20261007.md)
is an opt-in, 50,000-**decision** extension. Its thin
[`behavior_field_probe.py`](../hpc_runs/behavior_field_probe.py) adapter reuses
`place_fields.load_policy_env`, the exact final checkpoint, and the canonical
19-by-19 field calculations. It records DG, CA3, decoder-1, decoder-2, value,
and action outputs while the policy executes its own actions or observes
uniform/persistent-random motor actions. Do not combine its long-probe scores
with the standard 10k checkpoint series.

The primary paired score normalizes the canonical amplitude-weighted spatial
score by mean activation and uses equal spatial weights on bins with at least
ten visits in both policies. It requires at least 20 shared bins and jointly
eligible units; otherwise the contrast is undefined. Retain the original
amplitude-weighted score as a separate compatibility column. The paired
analysis also reports the amplitude-weighted bits-per-decision form on the
**same shared bins and units** as the normalized score; one decision is the
discrete step in this protocol. The per-run compatibility column still uses
each policy's native occupancy, so it is not the paired bits-per-decision
score. Because the
checkpoint is frozen, this intervention tests behavioral expression and
sampling of a representation, not how behavior affected its learning. Save
raw downstream traces, since the older online spatial NPZ contains DG only.
The completed study's saved full-run maps also support inexpensive
shared-bin visit-cutoff checks via
[`behavior_field_support_sensitivity.py`](../hpc_runs/behavior_field_support_sensitivity.py),
without another DMLab rollout. The ten-visit row must exactly reproduce the
primary 50k paired score before interpreting stricter cutoffs.
Use the active `fr_xl1014-corridor-geometry` workspace for every new bulk
artifact; the older `fr_xl1014-train` paths elsewhere in this historical guide
are not new-output destinations.

## Manifest Contract

`submit_place_field_sweep.py` and `run_place_field_sweep_single.sh` expect a
tab-separated manifest with this exact column order:

```text
condition
family
schedule
feedback
half_life
seed
target_frames
checkpoint_frames
checkpoint
run_dir
label_suffix
```

Important requirements:

- `label_suffix` must be unique for every row and should include condition,
  seed, and actual checkpoint frames.
- `checkpoint` and `run_dir` must be absolute workspace paths.
- `target_frames` is the requested comparison point; `checkpoint_frames` is
  the actual retained checkpoint loaded.
- Use `select_checkpoints(run_dir)` from `build_place_field_sweep.py` rather
  than reimplementing checkpoint discovery.
- Keep a full analysis manifest and a seed-99 trajectory-only manifest. The
  latter prevents final checkpoints from other seeds being interpreted as a
  temporal sequence by stability tools.

Before submission, verify every checkpoint exists, all labels are unique, the
expected row count is present, and every output/log/temp path is in the
workspace.

For studies using `intrmotiv/study/v1`, generate both manifests with the
canonical workflow rather than creating another batch-specific builder:

```bash
python -m hpc_runs.intrmotiv_study render-telemetry \
  hpc_runs/studies/STUDY.study.json BATCH_ROOT OUTPUT_ROOT
```

This reuses `select_checkpoints(run_dir)`, exact study run identities, the
standard five-plus-two seed/checkpoint protocol, workspace validation, and the
study fingerprint. Existing batch-specific manifest builders are historical
compatibility tools; extend `hpc_runs/intrmotiv_study/telemetry.py` when a new
generally useful selection component is needed.

### Relationship to Jannek's telemetry launcher

`dmlab/experiments/run_generate_telemetry.py` in IntrMotiv is currently a
byte-for-byte copy of Jannek's run description and still contains Jannek's
`fr_js1764` workspace and encoder paths. The current manifest-driven
`place_fields.py` evaluator was not derived from that file: it was built to
preserve explicit checkpoint selection, raw NPZ maps, continuous pre-threshold
maps, and the downstream manifest-analysis contract.

The standard workflow does retain the useful scheduling property of Jannek's
Sample Factory launcher: every evaluation is submitted as an independent
ordinary Slurm job. The small telemetry-specific submitter is the documented
exception to the normal rule against private submission loops; training and
ordinary experiment batches must continue to use Sample Factory's launcher.

## Rollout Submission

Set the common locations on NEMO2:

```bash
REPO=/home/fr/fr_xl1014/SF_git_XXL/SF_hipposlam
PY=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
WORKSPACE_ROOT=/work/classic/fr_xl1014-train
ROOT=/work/classic/fr_xl1014-train/IntrMotiv/SF_hipposlam/train_dir/analysis/<analysis_name>
```

The submitter is print-only by default. It validates the manifest, selected
rows, checkpoints, run directories, unique labels, and workspace paths, then
prints one independent `sbatch` command per row. Review this plan before adding
`--submit`. Its historical default workspace remains
`/work/classic/fr_xl1014-train`; when a study uses another allocation, pass
`--workspace-root "$WORKSPACE_ROOT"`. The submitter propagates that exact root
to the compute-node worker so checkpoint, output, cache, and temporary-path
guards agree.

Run one representative checkpoint as a cheap preflight. The established
telemetry resource profile is 4 CPUs and 16 GB:

```bash
cd "$REPO"

PYTHONPATH=. "$PY" \
  sf_working_directories/IntrMotiv/evaluation/submit_place_field_sweep.py \
  --workspace-root "$WORKSPACE_ROOT" \
  --manifest "$ROOT/analysis_manifest.tsv" \
  --output-dir "$ROOT/preflight" \
  --row <representative_row> \
  --max-num-frames 500 \
  --time-limit 00:20:00

# After reviewing the single printed sbatch command:
PYTHONPATH=. "$PY" \
  sf_working_directories/IntrMotiv/evaluation/submit_place_field_sweep.py \
  --workspace-root "$WORKSPACE_ROOT" \
  --manifest "$ROOT/analysis_manifest.tsv" \
  --output-dir "$ROOT/preflight" \
  --row <representative_row> \
  --max-num-frames 500 \
  --time-limit 00:20:00 \
  --submit
```

Require exit code zero, one `place_fields.npz`, thresholded and pre-threshold
arrays, and no traceback before production. Then print and review the full 10k
ordinary-job plan:

```bash
PYTHONPATH=. "$PY" \
  sf_working_directories/IntrMotiv/evaluation/submit_place_field_sweep.py \
  --workspace-root "$WORKSPACE_ROOT" \
  --manifest "$ROOT/analysis_manifest.tsv" \
  --output-dir "$ROOT" \
  --row 0-<last_row> \
  --max-num-frames 10000 \
  --time-limit 01:00:00

# Submit only after the printed plan is correct:
PYTHONPATH=. "$PY" \
  sf_working_directories/IntrMotiv/evaluation/submit_place_field_sweep.py \
  --workspace-root "$WORKSPACE_ROOT" \
  --manifest "$ROOT/analysis_manifest.tsv" \
  --output-dir "$ROOT" \
  --row 0-<last_row> \
  --max-num-frames 10000 \
  --time-limit 01:00:00 \
  --submit
```

The submitter pauses one second between calls and writes a timestamped
`submission_manifest_*.tsv` containing every row, label, ordinary job ID, and
exact command. It never adds `--array` or dependencies. This follows the
code-driven, one-job-per-run scheduling pattern used by Sample Factory's
launcher while preserving the newer manifest and NPZ contracts.

Do not use `run_place_field_sweep_array.sh` for a new NEMO2 batch. It remains
only so already queued and historical array jobs stay reproducible.

## Postprocessing

Run lightweight postprocessing from the source checkout after all submitted
jobs complete:

```bash
cd "$REPO"

PYTHONPATH=. "$PY" \
  sf_working_directories/IntrMotiv/evaluation/summarize_place_fields.py \
  --input-dir "$ROOT/raw" \
  --out-dir "$ROOT/summary"

PYTHONPATH=. "$PY" \
  sf_working_directories/IntrMotiv/evaluation/analyze_place_field_manifest.py \
  --input-dir "$ROOT" \
  --manifest "$ROOT/analysis_manifest.tsv" \
  --out-dir "$ROOT/summary"
```

Generate checkpoint sheets with the trajectory-only manifest:

```bash
cd "$REPO/sf_working_directories/IntrMotiv/evaluation"

PYTHONPATH="$REPO:$PWD" "$PY" plot_place_field_trajectories.py \
  --input-dir "$ROOT" \
  --manifest "$ROOT/trajectory_manifest.tsv" \
  --out-dir "$ROOT/trajectories"
```

Run `map_stability.py` once per condition, again using the trajectory-only
manifest:

```bash
cd "$REPO"

PYTHONPATH=. "$PY" \
  sf_working_directories/IntrMotiv/evaluation/map_stability.py \
  --input-dir "$ROOT" \
  --manifest "$ROOT/trajectory_manifest.tsv" \
  --condition <condition> \
  --out-dir "$ROOT/stability/<condition>"
```

## Target-Control Intervention Protocol

Studies that declare `telemetry.intervention.protocol` as
`target-control-intervention-v1` reuse the standard 75M rows in
`analysis_manifest.tsv`. Submit them with the existing ordinary-job submitter
and the intervention runner; do not build a second run/checkpoint inventory:

```bash
PYTHONPATH=. "$PY" \
  sf_working_directories/IntrMotiv/evaluation/submit_place_field_sweep.py \
  --manifest "$ROOT/intervention_manifest.tsv" \
  --output-dir "$ROOT/interventions" \
  --runner sf_working_directories/IntrMotiv/evaluation/run_target_control_intervention_single.sh \
  --max-num-frames 100000 \
  --time-limit 04:00:00 \
  --job-name-prefix intrmotiv-control
```

Review the printed ordinary-job plan before adding `--submit`. Each row:

- loads the exact manifest checkpoint and keeps policy parameters and graph
  buffers frozen;
- begins a trial only on an exclusive DG source event;
- balances commands over all 15 off-diagonal targets, up to five trials per
  ordered pair within 100,000 decisions;
- uses the same reliable-edge/passive/bootstrap deadline rules as training;
- records source pose and bins, success, elapsed decisions, physical path
  length, endpoint, and every DG hit during the trial;
- evaluates all alternate targets on the same core state to measure
  counterfactual action sensitivity;
- constructs a deterministic nearest-context, same-source shuffled-target
  control from the completed trial table.

The row output is `intervention_trials.csv` plus
`intervention_summary.json`. When `study_manifest.json` is adjacent to the
input TSV, the summary carries its schema, workflow version, study ID, and
study SHA-256.

Before print-only submission, check the requested outcome against
`telemetry.intervention.terminate_on_first_distinct_exclusive_outcome`. Omitting
it selects the target-hit stopping rule. Target-hit trials stop when the
commanded identity is reached; their shuffled alternative is measured only
before that stop, so commanded-minus-shuffled hit rate can be favored by the
stopping rule. The saved hit mask does not preserve the order of wrong DG
events and cannot reconstruct first-distinct outcomes afterward. When both
ordinary target-hit and first-distinct outcomes are required, evaluate the
same checkpoint manifest under two separately fingerprinted intervention
settings and distinct output roots. Preserve the production StudySpec and
label results by stopping rule; never pool the two trial protocols.

Both stopping rules execute only the commanded trajectory. Their
nearest-context shuffled target is a label scored retrospectively on that
trajectory, not a second executed command. First-distinct stopping removes
the target-hit stopping advantage for the first event, but it does not make
the shuffled-label comparison a matched-start causal intervention. For an
executed alternate command, use the `landmark-matched-commands-v1` protocol
described below and verify its exact-start check and paired physical outcomes.
Graph-derived pair deadlines can differ across trained conditions. Report
their distributions with ordinary target-hit rates; otherwise a longer
opportunity may look like better control. The matched-command evaluator
compares the same target under different executed commands using that
target's one deadline within a start. A cross-condition controller comparison
also benefits from fixed-horizon hit rates with explicit censoring.

## Raw Artifact Contract

Each rollout writes `raw/<label>/place_fields.npz`. Current analysis expects:

| Array | Meaning |
| --- | --- |
| `occupancy` | Decision count in each position cell; shape follows the archived geometry (19 x 19 for corridor v1, 9 x 9 for the native landmark v2 map). |
| `rate_maps` | Occupancy-corrected post-threshold DG activity per cell and unit. |
| `spatial_information` | Occupancy-corrected information in bits per DG unit. |
| `active_fraction` | Post-threshold duty cycle per DG unit. |
| `pre_threshold_rate_maps` | Occupancy-corrected continuous DG logits per cell and unit. |
| `pre_threshold_mean`, `pre_threshold_std` | Per-unit rollout logit moments. |
| `pre_threshold_above_fraction` | Per-unit fraction above the configured threshold. |
| `control_edge_confidence`, `control_attempts`, `control_tctrl` | Optional frozen policy controllability-graph snapshot. |
| `passive_confidence`, `passive_elapsed`, `birth_support` | Optional passive recruitment evidence and maturity snapshot. |
| `recruitment_row_counts` | Optional per-DG-row assignment counts. |

Online v1 artifacts additionally use optional cached `rate_maps` in the same
`[y,x,F]` grid shape as `occupancy`, 3x3 binomial occupancy-normalized smoothed maps,
8-connected component labels at 30%, 50%, and 70% of peak, eligibility and
mono-field arrays, peak coordinates/distances, full policy/passive graph
buffers, prospective edge accumulators, and cached graph diagnostics. These
optional arrays do not change the interpretation of earlier v1 snapshots.

Treat additions as backward-compatible optional arrays. Do not silently change
the meaning or shape of existing arrays; update tests and this document when a
schema change is necessary.

### Trajectory and option-event streams

For the [poster goal-event adapter](../06_experiments/capture_goal_option_trajectory.py),
`pose_events.csv` is the complete observation-time trajectory with aligned
option flags; `option_events.csv` is only the subset containing starts or hits.
Use the full stream for path lines. Validate the observation count against
`event_summary.json`, and derive marker rows from the same stream. Never
connect event-only rows as if they were consecutive movement observations.

The [shared SVG renderer](../06_experiments/render_goal_option_trajectory.py)
breaks paths at agent changes, contiguous episode boundaries, and skipped
frames. It retains every sampled vertex during compact export. Grouping all
rows with the same episode ID is insufficient when IDs can recur. The
[comparison renderer](../06_experiments/render_flat_goal_comparison.py) accepts
`--goal-events-input` for staged full streams and validates them before a
`--compact-only` or `--trajectories-only` rerender. Bulk streams remain in the
analysis workspace; published reports link their original paths and hashes.

## Derived Metrics

For active unit set `A`, the analyzer computes pairwise map cosine over cells
visited in the rollout:

```text
cos(i, j) = <r_i, r_j> / (||r_i|| ||r_j||),  i,j in A
```

Lower cosine means less redundant maps. Units with zero thresholded events are
excluded so silent zero vectors cannot lower the score artificially.

For each active unit, the peak is the maximum positive value of its
occupancy-corrected rate map. If `n_b` units peak in cell `b`, normalized peak
entropy is:

```text
p_b = n_b / |A|
H_peak = -sum_b p_b log(p_b) / log(|A|)
```

`active_unique_peak_bins` counts occupied peak cells and
`active_pairwise_peak_distance_bins` averages Euclidean peak distance in grid
cells. Since one grid cell is 100 DMLab position units, multiply by 100 for
environment units.

The same cosine, peak count, entropy, and distance are computed over all
continuous pre-threshold logit maps. Agreement between thresholded and
pre-threshold results shows that a diversity result is not merely caused by the
hard threshold.

The manifest analyzer also applies the online spatial contract to every saved
checkpoint: 8-connected superlevel components at 30%, 50%, and 70% of each
unit's peak, eligibility from at least 20 active in-bounds observations across
three bins, and a mono-field classification when the dominant component holds
at least 80% of superlevel mass at all three thresholds. It reports mean
component counts, dominant-component mass, and mono-field fraction. When graph
confidence is present in the NPZ, it additionally correlates each unit's total
incoming confidence with field spread (`1 - mono_score`) to test whether broad
maps become graph sinks. This correlation is diagnostic rather than causal.

### Continuous field concentration (saved-map analysis)

For poster or cross-run comparisons, retain the continuous `field_mono_score`
(canonical unit CSV: `mono_field_score`) instead of reducing every unit to the
80% mono-field flag. This is the minimum dominant-component mass fraction
over the three existing peak thresholds. It measures connected-field dominance;
a broad connected response can score highly.

The derived replay summary `mean_dominant_component_mass` is a different
continuous measure: it averages dominant-component mass over all three peak
thresholds and eligible units. Minimum-threshold `field_mono_score` cannot be
reconstructed from this average. If only derived summaries are available,
label this score **mean-threshold dominance** and keep it separate from
minimum-threshold dominance and spatial concentration. Replay-summary `frames`
counts observations; use `checkpoint_frames` for model-age joins. Verify the
recorded panel against the manifest and survey rather than inferring its
identity from family labels. Shared panels can span multiple families.

Use `hpc_runs.intrmotiv_study.field_concentration.calculate_field_concentration`
for a complementary, gain-invariant measure of spatial activity concentration.
With occupancy-corrected, unsmoothed `rate_maps`, equal weights across the $N$
visited bins, and $p_b=r_b/\sum_b r_b$, the effective area is

$$
A_{\mathrm{eff}}=\frac{1}{\sum_b p_b^2},\qquad
C=\frac{N-A_{\mathrm{eff}}}{N-1}.
$$

$C=0$ for uniform activity and $C=1$ for one occupied-bin peak. Effective area
is reported in bin equivalents and as a fraction of sampled bins. The helper
also returns entropy concentration $1-H(p)/\log N$ and interpolated area
containing 80% of rate mass. These are alternative descriptions, not independent
replications. Permuting bin locations leaves these values unchanged: neither
concentration nor effective area alone establishes a single contiguous field
or a small geometric radius.

Unknown bins are excluded, never counted as measured zeros. Silent units and
normalized concentration with fewer than two supported bins are undefined.
Aggregate equally across canonically eligible units and retain silent and
eligible counts; do not choose units using the mono-field classification.
Support restricted to bins with at least five observations is an explicit
sensitivity analysis with the original unit eligibility retained. Support size,
map thresholding, smoothing, and protocol must be disclosed. Policy-driven
sampling can change field shape and sampled support, especially for short
frozen probes; this is not a fixed-trajectory representation comparison.

The [continuous poster candidates](../05_plans/poster_20260929/continuous_fields/README.md)
reuse exact run/checkpoint-age/protocol joins and fixed DG 16 capacity. Their
per-unit and per-run tables distinguish raw-map concentration from broader
dominance-only CSV availability. Historical target-event counters, stored graph
connectivity, and matched command success remain separate outcomes. Do not
correlate field shape with a grounded-control composite containing the same
mono-field criterion and interpret the resulting dependence as independent
evidence. No NPZ schema or runtime collector was changed by this analysis.

## Outputs

| Output | Use |
| --- | --- |
| `summary/place_field_summary.csv` | Standard per-checkpoint activity, SI, cosine, peak count, multilevel field structure, and incoming-confidence/field-spread correlation. |
| `summary/derived_place_field_metrics.csv` | Active-only and pre-threshold diversity per checkpoint. |
| `summary/terminal_three_seed_aggregate.csv` | Mean and sample SD for terminal replicated conditions. |
| `summary/seed99_checkpoint_trajectory.csv` | Numerically ordered checkpoint trajectory. |
| `summary/place_fields_*.png` | Per-checkpoint thresholded DG maps. |
| `summary/pre_threshold_logits_*.png` | Per-checkpoint continuous logit maps. |
| `trajectories/field_evolution_*.png` | Five-checkpoint seed-99 contact sheets. |
| `stability/<condition>/rate_map_stability_summary.csv` | Correlation and peak displacement to final maps. |

Copy only lightweight CSVs and report figures into this Obsidian vault. Keep
raw NPZs, complete plot sets, and Slurm logs in the workspace.

## Interpretation Rules

- Do not infer spatial diversity from online DG density or usage entropy.
- Always report activity/silence with map cosine. Silent maps can make an
  all-unit cosine summary look deceptively low.
- Always inspect both thresholded and pre-threshold maps.
- Compare identical rollout lengths, position grids, environments, and action
  stochasticity.
- Report individual seeds as well as mean +/- sample SD. Three seeds are not a
  high-powered significance test.
- A selected-candidate comparison is not a causal factor ablation. Exact loss
  or architecture attribution requires matched conditions differing in one
  factor.
- Policy-driven checkpoint rollouts do not follow identical paths. Stability
  correlations use shared occupancy but cannot replace a fixed observation
  panel or scripted trajectory.
- High spatial diversity is necessary for DG subgoals but does not prove the
  worker can intentionally reach them. Pair telemetry with chance-corrected
  target hits, option success, graph coverage, and external exploration.

## Extension Points

Build new diagnostics on the manifest and NPZ contracts rather than creating a
parallel evaluation path. High-value extensions are:

1. Fixed observation panels or scripted trajectories for causal field drift.
2. Split-half reliability within one 10k rollout.
3. Bootstrap uncertainty over trajectory segments and occupancy cells.
4. Target-conditioned probes comparing intended and accidental DG hits.
5. Per-unit alignment between field stability, visit count, reward, and graph
   confidence.
6. HTML or notebook exploration generated from the same CSV outputs.

Keep new metrics additive, add focused tests under IntrMotiv's `tests/`, update
the raw artifact contract when needed, and preserve old manifests and NPZs.

## Validated Example

The 2026-08-27 run evaluated 28 tasks with no failures under Slurm job
`7881719`. Its report, figures, limitations, and artifact root are recorded in
[[../06_experiments/dg_representation/dg_structural_and_manager_exploration_results|Structural and manager place-field telemetry]].
## CA3 memory additions (2026-09-07)

The same `place_fields.py` entry point supports mutually exclusive
`--record-observation-panel PATH` and `--replay-observation-panel PATH`. Keep
panels in the allocated workspace. They preserve all tensor observations and
episode boundaries; replay bypasses policy actions. Compare identical panels
when interpreting representation changes across policies or checkpoints.
Replay materializes compressed arrays once and copies activation snapshots
before episode resets; regression tests protect against repeated decompression
and NumPy/Torch shared-storage corruption at terminal boundaries.
When joining legacy `place_fields.npz` occupancy with the shared
`spatial_contract` or frozen behavior-probe maps, transpose the archived DG
occupancy: the legacy evaluator stores `(x, y)` axes while the shared metric
contract stores `(y, x)`. Verify the full count array after transpose and the
per-unit DG spatial scores, rather than comparing visited-bin counts alone.
For downstream CA3 and decoder measurements on that same saved panel, reuse
`hpc_runs/common_panel_layer_probe.py` and its ordinary-job launcher
`hpc_runs/submit_common_panel_layers.py`. Select terminal rows from the
checkpoint manifest, run print-only review, and keep raw replay JSON in the
allocated workspace. The probe checks DG occupancy and per-unit score parity
before writing CA3/decoder summaries. The [COSYNE all-architecture report](../06_experiments/cosyne_2027/temporal_credit_multilayer_20261012.md)
shows how to join these summaries to verified training attempts and compare
only identical saved ages; missing training or replay cells remain missing.
New NPZs preserve the original fields and add raw rectified-DG maps beside
post-inhibition and continuous pre-threshold maps. `pose_alignment` explicitly
records `observation_time`; older one-step-offset artifacts must not be silently
pooled with corrected ones. Evaluation now preserves the saved training
environment, including fixed-length variants.

Graph-free absent-target policies are handled by the existing target-control
entry point through `absent_goal_interventions.py`. Never substitute a
post-hoc target-label shuffle for matched command interventions. Seeded resets
of an existing DMLab engine were observed to differ in position by 7.61 units
and image intensity by up to 119; fresh engine construction per branch plus
exact observation/core-state comparison is required. Engine initialization
cost should be budgeted separately from decision count. Use two fixed command
IDs for integration smoke only; production defaults evaluate all absent IDs.

Use `qualify_absent_goal_interventions.py TRIALS_CSV COMMON_PANEL_FIELDS_NPZ
OUTPUT_JSON` for independent spatial qualification. Its connected-component
labeller is reused from the canonical workflow, avoiding a SciPy dependency
that is absent in the cluster runtime. Missing independent maps mean missing
spatial-control evidence, not a zero or a positive result.

`behavior_diagnostics.json` adds episode-segmented dominant onset intervals,
period-1–4 repeated-event motifs, physical displacement, stationarity, and
64-decision path straightness. Read these with coverage and raw/post-inhibition
field diagnostics; neither fewer events nor low straightness alone proves a
change in cyclic exploration.

## Goal-conditioned DG probes (2026-09-10)

`observation_panel.replay_observations` accepts an optional forced landmark ID
before recurrent DG writes and optionally returns worker activity separately.
`place_fields.py --panel-goal` exposes this for matched observation histories.
Canonical detector maps remain comparable across commands; conditioned worker
maps are separate arrays. The real DMLab smoke verified exact panel replay and
canonical detector invariance while worker activity changed.

The compatible `landmark-matched-commands-v1` intervention evaluator reconstructs
physical starts with fresh seeded engines and identical action prefixes. It rejects
any observation or recurrent-state mismatch and checks that model/graph tensors
remain frozen. It executes all selected alternate commands, measures canonical
arrival, and records paired arrival lift, initial action total variation,
physical endpoints, censoring, and panel coverage. Exposed sources/targets are
an observed subset, not proof of control over all allocated DG units. DG-write
models reject the legacy decoder-only intervention path.

Exact-start verification is within a frozen arm: its commanded and alternate
trials share a physical state. A *between-arm* deadline or reward comparison
needs a separate start-parity audit keyed by source, repeat and reset seed.
The 75M prescribed-Gaussian finite/episode seed-99 panels share all 32
physical positions exactly; independently learned DG source IDs do not
necessarily name the same place, even with matched training seeds. Keep those
contrasts distinct in result tables. Also, `endpoint` is the position at the
trial horizon, not at `hit_time`; it cannot substitute for missing physical
path or hit-position fields when certifying a geometric arrival.

The corridor study exposed a lifecycle limit when all replays run in one Python
process: repeated native engine construction eventually aborts with
`*** buffer overflow detected ***` (exit 134). Reusing one engine is invalid for
this level because seeded resets fail the exact observation/state comparison.
Long evaluations must therefore isolate bounded fresh-engine shards in separate
processes and merge them; do not weaken the exact matching check.
The odor/CA3 full-source qualification also reached its eight-hour Slurm
limit without a summary after more than 500 fresh engines. Its
[evaluation-only source-shard patch](../hpc_runs/patches/odor_v2_exact_start_source_sharding_20261008.patch)
uses the original 40-row checkpoint manifest and exact-start function, but
prints a disjoint source-ID group in each ordinary Slurm command and stores
each group's raw output separately. Validate each shard's start equality,
frozen buffers, source/target coverage, failures and censoring before merging;
then verify that groups cover the intended source IDs without overlap. A
successful print-only audit alone does not qualify a long native evaluator.
For the four-goal orthogonal-FiLM 75M comparison, two independently completed
fixed-field panels yielded the same 32 source/repeat reset seeds. A bounded
forward search still missed the last source-0 seed, so increasing only the
decision budget would not repair coverage. The isolated
[seed-panel evaluator patch](../hpc_runs/patches/episode_long_exact_start_seed_panel_20261009.patch)
accepts those previously verified, outcome-blind reset seeds and retains the
fresh-engine exact-state and frozen-policy checks. Record the source-panel hash,
require every declared reset seed in each shard, and reject duplicate or missing
source/repeat/target/command rows at merge. This patch is a study-specific bridge;
canonical support should accept an independently verified seed panel through
the validated intervention manifest.

Use this through the standard StudySpec intervention metadata and manifest
backend. Workflow 1.6.0 supports more than one intervention checkpoint; the
DG-capacity study declares 75M and 300M. Do not infer control from an evaluator
smoke passing: the real two-comparison smoke had zero arrival lift.

The legacy online goal-action sensitivity/TV diagnostic changes the worker FiLM
command while holding replayed memory fixed. In DG-conditioned arms it therefore
measures the **readout-only** response, not the total response through DG writes.
Retain its historical metric contract, label that limitation in comparisons,
and use forced-goal observation replay and matched-command interventions to
measure the complete DG-plus-worker pathway. No goal-discrimination loss is
introduced by these no-gradient diagnostic forwards.

## Isolated controller checkout qualification (2026-09-12)

The existing submitter exports its resolved source root as
`INTRMOTIV_RUNTIME_SOURCE`; the Slurm worker validates and imports that checkout.
Do not infer the source from `BASH_SOURCE` inside a submitted job: Slurm runs a
spool copy. Reuse the workspace `TORCH_HOME` pretrained cache and certified
terminal binding when evaluating full-system controller checkpoints. The CPU
loader retains its exact safe allowlist and uses private mmap to avoid eagerly
copying full replay storage; metadata deserialization can still take a minute.

Job 8057320 qualified this path with the canonical one-row controller probe.
The legacy inclusive rollout bound produced 10,001 decisions; use the recorded
sample count. Validate occupied-cell maps and activation arrays, while retaining
expected NaNs for unvisited cells and absent peaks. Reuse
`analyze_place_field_manifest.py` for active-only cosine, silent units, peak
diversity and pre-threshold metrics. Exact artifacts and source provenance are
in `06_experiments/controllers/intrmotiv_full_system_controller_20260912.md`.

## G500 shared-feature neighborhood experiment (2026-09-14)

The isolated neighborhood-loss experiment reuses the observation-panel record
contract, `place_fields.load_policy_env`, and canonical place-field calculations
through `hpc_runs/hosts/g500/evaluate_neighborhood.py`. Its fixed random-policy
panel is split by whole episodes into calibration and held-out observations.
Frozen feature caching includes the historical fixed instruction embedding;
each checkpoint must match the trunk and preprocessing hashes. Replay checks
exact sparse thresholding and unchanged DG BN buffers. Calibration anchors
support held-out recall/FPR; missing denominators remain undefined rather than
being treated as perfect or zero performance. Compactness is the RMS radius
of occupancy-corrected rate mass. Field counts retain canonical thresholds and
eligibility, and the existing spatial score remains amplitude weighted.

This opt-in training experiment intentionally uses privileged raw pose only
for detached neighborhood labels. It preserves pose before the usual stripping
step; neither the encoder nor controller receives coordinates as an input.
Other objectives retain the ordinary telemetry-only behavior described above.
The active training snapshot is immutable, so the small G500 panel adapter
writes the same NPZ arrays under its explicit scratch root without modifying
the legacy NEMO-only save guard during a run. See the
[experiment record](../06_experiments/dg_representation/dg_neighborhood_g500_20260914.md).


## Geometry-aware extension (2026-09-19)

Corridor environments verify their entity map against the archived SHA on reset.
Artifacts add `geometry_*` identity, `[y,x]` accessible mask, bounds, cell size,
and an explicit coordinate contract. Keep offline `[x,y,unit]` and online
`[y,x,unit]` rate-map conventions unchanged. New unsmoothed four-neighbor
half-peak components never bridge walls or unvisited cells. Standardized atlas
figures render walls black and unvisited floor gray.

`submit_place_field_sweep.py --coverage-episodes 100` adds complete-episode
policy coverage to selected terminal rows; `--random-coverage` also evaluates
uniform navigation8 actions. Use nine selected SAT rows for random controls.
Reset seeds start at 51000 and action RNG seeds at 61000. Every episode uses a
fresh engine and zero worker memory; learned weights and graph state must remain
unchanged. The existing manifest and ordinary-job submission contract is retained.
See the corridor experiment record for qualification status and exact manifests.

Map geometry v2 generalizes this contract to entity-derived dimensions. The
native 11-by-11 easy-landmark map uses a 9-by-9 accessible mask and bounds
`[100, 1000)` on each axis. Cue wall coordinates remain entity-layer row/column
indices; cue floor coordinates are converted to spatial `[y,x]` bins using the
archived entity height. Snapshot validation requires `grain` to match the
accessible-mask shape and continues to accept v1 corridor artifacts unchanged.

### Corridor qualification and alternate allocations

The Python submitter and command-intervention entry point honor
`INTRMOTIV_WORKSPACE_ROOT`, matching the existing worker shell guard. The
submitter exports the resolved root explicitly. All frozen policy evaluation, including legacy openfield maps, disables
training-cache reset-seed selection before constructing its environment; matched
episode probes do likewise. This prevents cache history from changing reset
seeds or evaluation from consuming training reset seeds.

Run `python -m hpc_runs.intrmotiv_study.evaluation_preflight` on a compute node
with `--run-dir`, `--checkpoint`, and a workspace `--output-dir` to check real
model/graph freezing, exact repeated prefixes, command outputs, privileged-input
exclusion, and complete policy/random episodes. This qualifies runtime behavior;
it does not establish command-control performance or sufficient scientific trials.
The canonical matched-landmark summaries retain ambiguity and censoring counts.
Bound native qualification by source count as well as decisions: repeated fresh
engine construction can dominate wall time even with an 8k-decision cap. A
one-source panel with four targets and five repeats exercises the same evaluator;
record that qualification override explicitly and preserve the production panel.
Do not silently shrink scientific evaluation when a qualification panel is slow.
For the [easy-landmark 75M analysis](../06_experiments/environments_transfer/easy_landmark_maze_production_analysis_20261006.md),
a declared four-source pilot passed before twelve ordinary four-source jobs;
all exited zero, but two rows had only four repeats for one source. Preserve
`sources_evaluated`, `supported_sources`, `starts_evaluated`,
`paired_comparisons`, `missing`, and censoring in restricted-panel reports,
and recompute summary endpoints from trial CSVs. This operational result does
not make a full unsharded source sweep safe.

For the [odor/CA3 75M analysis](../06_experiments/ca3_goals/odor_goal_quality_v2_command_interventions_20261007.md),
a 16-source, 15-target, three-repeat exact-start job timed out after eight
hours. The same evaluator completed a four-source qualification in 2h44 with
all requested starts, exact state, frozen policy and graph, and no censoring.
Print source IDs in each ordinary command; audit disjoint shards and merge
source coverage, missingness, failures, and censoring before interpreting the
full panel. The qualification's single-run effect is not a batch estimate.

The action-transport evaluation extension now stores a common factual prefix
panel and delegates bounded children to the same matched-command backend.
`matched_process_evaluation.py` uses at most sixteen fresh reconstructions per
discovery child and four starts per execution child, plus the loader's initial
environment. One ordinary manifest job owns these child processes; no Slurm
array is introduced. Set `INTRMOTIV_TARGET_REGIONS` and either
`INTRMOTIV_PREFIX_DISCOVERY_SEEDS` or `INTRMOTIV_COMMON_PREFIX_PANEL`; the
submitter exposes these inputs in its print-only command. Source witnesses are
selected without command outcomes, and the same panel is replayed by every
model. Physical observations and pose are compared across models; each model
reconstructs its own recurrent state. The optional previous-action channel is
checked against the retained word because baseline environments omit it.
The parent requires every declared cross-scored trial before merging and
reports censoring bounds with a fixed physical-entry denominator. Existing
outputs are not silently reused after child failures. Local focused tests pass;
native deployment and qualification are tracked in the
[action-transport execution record](../06_experiments/ca3_goals/ca3_action_transport_dmlab_20261113/README.md).

In that same study, twelve twenty-episode uniform-random JSON outputs were
byte-identical because geometry, action set, reset seeds, and action seeds
matched. A future manifest-aware baseline-reuse contract could avoid
recomputing them; until it validates and records the source artifact and
environment contract, retain the current per-row evaluator output rather
than substituting a baseline by hand. The [infrastructure tracker](../infra.md)
records acceptance criteria.
For the 100-episode production coverage jobs, request an explicit longer wall
limit (for example `--time-limit 24:00:00`), rather than the one-hour field-only
default. Keep per-job TMPDIR short and beneath the allocated workspace root.

The canonical submitter also supports `--record-observation-panel-dir DIR`: each
selected manifest row writes `DIR/<label_suffix>.npz`, allowing own-policy
sensory diagnostics without a second rollout. Single common-panel recording
still requires one selected row. Existing outputs, duplicate names and path
escapes fail before submission. Submission receipts use microsecond timestamps
and exclusive creation so closely spaced calls cannot overwrite earlier jobs.
