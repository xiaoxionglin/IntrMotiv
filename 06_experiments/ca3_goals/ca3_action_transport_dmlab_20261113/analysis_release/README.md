# Terminal analysis continuation

The immutable production matrix is already submitted once. This directory
contains analysis adapters and receipts; none authorizes another training matrix.
The [execution record](../README.md) owns scientific status and interpretation.

## Active source boundaries

All paths below are under
`/work/classic/fr_xl1014-corridor-geometry/IntrMotiv` on NEMO2.

| Source checkout | Pinned commit | Use |
| --- | --- | --- |
| `source_ca3_action_transport_20261113` | `998bdcee` | The 80 active production training jobs; never modify while running |
| `source_ca3_terminal_analysis_20261204` | `574d555d` | Dependent terminal audit `9012787`; keep frozen |
| `source_ca3_composition_analysis_20261204` | `b2b96040` | Completed offline fits; preserve their original source |
| `source_ca3_action_evaluation_20261204` | `7a00f7d57272a5e01a7714defa01fb36960ec522` | Final field, common-panel and executed-control analysis release |

The final evaluation release passes 28 focused remote tests. Its learning code
and submitted StudySpec are byte-identical to the training release. It retains
certified geometry at all field checkpoints; predictor loading occurs only for
terminal rows. This corrects the earlier terminal-only sidecar assumption without
adding rollouts or changing prediction/control semantics.

**Access update, 5 December:** the watcher exited after `Permission denied` at
2026-12-05T01:08:00.065902+00:00. No retry occurred. Manual OTP reconfirmation is pending.
All 80 runs were healthy at the last successful snapshot, 01:02:59 UTC; their
current state and the terminal audit cannot be verified until access returns.

The local production watcher is `/tmp/ca3_watch_production.py`, with state in
`/tmp/ca3_production_watch`. It checks the explicit 80 receipts every five minutes
and never submits or resumes jobs. Do not start a duplicate watcher. On an SSH
authentication failure it exits without retry; request manual OTP confirmation
before any new remote check.

## Gate before any terminal evaluation submission

Audit `9012787` depends on the exact 80 production jobs. Require its successful
Slurm completion and
`SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/terminal_audit_v2_20261204/certificate.json`.
The certificate requires all 80 completed training horizons, frozen encoder/BN,
expected learned tensors, 400 spatial snapshots, and canonical manifest counts.
Online summaries alone remain interim.

The canonical telemetry plan supplies 112 field rows, 40 trajectory rows and 80
terminal intervention rows. The field runs already record segmented trajectories;
the trajectory manifest selects those outputs rather than launching duplicate
rollouts. Every field row records its own observation panel. All 80 terminal
field rows additionally receive own-policy sensory prediction analysis.

The final analysis scripts are also staged at the workspace root. After the
terminal gate passes, activate remote `SFgit`, use the final evaluation checkout
as the working directory, and place that checkout on `PYTHONPATH`. Run each
print-only step first and inspect the saved review before its separate submit:

```bash
python /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/ca3_production_telemetry_stage.py fields
python /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/ca3_production_telemetry_stage.py control
python /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/ca3_common_prediction_stage.py
```

Only after review, repeat the corresponding command with `--submit`. The
field/control adapter calls the existing canonical ordinary-job submitter,
binds the actual manifests and source hashes, checks scheduler duplicates,
creates an exclusive submission marker, and verifies every receipt against its
reviewed command. Its receipt audit passed a valid two-row case and rejected
missing rows, duplicate rows, duplicate IDs and altered commands. A partial
submission remains blocked for explicit audit; never rerun it blindly.

The common-panel adapter loads all 80 frozen terminal models in four bounded
processes inside one compute allocation. It uses the original common factual
panel, checks identical encoded senses, and runs complete-denominator aggregation.
It records zero new native rollouts. The source checkout must remain frozen
through every job using it.

## Sealed control starts and resources

The outcome-independent common prefix panel completed with 128 nonempty starts:
16 sources, eight starts each, three target commands and a fixed 256-decision
physical horizon. Its SHA is
`0cadd1ae7b77a7d8215da8bcc9dee8bdefc270d08c43930b9074cf399f7ae5b3`.
The canonical backend uses four bounded native child processes, shared random
numbers across commands and exact physical-prefix replay. Physical destinations
come from the independent common-panel calibration and remain separate from DG
hits. Forecasts are scored against executed branches only.

| Analysis | Ordinary jobs | Per-job request |
| --- | ---: | --- |
| Field/panel/own-policy prediction | 112 | 4 CPU, 16 GiB, 2 h |
| Matched-command control and branch prediction | 80 | 8 CPU, 32 GiB, 8 h |
| Common-panel terminal prediction | 1 | 8 CPU, 48 GiB, 6 h |

These are evaluation jobs, not production training cells. Bulk outputs resolve
under `SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/production_evaluation_20261204`.
All Slurm logs, caches and temporary paths stay in the allocated workspace.
No telemetry array or login-node DMLab execution is used.

## Completion work

After complete receipts, reuse `analyze_place_field_manifest.py` with terminal
target 75M, the canonical prediction and control aggregators, and the reviewed
StudySpec-driven field figure adapter. Require all ten seed pairs, retain
missing/undefined metrics and physical censoring bounds, and keep common-panel
and own-policy predictions separate. Report actual resource use and learned
transport matrices without interpreting coordinate-dependent matrix magnitudes
as physical motion gains.

The final report must cover fields, trajectories, graphs, physical goal control,
sensory prediction and executed counterfactual diagnostics. The separately
completed [fixed-data composition report](../fixed_data_composition/README.md)
is not a substitute for these production analyses. Save selected editable
figures and scalar evidence, run focused checks and `git diff --check`, then
commit/push both task branches and verify their remote hashes.
