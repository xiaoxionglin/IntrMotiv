# Full-panel recovery analysis

The original native job for sources 12–15 ended with exit 134. Jobs 8963433–8963436 execute the four missing source subsets. Job 8963445 verifies and joins their artifacts. Job 8963446 consumes that join for the stationary controller. Each recovered comparison uses the original three completed shards and its new fourth shard.

| Comparison | Pure analysis job | Required predecessor | Output under cohort root |
| --- | --- | --- | --- |
| Frozen PPO versus finite-horizon | 8963449 | Source union 8963445 | main_r1/full_analysis_recovery_v1 |
| Frozen PPO versus stationary | 8963450 | Stationary evaluation 8963446 | stationary_projected_r1/full_analysis_recovery_v1 |

Each analysis runs the canonical aggregate, trajectory and figure routines with the completed-cohort reader correction. It also computes per-goal paired delays and command ordering, and records the field component of every first observed winner event. Pose is used only to score those events against the frozen common-panel archive. The compressed event table retains unmapped, outside-field, missing and censored observations for subsequent location-specific scoring. Predecessor records, old unsatisfiable dependencies, and actual Slurm commands are in [submission.json](submission.json).

The [source inventory](source.sha256) binds the staged package to its exact bytes. Qualification 8963444 ran 67 pure tests in the allocated CPU job and produced the [original commands](commands_original_8963444.json) and [stationary commands](commands_stationary_8963444.json). Source qualification and submission establish readiness. Final outcomes require the two resulting completed analyses.

To retrieve the light results, including PNGs and compressed field events, run the following from this directory when the corresponding job succeeds. Each command requires an existing parent directory and a fresh output directory. Accounting and artifact hashes are checked before the destination is published.

```bash
/home/xiaoxiong/miniforge3/envs/SF_git/bin/python retrieve.py original ../full_original_results
/home/xiaoxiong/miniforge3/envs/SF_git/bin/python retrieve.py stationary ../full_stationary_results
```
