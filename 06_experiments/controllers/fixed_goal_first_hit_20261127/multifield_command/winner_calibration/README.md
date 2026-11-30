# Do first DG winner events identify physical fields?

The same DG identity can win in several regions. A component label helps define a destination only if its physical footprint is reproducible and the landmark's arrival events actually land there. We fitted an independent second atlas to the probability of winning, then compared it with the original continuous-activity atlas at exactly the same native event positions. The [prespecified protocol](protocol.md) fixes the field definition, fold assignment, history cue and recognition rule.

## Independent calibration

Replay used the original donor and 10,001 consecutive recorded RGBD observations from a reward-free panel. Its 12 episode segments comprise 11 complete 900-observation episodes and a final 101-observation segment. Recurrent state reset at each recorded episode boundary. We used positive argmax of the processed DG slice in CA3 slot zero, the same event used by the acting controller. The replay reproduced historical occupancy, unsmoothed DG rates, activation fractions and logits with zero maximum absolute error. The separately stored float32 post-inhibition map differed by at most $1.59\times10^{-7}$. The actor and graph tensor hashes matched before and after replay. [Parity record](results_8963484/parity.json)

There were 4,747 observations with a winner and 2,183 changes in winner identity, allowing for silent intervals. DG0 accounted for 2,801 of the 4,747 winning observations. All 16 goals met the prespecified full-panel eligibility minima. Their 73 half-peak connected components are descriptive labels. Only 11 goals met minima in both independent episode halves. Among those 11, the median Jaccard overlap between field masks was 0.25 on the 132 bins visited by both halves. DG2, DG10, DG11 and DG14 had zero overlap there. DG0 had the highest overlap at 0.75. The directed held-out entry coverage was 282/995 for the even-episode atlas on odd episodes and 352/1,188 in reverse. [Per-goal counts and overlap](results_8963484/per_goal.csv) · [Episode lengths and events](results_8963484/per_episode.csv)

## What the previous winner predicted

For each change of winner identity, we used the last distinct non-silent winner from the same episode as the history cue. The classifier and all spatial labels came from even episodes. Of 995 odd-episode entries, 282 received a component label, 631 fell outside half-peak in an occupied bin, 72 in unseen bins and 10 in occupied bins for an ineligible goal. Goal-only majority identified 91/282 components (32.3%). Adding the preceding winner identified 121/282 (42.9%), with 35 improved and five worsened predictions on the same entries. Eight test entries had unseen goal/preceding-winner pairs and used the goal-only fallback. Eleven had a single training example for their pair. Five goals contributed no evaluable test entries. DG0 accounted for 165 of 282 evaluable entries. These counts describe recognition of already-reached fields on one episode split. The cue has yet to be tested as a command for choosing a field before a route starts. [Per-goal comparison](results_8963484/recognition_per_goal.csv) · [Training and test counts by cue](results_8963484/recognition_per_pair.csv)

## Native requested events

In the complete 16-source panel the winner-probability atlas classified 36/550 PPO winner hits, 18/287 finite-horizon hits and 24/651 stationary hits inside a target component. The original activity atlas classified 28/550, 17/287 and 17/651, respectively. [Full original rescoring](../../runtime/full_local_followups/original/winner_calibration/per_goal.csv) · [Full stationary rescoring](../../runtime/full_local_followups/stationary/winner_calibration/per_goal.csv)

### Initial 12-source result

The original half-peak amplitude map and independent half-peak winner-probability map were evaluated at identical first requested winner positions. This panel contains sources 0–11, all 16 goals and three repeats. Each controller has 540 requested noninitial trials. The table conditions on the observed first requested hits among those trials. Source 12–15 outcomes are outside this comparison.

| Policy | Observed requested hits | In amplitude component | In winner component | Occupied, outside winner component | Bin absent from independent panel |
|---|---:|---:|---:|---:|---:|
| Original PPO head | 407 | 22 | 28 | 246 | 133 |
| Finite-horizon first arrival | 225 | 14 | 15 | 165 | 45 |
| Stationary discounted first arrival | 490 | 13 | 21 | 325 | 144 |

Changing the mapped signal increased mapped counts by 1–8 events per controller. Even using the event-aligned signal, only 4.3–6.9% of observed requested arrivals landed in a labeled component. Every remaining event was either outside the half-peak mask in a visited bin or in a bin absent from the independent panel. These measurements leave physical field control unresolved. Each cohort's tables also report incidental goal hits before the issued command stopped and initial events separately. The PPO reference is duplicated across cohorts and counted once above. [Original and finite results](main_r1_sources_00_11/per_goal.csv) · [Discounted results](stationary_projected_r1_sources_00_11/per_goal.csv)

## Reproducibility

Offline replay job `8963474` ran the existing observations on an allocated NEMO CPU and produced the preserved 10,001-step series on workspace. The map and recognition job `8963484` read those frozen bytes. Two earlier setup jobs (`8963466`, `8963467`) stopped before model replay at a release-specific import and observation-space declaration. The first postprocessing job (`8963477`) passed an unselected atlas dictionary to the recognizer. The corrected job read the existing series and passed the prespecified even-episode atlas to the recognizer. Three local regression tests cover the event boundaries, held-out fallback and full analysis path. The raw replay series stays in the allocated workspace. The [numerical summary](results_8963484/summary.json) binds the protocol, spatial-analysis code, parity record and compressed atlas by SHA-256. [Retrieved file checksums](results_8963484/remote.sha256)

For reproduction, place `replay.py`, `replay.sbatch`, `protocol.md`, `replay.sha256` and the study's `runtime/field_reuse_audit.json` together in a fresh allocated workspace directory. The replay submission verifies the recorded input paths and checksums. In a second workspace directory, `calibrate.sbatch` takes the successful replay result directory as its single argument and checks `calibrate.py`, `protocol.md` and `calibrate.sha256`. To apply the same atlas to a newly certified event cohort, `rescore_native.py` takes the local calibration result directory (including `parity.json`), the cohort's compressed first-event export with its receipt and report, and an unused output path.

The same scorer accepts the complete output of `runtime/recovered_full_analysis/retrieve.py`. It reads `retrieval.json` at the cohort root and verifies the aggregate, field summary, and both compressed and uncompressed event bytes. It checks the cohort, donor, reference atlas and complete path-by-goal denominator before classifying any event. From the repository root, after retrieving the corresponding package, run either command below. Each creates a new local result directory.

```bash
study=06_experiments/controllers/fixed_goal_first_hit_20261127
win="$study/multifield_command/winner_calibration"
py=/home/xiaoxiong/miniforge3/envs/SF_git/bin/python
PYTHONPATH=. "$py" "$win/rescore_native.py" "$win/results_8963484" "$study/runtime/full_original_results" "$win/full_original"
PYTHONPATH=. "$py" "$win/rescore_native.py" "$win/results_8963484" "$study/runtime/full_stationary_results" "$win/full_stationary"
```
