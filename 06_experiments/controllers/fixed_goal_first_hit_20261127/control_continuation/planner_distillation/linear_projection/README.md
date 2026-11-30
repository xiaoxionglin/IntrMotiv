# What can the frozen decoder's final affine layer recover?

Solving the final layer exactly improved goal steering on all three GeoMem grids. On the native C05 decoder, the new output layer still chose the same action for almost every pair of commands. It selected different actions on only 798 of 1,518,420 eligible matched command pairs (0.053%). Among the tested imitation fits, retraining the original decoder and output layer still gives the clearest native two-decision steering without adding inference parameters. Its longer-range control remains open. [Prospective design and derivation](design.md)

## Same grid, same planner and initial decoder

Each fit used 61,440 eligible state–goal labels from the original 4,096 transitions per seed. The planner, the earlier decoder-plus-head imitation and these new output-layer fits used the same synthetic sensory interface and exact test starts. The deadline was 16 actions. Matched FIRST is the difference in the chance that a target comes before its competitor when changing the command between the two.

| Seed | Earlier final-layer Adam hits | Projected final-layer hits | Projected mean decisions, misses included | Earlier vs projected FIRST | Decoder-plus-head and planner |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 24/240 | 47/240 | 13.26 | 0.00 vs +3.33 pp | 240/240, +76.19 pp |
| 99 | 37/240 | 50/240 | 13.38 | +0.36 vs +4.32 pp | 240/240, +76.19 pp |
| 123 | 44/240 | 48/240 | 13.24 | +0.65 vs +2.92 pp | 240/240, +76.19 pp |

The centered and scaled feature matrix retained all 128 singular directions on each grid, with condition numbers 8.69–9.64. Folding the fitted intercept and scale into the original float32 linear layer preserved every training argmax in all three seeds. Each projected fit exceeded its seed's initial Adam fit on hits and FIRST, meeting the predeclared screen for inexpensive native replay scoring. [Grid solutions, control metrics and numerical checks](fit/grid.json)

## Same C05 donor and held-out randomized actions

The projection fit 645 original output weights and biases on 206,897 eligible labels from 13,318 randomized training decisions. The 127 nonconstant features had standardized condition number 33.12. The float32 native head changed zero training decisions relative to the float64 projected scores (maximum absolute logit error below $1.40\times10^{-7}$). Saving and restoring the native state dictionary preserved all first and next-state actions on the evaluation panel.

On 6,718 held-out randomized starts, the projection agreed with the teacher's action on 53.82% of eligible requests. When two commands called for different teacher actions, it reproduced both choices in just 0.0188% of pairs. By decision two, the estimated target-before-rival frequencies were 5.11324% under the target command and 5.11358% under the rival. That is a difference of **−0.00034 percentage points**, with episode-bootstrap interval [−0.00135, +0.00065] pp. Thirteen individual targets had exactly zero point effect. The remaining differences were −0.00545 pp for DG 9, +0.00509 pp for DG 13 and −0.00508 pp for DG 14. The incremental second-decision difference was zero on the matched support in this sample.

| Two-decision paired contrast | Difference in matched FIRST, pp | Descriptive 95% episode interval, pp |
| --- | ---: | ---: |
| Projection minus Adam final-layer fit | +0.0019 | [−0.0023, +0.0077] |
| Projection minus Adam decoder-plus-head fit | −1.1843 | [−2.0817, −0.4028] |
| Projection minus action-model planner | −3.4397 | [−4.3009, −2.5549] |

The exact least-squares solution and the earlier finite-budget Adam classifier both had negligible selective steering on these native states. This result excludes poor optimization of this particular empirical squared-error objective as a sufficient explanation. Other losses or weightings could give different action boundaries on the same frozen features. The native comparison uses one teacher, one checkpoint and previously inspected episodes. This output-layer candidate did not justify a new environment run. [Full per-landmark estimates and paired intervals](fit/native.json) · [Restorable original head](fit/final_layer.pt)

## Reproduction

From the IntrMotiv root, use the project Python, with the certified Sample Factory arithmetic sources accessible. The native source checkout must reproduce all runtime hashes from the earlier imitation. The current desktop checkout can differ at the donor's frozen core source file, even when its action-head source matches. Supply a new output directory, run the grid first and pass the identical directory to native scoring. The grid fit requires the archived grid replay files. The native stage also requires the original 100k replay, its metadata and donor readout snapshot. JSON effect values are probabilities; multiply differences by 100 for percentage points.

```bash
study=06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/planner_distillation/linear_projection
python=/home/xiaoxiong/miniforge3/envs/SF_git/bin/python
runtime=/tmp/intrmotiv-c05-certified-source-20261130
export PYTHONPATH=.:"$runtime":/home/xiaoxiong/SFgit/SF_hipposlam OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
"$python" "$study/project.py" grid --output "$results_directory"
"$python" "$study/project.py" native --output "$results_directory" --runtime "$runtime" --replay /tmp/intrmotiv-c05-randomized-replay-20261130
```

The fit/score rerun reproduced the grid summaries, all native intervention estimates, teacher agreement and numerical diagnostics. Focused tests cover constant, redundant and shifted decoder features against an independently solved affine projection. [Projection implementation](project.py) · [Native scoring](native.py) · [Numerical tests](test_project.py)
