# Factual first-encounter ordering on the GeoMem grid

Training the original action head to predict the signed order of future landmarks under exploratory continuation reduced command-dependent ordering in each seed. On the same starts and deadlines, the projected stationary readout reached every tested goal. The factual-order readout missed 12–16 of 240 start–goal pairs per seed. This candidate fails the declared local condition for a native follow-up. [Prospective design](../design.md) · [All results](results.json)

| Exploration and fit seed | Reached out of 240, projected → factual | Matched FIRST, projected → factual | Mean decisions over all 240 queries, projected → factual | Worst goal, factual successes out of 15 |
| --- | --- | --- | --- | ---: |
| 8 | 240 → 228 | .757 → .655 | 3.04 → 5.22 | 13 |
| 99 | 240 → 226 | .748 → .639 | 3.23 → 5.16 | 13 |
| 123 | 240 → 224 | .739 → .633 | 3.17 → 5.37 | 11 |

Each seed has 16 initial-success stops in addition to the 240 noninitial queries. Every command has a known outcome within the 16-decision evaluation. FIRST averages 3,360 ordered matched comparisons per seed. Independent scoring of each own-command path against all eligible competitors exactly reproduced that mean. Each seed directory contains its trained weights, all paths, comparison rows and per-goal arrival summary. The unprojected reference also had higher FIRST in each seed. [Archived reference](../../projected_grid_r1/results.json)

The learner used the original 4,096 reward-free transitions per seed, the same initial parameters, all 2,500 sampled replay batches and the original optimizer settings. Each 32-step exploratory episode contributed 17 complete 16-step windows. The other 15 rows crossed a collection cutoff. Across 128 episodes this yielded 2,176 eligible starts and 32,640 distinct row–goal labels per seed. Fitting consumed 5,096,880, 5,092,245 and 5,096,010 usable labels respectively, compared with 9,600,000 in the projected stationary fit. Every batch contained eligible labels. The comparison tests the full target and windowing procedure. Its result allows both behavior-continuation bias and reduced label coverage as explanations. The tested grid uses one fully observed synthetic DG per node. [Before-fit settings, code and input hashes](protocol.json)

The deterministic branch test matched exactly enumerated action-conditional future order under uniform exploratory continuation. Each learned model then reproduced every stored evaluation path on reload. These checks support the target arithmetic and action execution. They leave the empirical loss of control under greedy deployment intact.
