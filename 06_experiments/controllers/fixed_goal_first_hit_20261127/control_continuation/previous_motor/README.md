# Does the preceding action resolve ambiguous DG transitions?

Splitting the frozen C05 one-step readout by its previous executed action made both next-winner predictions and command steering worse on held-out episodes. Across 33,300 decisions the split changed 67,430 of 517,497 eligible command actions. The target-arrival advantage of giving the intended command fell from 2.217 to 2.129 percentage points, a paired change of −0.087 points (95% episode interval −0.171 to −0.008). This provides no empirical justification for adding this particular motor-memory table to the native pilot. Other histories could still distinguish different physical fields of a DG unit. [Prior specification](design.md) · [Counts, scores, intervals and input hashes](results.json)

## Controlled forks

Both GeoMem forks have two hidden approaches, the same visible junction, and opposite correct turns for the same learned identity across approaches. The current turn reverses with 15% probability. In the original length-four fork, either approach ends in three forward actions. Remembering the last action leaves intended and alternate-command arrival at 50%. In the length-one variant the two approach actions lead directly to the junction. With the same readout and action noise, retaining the previous action raises intended arrival to 85% and gives 15% under the alternate command. These are exact balanced interventions in the constructed environments. [GeoMem fork and detector precedent](../action_model_grid/README.md) · [Simulation](previous_motor_probe.py)

## Held-out C05 replay

Both models use the same 13,318 randomized actions from 75 training episodes. The original conditions on the current DG winner, the closest distinct winner in the CA3 trace, and the current intervention. The new table adds the preceding executed motor action, or a sentinel at episode start. Of 697 observed state and previous-action combinations, 201 contained every current action. These covered 29,235 of 33,300 held-out origins. On the remaining 4,065 origins the model used the original frozen probability distribution. Some covered cells were thin. For 2,508 origins the rarest training action at that state and history had a single observation. The most common previous action, action 3, accounted for 26,652 origins. All 37 episode starts used the fallback.

| Held-out panel | Origins / eligible requests | Brier, original → extended | Brier increase (95% interval) | Action-specific Brier increase (95% interval) | Change in selectivity, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random current action | 6,718 / 104,358 | 0.4656 → 0.4846 | 0.0190 [0.0157, 0.0224] | 0.0147 [0.0114, 0.0179] | −0.135 [−0.234, −0.038] |
| All origins | 33,300 / 517,497 | 0.4706 → 0.4893 | 0.0187 [0.0155, 0.0218] | 0.0141 [0.0114, 0.0167] | −0.087 [−0.171, −0.008] |

The Brier score measures squared error in the probabilities for all 16 successor winners and silence. The action-specific comparison subtracts the error change in each model's action-averaged probabilities. Most of the deterioration remains after this subtraction. The data therefore distinguish a loss of action-contrast accuracy from a shared shift in predicted winner frequencies. On all origins, intended arrival fell from 3.815% to 3.644%, and arrival under another absent command fell from 1.599% to 1.514%.

Both panels cover the same 37 held-out episodes. The all-origin analysis uses the certified probability of the executed action under the original exploratory policy to standardize Brier to uniform current interventions and to score each prescribed command. The randomized panel uses the known uniform probability directly and overlaps the all-origin panel. Both retain every genuine terminal successor (37 and six, respectively). Intervals resample whole episodes 2,000 times with both models evaluated on identical samples. They describe held-out evaluation uncertainty conditional on the fixed training set. [Collector propensity verification](../behavior_propensity/README.md)

## Per-landmark support and effects

Each row includes all origins at which that landmark was initially absent. Arrivals count factual next-winner events. Changed choices count requests whose greedy primitive action differed after adding motor history. Effective support is the Kish effective count of factual matches to the extended model's prescribed action, rounded to the nearest origin. The last column gives the paired change in intended-minus-alternate arrival for the all-origin panel. Per-target intervals are pointwise. The complete results include observed match counts and the corresponding randomized-panel quantities. [Full per-target results](results.json)

| DG | Eligible | Arrivals | Changed choices | Effective support | Change in percentage points (95% interval) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 30,121 | 1,907 | 4,061 | 1,507 | +0.21 [−0.42, +0.84] |
| 1 | 32,497 | 702 | 2,986 | 1,641 | +0.21 [+0.13, +0.29] |
| 2 | 32,535 | 589 | 2,124 | 1,679 | −0.36 [−0.60, −0.19] |
| 3 | 32,382 | 797 | 2,575 | 1,744 | −0.07 [−0.36, +0.17] |
| 4 | 33,229 | 29 | 3,554 | 1,581 | +0.03 [−0.002, +0.08] |
| 5 | 32,341 | 822 | 1,183 | 1,896 | −0.09 [−0.14, −0.03] |
| 6 | 32,454 | 750 | 4,501 | 1,769 | −0.08 [−0.35, +0.13] |
| 7 | 32,518 | 690 | 3,037 | 1,903 | −0.30 [−0.51, −0.09] |
| 8 | 32,572 | 630 | 3,069 | 1,957 | +0.01 [−0.05, +0.06] |
| 9 | 32,427 | 765 | 8,788 | 1,896 | +0.20 [−0.41, +0.83] |
| 10 | 32,638 | 569 | 5,503 | 1,725 | −0.06 [−0.23, +0.09] |
| 11 | 31,971 | 1,067 | 5,136 | 1,752 | −0.16 [−0.61, +0.28] |
| 12 | 32,549 | 652 | 2,847 | 1,837 | −0.07 [−0.25, +0.08] |
| 13 | 32,418 | 763 | 4,240 | 1,839 | 0.00 [−0.23, +0.20] |
| 14 | 32,605 | 615 | 6,118 | 1,791 | +0.04 [−0.21, +0.29] |
| 15 | 32,240 | 714 | 7,708 | 1,568 | −0.89 [−1.55, −0.26] |

This diagnostic tests a single unregularized categorical split with a fixed collection budget. Finite counts can make an informative covariate perform worse out of sample. The result therefore leaves the underlying conditional information unresolved. Replay lacks physical positions, so the analysis cannot attribute these effects to any particular field of a DG unit.

From the project root, set `PYTHONPATH=.` and run [previous_motor_probe.py](previous_motor_probe.py) with `--replay /tmp/intrmotiv-c05-randomized-replay-20261130 --output /tmp/previous_motor_results.json`. The script checks the original policy actions, randomized-panel selectivity, categorical Brier score, replay, source and propensity hashes. [Focused tests](test_previous_motor.py)
