# Can the controller choose a DG outcome one decision away?

In 18 of the 720 noninitial DMLab requests, other controllers demonstrated that one decision could either produce the requested DG winner or avoid it. The stationary controller produced that immediate winner for **2 of the 18 target commands**. Across the same starts, it did so for **42 of 252 commands to other landmarks**. Fourteen of the 18 one-step arrivals were absent from the entire stationary policy's command repertoire at those starts.

## How the test works

At each of the 48 exact physical and recurrent histories, one DG identity was already active. For each of the 15 absent targets, we examined the 14 alternative commands already run under both the frozen PPO controller and the finite-horizon controller. A request enters the one-decision comparison when at least one of those 28 traces reached the target after the first action and another missed it. The stationary controller supplies none of the witnesses. Its direct command and all 14 alternate commands have a first observed successor, so early stopping introduces no missing first-step outcome. Each request receives equal weight. The alternate-command rate is the exact expectation of assigning a uniform wrong command at the same start.

The 18 requests represented 17 histories and seven targets. In another 701 requests, neither witness policy demonstrated an immediate arrival with an alternate command. In one request every witness trace arrived immediately. A missing witness leaves physical actionability unresolved. This archive selects post hoc opportunities in one map and one checkpoint. Its fraction of selectable requests depends on which actions the two witness policies happened to execute.

The stationary controller's difference on these 18 requests was −5.56 percentage points. The recorded one-step choices therefore expose an action-selection failure even when no route planning is required. They do not distinguish poor action labels, inadequate state information, or value-fitting error, and cannot measure performance under every primitive action. The comparison measures the requested DG winner. A winner may occur outside the landmark's mapped physical field.

## Competing destinations at longer horizons

For each of 5,040 unordered pairs of absent identities at matched starts, the two witness controllers were queried under the 13 third commands only. A pair qualified at a deadline when a trace encountered the first member before the second by that deadline, and another trace encountered the second before the first. A path that stopped without encountering either provided no witness. On qualifying pairs we scored each member as the target in turn. An arrival counts only when the target is observed before its rival by the stated horizon. If the stationary policy stops early, it has already reached one member of the scored pair, so the ordering remains observable.

| Decisions allowed | Qualifying unordered pairs | Target first under own command | Target first under rival command | Difference |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0/2 | 1/2 | −50.00 pp |
| 2 | 7 | 3/14 | 5/14 | −14.29 pp |
| 4 | 25 | 8/50 | 15/50 | −14.00 pp |
| 8 | 98 | 37/196 | 45/196 | −4.08 pp |
| 16 | 347 | 192/694 | 183/694 | +1.30 pp |
| 32 | 742 | 562/1,484 | 556/1,484 | +0.40 pp |
| 64 | 1,181 | 1,053/2,362 | 1,029/2,362 | +1.02 pp |
| 128 | 1,585 | 1,492/3,170 | 1,503/3,170 | −0.35 pp |
| 256 | 2,801 | 2,694/5,602 | 2,806/5,602 | −2.00 pp |

The pairs differ across deadlines and many comparisons share a starting history. At eight decisions the 98 pairs span 29 histories and all 16 target identities. Weak steering persists even in these short, demonstrably reversible encounter orders. The existing [full-panel analysis](../multifield_command/full_panel/README.md) covers all requests, place fields, paths and graph structure.

## How often did changing the command actually change the outcome?

We rescored the same 10,080 directed comparisons at every deadline, including all 48 histories, all 720 initially absent target requests, and 14 rival commands per request. A change is favorable when the target beat its rival only under its own command. A change is adverse when the target beat its rival only under the rival command. Either command can stop on reaching its requested landmark because that already determines which member of the pair appeared first. All historical outcomes are identified. The counts describe paired outcomes and do not count independent episodes.

| Controller | Favorable / adverse at 2 decisions | At 16 decisions | At 256 decisions | Net effect at 256, pp (95% source-cluster interval) |
| --- | ---: | ---: | ---: | ---: |
| Frozen PPO | 0 / 0 | 0 / 10 | 12 / 22 | −0.10 [−0.36, +0.06] |
| Finite-horizon first arrival | 0 / 4 | 65 / 152 | 770 / 904 | −1.33 [−3.61, +0.82] |
| Stationary first arrival | 30 / 69 | 507 / 487 | 1,075 / 1,297 | −2.20 [−4.41, −0.02] |

At 256 decisions the stationary policy changed the requested-before-rival outcome in 23.5% of comparisons. Those changes favored the rival more often than the target. Frozen PPO changed the outcome in 0.34%. Through eight decisions, every measured PPO ordering indicator stayed identical under the paired commands. This experiment identifies directional effects of a command. It does not establish a random action distribution. With the stationary policy, the only positive pooled point estimate among the nine deadlines was +0.20 pp at 16 decisions, with a source-cluster interval of −1.45 to +1.90 pp. These exploratory timing comparisons use one frozen donor and the same histories throughout.

The [deadline analysis](deadline_profile.py) accepts the native evaluator's checked row index and preserves missing or terminal-unknown outcomes as bounds. Its [historical results](deadline_profile.json) include all 16 landmarks. At 256 decisions all three overall effects and every per-landmark effect reproduce the certified full-scale evaluations.

To reproduce from the repository root, run `PYTHONPATH=. /home/xiaoxiong/miniforge3/envs/SF_git/bin/python 06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/witnessed_choices.py`. The [complete output](witnessed_choices.json) records archive hashes and the 18 individual requests.
