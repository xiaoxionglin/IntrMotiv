# Two successive goal-conditioned actions in DMLab replay

**Issuing the target for the second action helped on average, even when the first action was held fixed.** For the planning table, an initially absent DG target became the first of a target–rival pair by decision two on an estimated 8.04% of target-command trajectories and 4.60% of rival-command trajectories. When both arms used the target's first action, switching the second command from rival to target added 1.41 percentage points [0.73, 2.18] to the probability of a new target-first event. These are off-policy estimates over the reward-free collector's visited states. [Design and identifying assumptions](design.md)

## Cumulative and additional steering

Each entry is a percentage-point difference with a descriptive 95% interval from resampling the 37 held-out episodes. The newly occurring event on step two can reflect both decisions. The last column isolates what changed when only the second command differed. Both columns retain all original requests, including orders already resolved on step one.

| Frozen policy | Step one | New order on step two | Target first by step two | Changing only the second command |
| --- | ---: | ---: | ---: | ---: |
| Immediate next-winner table | +2.18 [1.90, 2.46] | +1.93 [0.98, 3.00] | +4.11 [3.07, 5.30] | +1.15 [0.25, 2.12] |
| Multi-step planning table | +1.55 [1.31, 1.80] | +1.89 [1.08, 2.72] | +3.44 [2.56, 4.30] | +1.41 [0.73, 2.18] |
| Command-blind planning table | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |

The 6,718 randomized starting decisions issued 104,358 initially absent target requests and 1,518,420 directed target–rival comparisons. Six first transitions were terminal. There were 1,370 logged random overrides on live second decisions. A sequence contributes second-step evidence only when both recorded actions agree with the adaptive policy at their respective pre-action states. Each such sequence receives inverse-probability weight 125. Rows contribute to multiple commands. The planning table had 260 distinct starting decisions matching both actions for at least one at-risk target, spanning 42–65 origins per goal and 24–31 contributing episodes per goal. The analogous counts for the immediate table were 283 origins overall and 40–60 per goal. These counts and the unequal event frequency limit individual-landmark conclusions.

## Per-landmark evidence for the planner

“Matched origins” counts rows where the two actions matched that target's policy and at least one pair for it was still unresolved. “New wins” counts distinct matched origins with a new requested-first event on step two. The last two columns give percentage-point effects. Intervals are unadjusted and conditional on one fit. Four goals had no matched second-decision win under the requested command. Sampling intervals for a target with no successes in either arm on step two cannot characterize the range of unobserved rare effects.

| DG | Matched origins | New wins | New step-two effect | Cumulative effect [95% interval] |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 42 | 3 | +2.68 | +4.39 [−0.96, +11.08] |
| 1 | 54 | 0 | 0.00 | +2.11 [+1.48, +2.82] |
| 2 | 51 | 0 | 0.00 | +1.73 [+0.94, +2.51] |
| 3 | 51 | 4 | +6.11 | +9.75 [+4.06, +17.36] |
| 4 | 50 | 0 | 0.00 | +0.06 [0.00, +0.19] |
| 5 | 55 | 5 | +4.99 | +7.57 [+3.49, +12.69] |
| 6 | 44 | 2 | +0.03 | +1.64 [+0.36, +2.82] |
| 7 | 54 | 1 | +0.75 | +2.07 [+0.80, +4.26] |
| 8 | 44 | 0 | 0.00 | +1.07 [+0.60, +1.55] |
| 9 | 54 | 1 | −3.67 | −2.97 [−7.23, +1.75] |
| 10 | 65 | 2 | +1.99 | +3.68 [+0.96, +7.72] |
| 11 | 60 | 4 | +5.08 | +6.72 [+0.90, +13.84] |
| 12 | 58 | 2 | +2.98 | +4.55 [+1.29, +9.14] |
| 13 | 53 | 4 | +4.88 | +6.78 [+2.30, +12.54] |
| 14 | 61 | 2 | +2.92 | +3.34 [−0.03, +8.14] |
| 15 | 47 | 5 | +1.65 | +2.80 [−4.27, +9.75] |

The one-decision rates, landmark effects and interval endpoints reproduced the frozen one-action analysis. A deterministic two-decision fork checked the estimator against exact closed-loop truth with enumerated randomization. The command-blind cancellation, terminal and resolved-pair cases have focused regression tests. Reproduce from the repository root by running the scorer with `PYTHONPATH=.` and `--replay /tmp/intrmotiv-c05-randomized-replay-20261130` (or the original replay directory). Direct 256-step rollouts are needed to measure goal arrival and physical travel from new starts. [Full landmark estimates, support and provenance](results.json) · [Scorer](estimate.py) · [Estimator checks](test_estimate.py)
