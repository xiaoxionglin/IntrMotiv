# DG activation strength improves prediction but leaves the command effect unresolved

The continuous strength of the current DG winner helped predict which DG would win after a chosen action. It gave no detectable improvement in commanding an initially absent landmark. Across 33,300 held-out C05 collector origins, adding the scalar improved multiclass Brier by 0.00275 (paired 95% interval 0.00066 to 0.00462). The intended-minus-alternate arrival advantage changed by −0.004 percentage points (−0.056 to +0.052). The model still chose the same unsuccessful compromise at one of the two retrospectively selected DG4 resets. [Prespecified model and causal estimand](design.md) · [Complete effects, rankings and input hashes](results.json)

## What the scalar would have to distinguish

For a target and compressed state, let $p_a(v)$ be the probability of arrival after primitive $a$ at winning amplitude $v$. Allowing the choice to depend on amplitude can improve the best attainable average arrival by $E_v[\max_a p_a(v)]-\max_a E_v[p_a(v)]$. The gap is zero when the same action is optimal at every supported amplitude. In the constructed GeoMem fork, the same junction identity occurs on both approaches and the best turn reverses between them. Giving both approaches amplitude 1 leaves intended arrival at 50%. Assigning amplitude 1 on one approach and 2 on the other lets the same fitted readout attain 85% intended arrival versus 15% under the alternate command, the exact result under 15% actuator reversal. [Fork simulation and fits](probe.py)

## One-step C05 replay

Both native fits used the same 13,318 uniform-intervention decisions from 75 training episodes. Each retained the original DG winner and closest distinct CA3 winner. The zero-slope comparator used the original categorical training counts plus one total uniform pseudo-observation per state/action. The nested fit added the within-state standardized log strength, with partially pooled action-specific slopes and fixed penalties. Only the pre-action processed DG slot supplied the scalar. Each comparison uses identical decisions, factual actions, goals and successor observations.

| Held-out panel | Origins / noninitial requests | Brier, zero slope → strength | Action-specific Brier improvement (95% interval) | Intended-minus-alternate arrival, percentage points (zero slope → strength) | Paired change, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All collector origins | 33,300 / 517,497 | 0.46503 → 0.46229 | 0.00264 [0.00127, 0.00397] | 2.011 → 2.007 | −0.004 [−0.056, +0.052] |
| Randomized current actions | 6,718 / 104,358 | 0.46073 → 0.45785 | 0.00274 [0.00099, 0.00454] | 1.978 → 1.971 | −0.007 [−0.068, +0.055] |

The action-specific comparison subtracts the improvement in Brier after averaging predictions over all candidate actions. The scalar changed the greedy action for 51,541 of the 517,497 eligible requests, about 10%. Intended arrival moved from 3.8827% to 3.8835%, and arrival under an alternate command from 1.8713% to 1.8761%. Computation used all 37 held-out episodes and the established collector propensities. The randomized-only panel overlaps the all-origin panel. Silent starts supplied 17,997 of the 33,300 origins and necessarily have zero winning amplitude. At 587 origins the amplitude was clipped to the observed training range of that stratum. Genuine terminal successors were retained throughout. [Scoring method and common-state controls](../previous_motor/design.md)

Smoothing alone also improved Brier, by 0.00556 [0.00358, 0.00755] against the archived unsmoothed table. It changed 199,946 action choices and reduced command selectivity by 0.205 percentage points [0.119, 0.292]. Against that archived table the combined smoothing and scalar model reduced selectivity by 0.209 percentage points [0.114, 0.305]. Comparing the two identically smoothed models isolates the scalar's contribution.

## Exact native histories

At all four selected starts the winning amplitude lay inside its stratum's training range. In table state 84 there were only 25 randomized training decisions across all five actions, including one example of action 2. This was also the full training sample for current DG4. Its two recorded native amplitudes were separated by just 0.025 training standard deviations on the log scale. The winning action rankings below run from highest to lowest estimated chance of reaching DG11. [Native action panel and verified controls](../historical_branches/README.md)

| Source and repeat | Table state | DG strength | Training strength range | Zero-slope ranking | Strength ranking | Primitives that actually reached DG11 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| DG4, 0 | 84 | 34.356 | 0.063–39.517 | 2, 3, 4, 0, 1 | 2, 3, 4, 0, 1 | 3 |
| DG4, 1 | 84 | 33.186 | 0.063–39.517 | 2, 3, 4, 0, 1 | 2, 3, 4, 0, 1 | 0, 2 |
| DG14, 0 | 244 | 1.805 | 0.023–6.482 | 3, 0, 4, 2, 1 | 3, 0, 4, 2, 1 | 4 |
| DG14, 2 | 238 | 0.216 | 0.064–6.876 | 0, 2, (1 = 3), 4 | 2, 3, 0, 1, 4 | 0, 1, 3 |

The strength fit gave action 2 a DG11 probability of 0.414 at the first DG4 reset and 0.418 at the second. At the second DG14 start it promoted a primitive that missed. The two DG4 outcomes motivated this analysis and remained outside the fitting procedure. They show how the fitted readout uses already available activation strength on those histories. The fit cannot determine whether this scalar or a combination of the original core inputs would separate other physical fields with more data.

## Counts by requested landmark

Counts cover every eligible request on the all-origin panel. Arrivals are factual next-winner observations, changed choices compare the strength and zero-slope fits, and matches count factual actions agreeing with the strength fit. Intervals are pointwise whole-episode bootstrap intervals conditional on this training set. The inspected split and the outcome-selected historical pairs make this an exploratory analysis.

| DG | Eligible requests | Observed arrivals | Changed choices | Matched actions | Selectivity change, percentage points (95% interval) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 30,121 | 1,907 | 2,929 | 5,490 | −0.295 [−0.707, +0.079] |
| 1 | 32,497 | 702 | 3,834 | 7,437 | +0.023 [0.000, +0.045] |
| 2 | 32,535 | 589 | 3,593 | 7,944 | −0.089 [−0.211, −0.004] |
| 3 | 32,382 | 797 | 3,651 | 10,216 | −0.058 [−0.186, +0.010] |
| 4 | 33,229 | 29 | 3,859 | 5,418 | −0.034 [−0.090, 0.000] |
| 5 | 32,341 | 822 | 3,393 | 12,251 | −0.003 [−0.008, +0.001] |
| 6 | 32,454 | 750 | 3,723 | 7,282 | +0.145 [−0.017, +0.382] |
| 7 | 32,518 | 690 | 3,194 | 11,649 | −0.010 [−0.035, +0.010] |
| 8 | 32,572 | 630 | 3,286 | 11,971 | +0.003 [−0.124, +0.110] |
| 9 | 32,427 | 765 | 2,687 | 8,413 | −0.046 [−0.351, +0.245] |
| 10 | 32,638 | 569 | 3,337 | 10,652 | +0.071 [+0.003, +0.188] |
| 11 | 31,971 | 1,067 | 2,507 | 5,819 | −0.050 [−0.458, +0.347] |
| 12 | 32,549 | 652 | 3,519 | 11,464 | +0.110 [+0.018, +0.237] |
| 13 | 32,418 | 763 | 3,372 | 9,204 | −0.075 [−0.253, +0.093] |
| 14 | 32,605 | 615 | 2,620 | 7,741 | +0.078 [−0.197, +0.377] |
| 15 | 32,240 | 714 | 2,037 | 3,537 | +0.145 [−0.265, +0.571] |

Run [probe.py](probe.py) from the project root with `PYTHONPATH=. OPENBLAS_NUM_THREADS=1`, the project Python environment, `--replay /tmp/intrmotiv-c05-randomized-replay-20261130` and `--output /tmp/dg_strength.json`. It executes the controlled fork before fitting the native replay and records hashes of its inputs and fitted coefficients. [Focused tests](test_scalar.py)
