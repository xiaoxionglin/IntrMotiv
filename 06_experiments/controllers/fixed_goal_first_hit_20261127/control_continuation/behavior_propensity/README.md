# Two goal-conditioned actions from all held-out DMLab collector states

The frozen planner raised the estimated probability of encountering the requested DG before a competing DG within two actions from **4.39% to 7.60%**. The student that imitated its choices with the original decoder and action head raised it from **4.82% to 5.86%**. These estimates cover 33,300 decision origins in all 37 held-out episodes, 517,497 initially absent target requests and 7,532,910 directed target–rival comparisons. The collector's original reward-free trajectories and all fitted weights were frozen. This study measures local DG winner steering over two decisions from states the collector visited. It cannot establish selective navigation from arbitrary starts or physical field arrivals. [Fixed study design](design.md)

| Executed policy in the counterfactual | Cumulative requested-minus-rival order, pp [95% interval] | Gain from commanding the target again at decision two, pp [95% interval] | Goals with positive estimates | Goals with interval above zero |
| --- | ---: | ---: | ---: | ---: |
| Action-consequence planner | +3.21 [2.54, 3.96] | +1.34 [0.79, 1.98] | 15/16 | 11/16 |
| Original decoder and head imitating planner | +1.05 [0.56, 1.59] | +0.65 [0.23, 1.13] | 14/16 | 6/16 |
| State-dependent goal-blind action | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/16 | 0/16 |

The paired student-minus-planner difference was −2.16 pp [−2.78, −1.58]. Both actions follow the same command in the main comparison. The second-action contrast fixes the initial action to the target's choice and changes the command for the second choice. It retains every original request, including those resolved on the first step. Intervals resample whole episodes and are conditional on one native map, one donor and the fixed training split. Target-specific intervals are pointwise. The held-out split had been inspected previously.

## Identifying the collector policy

The native C05 collector saved the complete pre-action core, including the original manager command. On each decision it called the actor with sampling enabled and no action mask. It then independently replaced that action with a uniform one with probability 0.2. We restored the original two-layer ReLU decoder and five-action linear head, kept the original manager goal slice intact, and evaluated the actual categorical distribution class on each recorded core at CPU batch size one. If the donor assigns probability $p$ to the recorded action, the collector probability is $0.04+0.8p$. There is no temperature transform, greedy substitution or mask on this execution path.

The recovered original C05 configuration matches the training-file SHA-256 in the collection receipt. It selects the shared single-critic actor, PPO action selection, the shared exploration policy and legacy goal conditioning. We ran that archived actor's action-selection code on every held-out pre-action core using the collected decoder and action weights, CPU batch size one and sampling enabled. All five donor and mixture probabilities matched the saved values exactly on all 33,300 rows. This verifies the probabilities used for the replay estimates conditional on the recorded cores. The test supplies a scalar value head whose output does not enter action selection. [Actor-tail verification and source hashes](fit/actor_tail_verification.json) · [Reproduction](verify_actor_tail.py) · [Native configuration audit](../../runtime/remote_preflight.json)

The native actor differs from the current desktop copy. Its source is reproducible from the SF_hipposlam Git blob `094a3ac6c3c829e12104ea56cc9b0a948bd6a923`, also available as `be781d99f631f7794d9fe9a5f8e3b8145876a3fe:sf_working_directories/IntrMotiv/dmlab/custom_actor_critic.py`. The scorer checks the recovered bytes against native SHA-256 `1803ada43d59d9c94f645bf7b826e87558aa68db63f2e700a4dc9c4634376a38`. It independently verifies the loader blob `c365f7ddd43d98181377673f80240d495247c935`, the installed/reconstructed decoder arithmetic, the sampler and preprocessing source, replay, checkpoint reference and controller weights. The collector previously certified its frozen checkpoint on NEMO. No simulator is needed for reproduction.

As a calibration check on the 26,582 non-override actions, expected counts across the five actions were 189.9, 708.1, 167.9, 25,385.4 and 130.7. Observed counts were 196, 735, 164, 25,352 and 135. All were within 1.10 standard deviations computed from the corresponding predictable categorical variances. In five confidence bins the observed modal-action frequencies stayed within 0.7 percentage points of the predicted averages. On the 6,718 overrides the expected count was 1,343.6 per action and the observed counts ranged from 1,276 to 1,380. The [held-out probabilities](fit/heldout_probabilities.npz) contain replay row indices and all five donor and mixture probabilities.

## Weighting and support

At the origin, divide a matching logged action by its factual collector probability. If both landmarks are still absent and the episode continues, multiply by the analogous second-action weight. Both policies select their next action from the genuine pre-action state on that step. A genuine terminal winner counts. The 37 terminal origins have no second action. A previous estimator conditioned on an initial override and used second-step overrides only. The present estimate uses the complete mixture at both steps and includes every held-out origin. The earlier estimate is a separate, overlapping analysis of the same episodes. [Override-only analysis](../two_action/README.md)

Two-action inverse weights reached 625. For each target, matched origins in the planner arm numbered 2,323–11,343, but weighted effective counts ranged from 79 to 301 after averaging over eligible rivals. The student's corresponding effective counts were 60–508. All 37 episodes contributed some two-action matches for every goal. Several examples show why the pooled result cannot characterize the whole DG vocabulary.

| Target | Planner effect, pp [95% interval] | Student effect, pp [95% interval] | Observed new second-step wins under requested action sequences, planner / student |
| --- | ---: | ---: | ---: |
| DG 3 | +9.73 [4.32, 16.98] | +1.05 [0.51, 1.57] | 535 / 448 |
| DG 4 | +0.03 [−0.05, 0.16] | +0.09 [−0.06, 0.26] | 6 / 6 |
| DG 9 | −1.48 [−5.36, 2.72] | +1.37 [−0.85, 4.28] | 236 / 280 |
| DG 13 | +5.74 [2.49, 10.63] | +4.34 [1.55, 8.59] | 426 / 531 |

The student had negative cumulative point estimates for DG 1 and DG 15, with both intervals crossing zero. The [complete results](fit/report.json) give all goal-specific denominators, episode intervals, matched counts and effective counts. An enumerated unequal-propensity test checks the estimator against exact two-action outcomes, including an early terminal. The entire blind contrast cancels on each replay origin. [Estimator](evaluate.py) · [Focused test](test_evaluate.py)

To reproduce with `PYTHONPATH=.` at the project root, use the SF_git Python to run `evaluate.py` with `--replay /tmp/intrmotiv-c05-randomized-replay-20261130`, `--runtime /tmp/intrmotiv-c05-certified-source-20261130`, `--sf-git /home/xiaoxiong/SFgit/SF_hipposlam` and `--output` pointing to a results directory. The two temporary inputs are the mirrored C05 replay bundle and seven certified source files listed in the report; their SHA-256 values are checked before scoring.
