# Issuing a command sixteen moves into a familiar route

We tested whether the one-move controller can also choose among routes at a deeper point in a trajectory. Before inspecting endpoint coverage, we chose the first 16 motor actions of balanced exploration tape 0 at each of the two previously tested parent resets, 34 and 42. Each endpoint was revisited during reward-free exploration. We issued all 16 DG commands separately at each endpoint and gave the agent 240 further decisions. This evaluates two selected interior points. Other depths and unscheduled points along the same paths remain open.

The controller recognizes the origin from the previous observation fingerprint, the last executed action and the current fingerprint. It chooses the shortest witnessed continuation to the requested DG. If there is no witness at that key, it plays the continuation that visited the most identities. The blind control plays that broadest continuation for every command. Both receive the same pooled bank. Neither route lookup receives physical pose or the reset identifier. Pose, rotation and the complete 16-action prefix are available to the evaluator for checking start identity and physical field entries. [Registered theory, controls and resource accounting](protocol.md)

In the small simulation, both a missing route and a collision between observed histories gave 2/4 goal arrivals and zero steering. Under missing coverage all four first successors still reproduced the selected exploration tape. With the collision, two disagreed. When both routes were discovered and their histories were distinguishable, goal-aware recall reached 4/4 versus 2/4 blind. This supplies a way to interpret native misses using the stored and executed paths. [Executed toy](toy.py) · [Outcomes](toy.json)

## Native results at seven tapes per start

Goal-aware recall reached **31/32** requested identities in a mean of **44.16** decisions, compared with **28/32** in **98.63** decisions for the blind controller. Changing the command improved requested-before-rival order by **41.04 percentage points**. Both origins were silent when the command was issued, so every request was eligible. No trial was censored. Each controller reproduced its selected actions and the corresponding observed winners on all 32 paths. The two origin keys were distinct, with seven tapes each. [All issued trajectories, per-goal counts and control audit](native.json.gz)

| Parent reset | Identity witnesses during discovery | Goal-aware arrivals | Blind arrivals | Goal-aware order effect |
| --- | ---: | ---: | ---: | ---: |
| 34 | 16/16 | 16/16 | 14/16 | +39.17 pp |
| 42 | 15/16 | 15/16 | 14/16 | +42.92 pp |

The single miss was DG10 at the second endpoint. Its seven goal-free tapes and both evaluation policies never encountered DG10. Its reachability from this exact interior remained unassessed in the seven-tape study. The same identity was reached from the other endpoint. For DG4, goal-aware recall succeeded at both endpoints, compared with one of two blind. Four goal-aware paths and nine blind paths entered a mapped component of their requested identity. Sixteen and 20 paths respectively crossed unsurveyed bins, with 67 and 57 distinct DG transitions. These two prespecified origins describe the limits of this comparison.

## Reproduction

The NEMO2 analysis allocation contains the native release `deep_interior_20261201_r1`. Reuse the two signed archival continuations specified by the [bank loader](deep_bank.py) and generate six independent 240-action continuations at each endpoint. Collection uses 2,880 new post-prefix actions plus 192 actions to recreate the two approaches across the twelve new tapes. Restoring each parent adds its original reset prefix. The pooled bank contains 3,360 post-prefix transitions, including those from two archived tapes. No external reward or requested identity is used in discovery.

The [scheduler](register.py) binds goal evaluation to successful discovery at both points and to an exact-start query pilot. The [verifier](verify.py) checks every observed first-hit time, action and winner sequence against the selected tape, compares blind paths across all nominal commands, applies the earlier physical atlas and checks scheduler exit codes. The [release manifest](release.sha256) identifies the worker staged as `native_deep.py`, [prefix restoration](../interior_execution/worker.py) staged as `interior_worker.py`, and the shared [paired metric](../revisit_control/score.py) staged as `paired_scores.py`.
