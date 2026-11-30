# Learning action consequences from reward-free replay

In the 4-by-4 grid, both a factual action model and the previously fitted neural action head steered to every requested landmark. The factual model followed shortest paths. The aliased T-maze identifies a distinct failure mode. Two visits to the same visible junction can require opposite turns for the very same landmark command. Remembering one earlier sensory cue sufficed for control in this constructed case. [Theory and prospective design](protocol.md)

## Multi-step grid

Each fit used the original 4,096 reward-free transitions for its seed. Each frozen controller received all 240 noninitial start–goal requests. FIRST measured whether changing the command from a competitor to the target made the target come first, averaged over all 3,360 matched directed comparisons per seed. The independent command control averages over all 16 possible substitute commands in each trial. Its fractional hit count is an expectation. All rows use the same deadline of 16 decisions. Ranges span the three seeds.

| Controller | Requested arrivals out of 240 | Mean decisions including misses | Matched FIRST |
| --- | ---: | ---: | ---: |
| Archived neural first-arrival head | 240 | 3.04–3.23 | +73.93 to +75.65 pp |
| Empirical action model | 240 | 2.67 | +76.19 pp |
| Same model trained with actions shuffled within each cue | 17–20 | 14.80–14.97 | −4.38 to −3.27 pp |
| Factual model given independent commands | 43.625 | 13.49 | 0 pp |

All three factual models predicted the next cue exactly for each of the 64 source–action interventions. The worst of the 16 landmark ordering contrasts was +72.38 pp. An optimal shortest path can still pass intermediate landmarks, so a high ordering effect need not reach 100%. The factual table had a separate state per unique toy observation and access to every action there. The two planners can also resolve equally short routes differently, so the FIRST difference includes both route choices and neural approximation. It does not assign the native failure to a particular network component.

## Opposite turns at the same visible junction

We used GeoMem's aliased T-maze with a synthetic two-identity goal detector. Both physical arms can emit either target across the two cue contexts. For example, after the first cue the arm on the left emits A. After the second cue the right arm emits A. Both junctions look identical. After reward-free exploration, fresh episodes separately tested both turns at both junctions. The noisy evaluation enumerated the known probability of motor reversal. All entries below hold in each seed.

| Observable state | Motor reversal | Requested target reached first | Matched FIRST | Correct action for context and target |
| --- | ---: | ---: | ---: | ---: |
| Junction cue only | 0% | 50% | 0 pp | 2/4 |
| Junction and remembered initial cue | 0% | 100% | +100 pp | 4/4 |
| Junction cue only | 15% | 50% | 0 pp | 2/4 |
| Junction and remembered initial cue | 15% | 85% | +70 pp | 4/4 |

The 15%-noise factual cue-history estimates gave binary Brier losses of 0.1275–0.1279 for the probability of next observing A. The optimal achievable loss here is $0.85(1-0.85)=0.1275$. The action-shuffled history models gave 0.2456–0.2505. In one noisy seed, a shuffled model nevertheless ranked all four choices correctly. With only two contexts, good action rankings on a single fit can occur by chance. Accurate action-specific outcome probabilities across held-out interventions supply additional evidence.

These tests establish that replay preserves action effects in a fully observed grid and that conditional effects can cancel when histories merge. They do not establish that native CA3 loses the relevant history. The native diagnostic should estimate action effects on independently collected choices using state and history available to the agent, then verify that the chosen action sequence actually steers the route. One-step prediction and multi-step execution test different claims. This T-maze evaluates fresh repetitions of two known contexts and requires one turn after command issuance.

## Reproduction

From the IntrMotiv repository root, run

```sh
PYTHONPATH=. /home/xiaoxiong/miniforge3/envs/SF_git/bin/python 06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/action_model_grid/run.py
```

The simulation reads the archived grid replay and direct-head trials, and calls the GeoMem source checkout for the grid and T-maze transitions. The record includes the protocol, source and replay hashes, complete per-identity grid summaries, and results for all command mappings and controls. [Implementation](run.py) · [Full results](results.json)
