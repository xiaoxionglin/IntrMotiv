# Exploring alternative routes one move from a familiar start

The first action during exploration determines which motor approach the agent can recognize later. We gave two controllers the same 5,120 planned discovery actions per bank across two parent resets, with ten tapes per reset and 256 actions per tape. One bank samples all five first actions in random order each round. The other draws each first action independently. Both use identical subsequent action streams for corresponding tapes. After discovery the same history-aware lookup chooses the shortest witnessed suffix for each DG request. A third controller always takes the broadest suffix of the balanced bank, ignoring the command. An unseen approach falls back to cycling through the five actions. [Theory and registered DMLab comparison](protocol.md)

In the five-branch toy, when half the visits to an approach uncover a route to a given goal, balanced sampling gives a 75.0% chance of recording that route versus 65.1% with independent first actions. At one-quarter success per visit the corresponding chances are 43.8% and 40.1%. Balance cannot supply a route to an unreachable goal. In native DMLab the individual branches can have different success probabilities and two suffix policies are used in successive rounds. A single bank can depart from the expected ordering. [Executable five-branch model](design.py) · [Exact toy results](toy.json)

## Where exploration had a route available

Each bank used 5,120 observed actions including the first moves. Six approaches had an active initial DG and four were silent, leaving 154 noninitial requests. The balanced bank lacked witnesses for 10, versus 23 in the uniform bank. Pooling the two banks left only DG1 and DG7 after action 1 from reset 42 without a known route. At that approach each bank had two tapes and neither contained either goal. The same number of tapes can differ in which destinations they reveal. [Per-approach counts and missing identities](coverage.json)

## Native result at the same exploration budget

| Policy | Arrivals by 255 | Mean decisions including misses | Requested-before-rival effect | Arrivals at parent 34 | Arrivals at parent 42 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced exploration, select route for command | 144/154 | 71.50 | +14.74 pp | 74/77 | 70/77 |
| Independent initial actions, select route for command | 131/154 | 87.76 | +15.40 pp | 68/77 | 63/77 |
| Balanced exploration, ignore command | 136/154 | 87.12 | 0.00 pp | 69/77 | 67/77 |

Both goal-aware controllers reached every witnessed goal and missed every unsupported goal. All 154 noninitial paths per method reproduced the selected action and winner sequence up to stopping, including the broadest-route fallback on a miss. At parent 42, both banks happened to visit every approach twice. The balanced bank reached seven more goals there because the continuations assigned to each approach differed. Thus the 13-arrival difference combines visit counts and which routes those visits revealed. The balanced bank's ordering advantage over independent first actions was −0.66 points. The ten approaches come from just two parents. [Verified native outcomes, graph and field scores](native.json.gz)

The balanced, independent-action and blind paths entered an independently mapped field of the requested identity on 25, 26 and 33 requests. They crossed unsurveyed bins on 87, 85 and 106 paths and traversed 96, 94 and 97 distinct DG transitions. These outcomes use DG identity as the target.

## Returning to the approach that still lacked a route

The two banks together supplied 152/154 witnesses. We froze those entries, gave priority to the balanced bank, and explored only the approach missing DG1 and DG7 until both appeared. Four additional goal-free tapes of 256 actions supplied both routes, bringing discovery to **11,264 actions** across both parent resets, excluding the actions needed to restore the parent reset. After exploration the two newly issued queries reached DG1 in 150 decisions and DG7 in 208. The other 152 commands selected exactly the same routes that had been executed from their exact starts. The verifier compared every chosen primitive and observed DG winner with the expanded policy's stored prefix. [Frozen adaptive rule](completion_protocol.md) · [Verified combined panel](completed.json.gz)

The resulting controller reached **154/154** eligible requests, with all sixteen identities represented. Six initially satisfied requests were excluded. The mean was **59.86 decisions**, compared with **87.12** for the blind controller that takes the broadest suffix of the first matching bank. This blind rule always found an initial-bank match and reached **136/154**, with zero ordering effect. Switching the request improved target-before-rival order by **19.70 percentage points**, positive for every target identity. Each parent supplied 77/77 successes, with order effects of +24.4 and +15.0 points. Only two parent resets underlie these ten motor approaches. The earlier experiment selected them because opposite turns produced identical current sensory keys. These results establish exact navigation one move into previously explored routes under this exploration budget. Starting farther along a route or from a new reset remains a different test.

The expanded controller used the balanced bank for 144 requests, the independent bank for eight, and the supplemental tapes for two. Twenty-two paths entered a mapped component of the requested identity, 87 crossed unsurveyed bins, and the paths traversed 91 distinct DG transitions. Goal-specific success and order count any field of the chosen identity.

| DG | Balanced | Independent first action | Blind | Expanded bank | Expanded command order |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10/10 | 10/10 | 10/10 | 10/10 | +20.33 pp |
| 1 | 8/10 | 7/10 | 8/10 | 10/10 | +16.81 pp |
| 2 | 6/7 | 5/7 | 5/7 | 7/7 | +24.01 pp |
| 3 | 8/10 | 8/10 | 7/10 | 10/10 | +20.90 pp |
| 4 | 10/10 | 9/10 | 9/10 | 10/10 | +37.05 pp |
| 5 | 10/10 | 8/10 | 10/10 | 10/10 | +14.62 pp |
| 6 | 9/10 | 7/10 | 8/10 | 10/10 | +16.71 pp |
| 7 | 9/10 | 8/10 | 8/10 | 10/10 | +16.71 pp |
| 8 | 10/10 | 10/10 | 9/10 | 10/10 | +17.38 pp |
| 9 | 10/10 | 10/10 | 10/10 | 10/10 | +15.43 pp |
| 10 | 6/7 | 6/7 | 6/7 | 7/7 | +25.65 pp |
| 11 | 10/10 | 10/10 | 10/10 | 10/10 | +15.38 pp |
| 12 | 9/10 | 6/10 | 7/10 | 10/10 | +23.14 pp |
| 13 | 10/10 | 8/10 | 10/10 | 10/10 | +11.90 pp |
| 14 | 9/10 | 9/10 | 9/10 | 10/10 | +28.24 pp |
| 15 | 10/10 | 10/10 | 10/10 | 10/10 | +13.95 pp |

## Reproduction

The NEMO2 work allocation stores the bulk tapes and trajectories under `analysis/first_hit_control_20261127/branch_exploration_20261201_r1`. Its publication manifest binds the exact copies used by the jobs. The shared discovery script came from `landmark_evidence/collect.py`, installed as `discover.py`, and the executor from `interior_execution/worker.py`. The two shared route helpers in this release came from project commit `4c14c5b6`, before the subsequent route-ranking experiment. The second parent was collected in parallel under the same per-parent filesystem lock. The dependent evaluator authenticated both banks before issuing any command. The sibling `branch_verify_20261201_r1` contains the separate field and trajectory verifier. [Execution manifest](release.sha256) · [Analysis manifest](analysis.sha256) · [Recompute aggregate scores](score.py)
