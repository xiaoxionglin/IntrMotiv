# Can an observed one-action opportunity interrupt a route to DG4?

The original 66,700-decision exploration bank contains 49 observed transitions from an initially absent DG4 to a DG4 winner, across 34 episodes. Fourteen were explicitly randomized actions. The held-out 37 episodes contain 29 factual arrivals on 33,229 initially absent decisions. Only four arrivals occurred among the 6,705 uniformly randomized actions. [Certified replay split and counts](results.json)

We asked whether information available before choosing an action identifies a sensory situation where replaying a previously successful action reaches DG4 on the next step. For each held-out origin, find a training observation in the same DG and CA3 trace code that preceded a one-step DG4 arrival. For an exact sensory match, select the action from the earliest such training row. As a stricter check, require all five training actions at the key and no observed failure for the selected action. For approximate retrieval, inspect the nearest 32 rows in the same code, measured in the existing standardized physical-bypass channels. Select the nearest DG4 witness, breaking ties among retrieved witnesses by replay index. Leave the action unspecified if the search returns no witness. Selectors used only training observations and observed consequences. [Executable audit](probe.py)

| Witness requirement | Held-out randomized opportunities flagged | Logged action agreed | DG4 reached on matching action |
| --- | ---: | ---: | ---: |
| Exact compressed state and physical-bypass sensor | 803 | 145 | 0 |
| Same exact key, all five actions tried and no conflicting outcome for selected action | 0 | 0 | 0 |
| Exact pre-command sensory and CA3 vector | 0 | 0 | 0 |
| Same compressed state and 32 nearest sensory examples | 101 | 18 | 0 |

All four actual randomized DG4 entries lay outside every trigger set. At three, the closest same-state training witness ranked 93rd, 261st or 109th by sensory distance. The remaining state had zero training entries into DG4. Only one of the four states had any training witness with the action that produced its observed entry. Other unexecuted actions at those starts have unknown outcomes. Counts use the archived primary DG winner and include every eligible uniformly randomized origin.

Across all held-out collector actions, approximate retrieval flagged 486 origins. The collector happened to execute its suggested action on 296 and reached DG4 on five of those. That mixed observational sample includes actions selected by the collector's exploration policy. Together with the randomized counts, it supplies insufficient evidence for interrupting navigation on an unfamiliar start using these witnesses. It leaves open whether collecting matched alternative actions at more prospective DG4 approaches could supply a transferable cue.
