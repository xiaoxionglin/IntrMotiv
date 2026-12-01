# Checking a stored motor route against the current sensory observation

An action sequence can encounter each predicted DG winner yet reach an approach where its next turn has a different effect. In a multi-field DG, the correct winner at the latest frame certifies only one property of the current observation. The bypass readings used to retrieve the motor sequence are also available at this step. They supply a second test of whether its next stored row still resembles the live approach.

## A continuation test using the existing neighborhood

Let $i$ be the tape row containing the next planned action, and $x$ the current bypass vector in the bank's existing standardized coordinates. The original controller already ends the suffix at its predicted endpoint or a winner mismatch. When it would continue, take the existing comparison group for the current compressed state, previous compressed state and executed action if that group exists. Otherwise take the current-state group. These groups contain sensory observations available before actions. Define $r_k(x)$ as the distance to the $k$th-nearest row in that group, where $k$ is 32 or the group size, whichever is smaller.

If row $i$ belongs to that group and $\lVert x_i-x\rVert_2>r_k(x)$, abandon the rest of the suffix and use the original ordered goal-conditioned lookup from the current observation. A tie continues the route, including an identical feature row outside the tree's arbitrarily ordered list of 32 ties. If a group has at most 32 rows, each of its members is admissible. When the planned row lies outside the applicable discrete group, the radius of that group cannot establish sensory drift relative to comparable tape rows. Keep the existing winner-based continuation in that case. These choices preserve the initial lookup, competing-DG and deadline rules, fallback actions and original neighbor count. [Implementation](membership.py) · [Native registration](protocol.md)

The effect on arrival depends on what the newly acquired motor sequence does. In paired deterministic trials, let $J$ mean that the first such cancellation is reached; both controllers choose the same actions up to that point. With $B$ and $R$ denoting arrival under their respective subsequent strategies, the overall change equals $P(J)\,E[R-B\mid J]$ whenever $P(J)>0$. The archived association between an outlying observation and a wrong next winner is evidence about where to try a requery. It gives no identified sign for the conditional arrival change. A transient sensory fluctuation can trigger a switch when the stored turn still works.

## Executed two-decision fork

During reward-free discovery, forward always leads from winner 2 to winner 3; both motor mappings generate the same compressed states and first action. At the second decision, a distinct turn reaches each of targets 0 and 1, and the mapping reverses between the two approaches. Each sensory neighborhood has 32 witnessed arrivals at the fork, split equally between the two turns. In each test, the requested goal stays fixed across both decisions. The original and revised policies use the same 64 two-action tapes, sensory metric, route ranking and motor actions. Each policy receives two requests at each of two starts. The blind policies use the original internal-goal and modal-fallback code. [Simulation](toy.py) · [Outcomes](toy.json)

| Sensory observation at query and fork | Original arrival and order | With continuation check | Both blind policies |
|---|---:|---:|---:|
| Both identify the physical motor mapping | 4/4, +100 pp | 4/4, +100 pp | 2/4, 0 pp |
| Initial cue identifies the opposite mapping; fork cue is informative | 0/4, −100 pp | 4/4, +100 pp | 2/4, 0 pp |
| Initial cue is informative; transient fork cue identifies the opposite mapping | 4/4, +100 pp | 0/4, −100 pp | 2/4, 0 pp |

Every first action produced the predicted winner. The continuation check made four comparable decisions per condition. It changed all four turns in the second and third conditions and none in the stable condition. The order effect compares target-before-rival under a request for the target with the same event under the rival request. Here only one terminal identity can appear. A longer DMLab trajectory can encounter both rivals, making eventual arrival and command-sensitive order distinct outcomes.
