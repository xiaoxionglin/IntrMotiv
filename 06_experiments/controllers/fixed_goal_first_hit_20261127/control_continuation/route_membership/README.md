# When should the agent stop following a recorded route?

The original controller follows a recorded sequence of actions until the observed DG winner differs from the one recorded during exploration. The proposed change uses a second signal already available to the agent. If the winner still agrees, it asks whether the next stored step would still qualify as one of the 32 nearest sensory matches for the current state and recent action history. If the distance exceeds that neighborhood's radius, the agent looks up a route again. Equal distances keep the current route. When the discrete history has no comparable row, the agent retains its usual winner check. This adds no fitted parameter or sensory channel. [Controller](membership.py) · [Frozen comparison](protocol.md)

## When can changing the action help?

In a two-turn toy, the first move led to the same visible landmark under either of two hidden motor mappings. When the sensory change at the fork also signaled a reversal of the motor mapping, looking up a route again rescued all four requests. When only the sensory cue changed, the same intervention lost all four. Accurate detection of a changed observation can therefore produce an incorrect action. Each cell below contains arrivals out of four followed by the command's effect on target-before-rival order, in percentage points. [Derivation](theory.md) · [Executed toy](toy.json)

| Observation at the fork | Continue the stored route | Check its sensory neighborhood | Matched blind check |
| --- | ---: | ---: | ---: |
| Cue and motor mapping stable | 4/4, +100 | 4/4, +100 | 2/4, 0 |
| Cue and motor mapping both change | 0/4, −100 | 4/4, +100 | 2/4, 0 |
| Cue changes while motor mapping stays stable | 4/4, +100 | 0/4, −100 | 2/4, 0 |

## Do sensory deviations predict a wrong next winner?

The held-out DMLab replay supplied 1,367 origins at which two consecutive actions were randomized and both outcomes were observed before a terminal. We replayed each noninitial command through the first action and kept it when that action matched the recording, the predicted first winner agreed, and the route still had a step to execute. The resulting 1,577 command-specific continuation opportunities came from 339 distinct origins across the replay. One origin can contribute to several commands. The diagnostic used the original 66,700-row library. The subsequent native comparison used its same-size replacement, which includes more DG4 entries. [Replay audit and hashes](drift.json) · [Bank composition](../route_feedback/exploration_bank/bank.json)

| Next stored row versus live observation | Continuation opportunities | Matched second actions | Distinct origins of matched actions | Wrong next winner |
| --- | ---: | ---: | ---: | ---: |
| Same discrete history, inside sensory radius | 1,123 | 179 | 67 | 89/179 (49.7%) |
| Same discrete history, outside sensory radius | 244 | 65 | 31 | 55/65 (84.6%) |
| Different discrete group | 210 | 42 | 17 | 7/42 (16.7%) |

The outside-minus-inside difference was +34.9 percentage points, with a 95% episode-bootstrap interval of +15.0 to +52.7 across 37 held-out episodes. DG4 contributed only three scored outside cases and ten inside cases. Looking up the route again changed the proposed action on 81 of the 244 outside opportunities. Where the recorded second action agreed with continuing, 18/65 encountered the requested DG within sixteen subsequent decisions. Where it agreed with the fresh lookup, 21/60 did. Each group had one unresolved future, and the groups contain partly overlapping observations. Subsequent actions came from the exploration policy. Goal arrival under repeated use of the new controller requires a native trial. [Diagnostic implementation](drift_audit.py)
