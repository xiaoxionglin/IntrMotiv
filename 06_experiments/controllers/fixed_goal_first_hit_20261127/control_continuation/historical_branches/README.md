# Two pairs of native starts require different first actions for DG11

At both selected pairs of historical DMLab starts, a different primitive action was necessary to reach DG11 in one decision. The first pair establishes an exact limitation of the frozen table. Both DG4 starts have table state 84, yet their successful action sets are disjoint. Given equal weight to the two histories, any rule choosing from that state alone can attain at most 50% one-step success, even if it randomizes its action. The full-core student also selected action 2 at both DG4 starts. [Native branch outcomes](native_result/results.json) · [Frozen readout choices](student.json)

| Source and repeat | Seed | Prefix decisions | Table state | All primitives reaching DG11 | Planner choice | Student choice |
| --- | ---: | ---: | ---: | --- | --- | --- |
| DG4, 0 | 41000 | 0 | 84 | 3 | 2, miss | 2, miss |
| DG4, 1 | 41001 | 0 | 84 | 0, 2 | 2, hit | 2, hit |
| DG14, 0 | 41000 | 259 | 244 | 4 | 3, miss | 4, hit |
| DG14, 2 | 41002 | 33 | 238 | 0, 1, 3 | 0, hit | 3, hit |

All five primitives have observed outcomes at each of the four starts. Twelve native interventions supplemented the historical records. Four repeated an archived DG11-positive action, exactly reproducing the post-action 16-component processed DG vector and the six position and rotation coordinates in each case. The other eight resolved actions 1 and 2. Each trial first authenticated its complete original observation and recurrent signature and then restored its precise action prefix. All 12 physical successors were observed. The job used 876 prefix decisions and 12 test decisions with the original frame repeat of eight. [Selection and prior branches](inputs.json) · [Protocol](protocol.md) · [Completed NEMO job](native_result/accounting.json)

At the DG4 resets the 1,165-feature raw cores differed in 17 values. Eight entries in the DG4 trace changed from 34.3561 to 33.1862, and nine entries in the physical bypass differed. The goal slice was identical. The frozen student gave slightly different scores but selected the same primitive. At DG14 it chose successful actions on both starts, including action 4 where the planner failed. Each student choice was scored offline on a core whose bytes matched across all three native reconstructions of that start. Its success was then read off the complete executed action panel. [Four compressed core tensors](native_result/initial_cores.npz) · [Artifact hashes](native_result/receipt.json)

The histories were selected retrospectively because archived branches already showed action reversals. The new experiment establishes the one-decision conflict on these two pairs. It cannot estimate how often the conflict occurs among learned landmarks, identify physical field membership, or constrain policies that can take a longer route. The DG4 resets illustrate why an earlier motor action cannot disambiguate every such case. [Historical cohort audit](../physical_audit/branch_conflicts.md)
