# Complete-panel recovery results

All six downstream stages completed successfully. The [original cohort](../full_original_results/retrieval.json), [stationary cohort](../full_stationary_results/retrieval.json), [shared local analyses](../full_local_followups/shared/completion.json), and [full physical scores](../../multifield_command/physical_crossings/full/) were retrieved and verified.

Sources 13 and 14 exhausted the first single-process recovery with native exit 134. The original four-source evaluation had also ended with exit 134. Source 12 completed in job 8963433 and source 15 in job 8963436. The new release preserves those completed sources, merges certified command-block receipts for sources 13 and 14, then executes the existing stationary fitted actor on the same four-source baseline. Both complete-panel analyses and their physical field scoring run as independent ordinary jobs after the corresponding native result is available.

The [mixed union](../full_original_results/recovered_source_union.json) accounts for 175,302 logical decisions in the fourth source group. Successful native and recovered executions physically consumed 226,461 decisions, including a single shared 2,007-decision scan for sources 13 and 14. The logical comparison counts the original 96-episode discovery once. The physical execution record counts every successful native singleton scan and every shared recovery scan once. It validates restored-prefix and trial decisions against the frozen native rows and retains lower and upper counts from interrupted recovery attempts. Earlier failed native jobs left no decision meter. Their IDs and excluded unknown costs remain explicit.

The new release uses the earlier verified analysis and field scoring modules. Only the fourth source directory and fresh output paths change. The stationary candidate's ordinary command, fit, tools and scientific flags are checked against its frozen launch script. NEMO qualification 8963723 passed all four fixtures, including a mixed native and command-block round trip with exact source-order and row-byte checks. Its ten printed reducer commands matched the local render. Each eligible native success is bound to its existing summary checksum.

| Stage | Job | Required predecessor |
| --- | --- | --- |
| Original source union | 8963732 | Certified original sources 13 and 14 from 8963685 |
| Stationary native evaluation | 8963733 | Original source union |
| Original complete-panel reduction | 8963734 | Original source union |
| Stationary complete-panel reduction | 8963735 | Stationary native evaluation |
| Original physical field scoring | 8963736 | Original complete-panel reduction |
| Stationary physical field scoring | 8963737 | Stationary complete-panel reduction |

The [frozen release](launch.json), [qualification receipts](rendered/qualification.json), and [submission receipt](rendered/submission.json) bind these jobs to output paths and dependencies.

For the complete analyses, pass this release's local `rendered/` directory via `--launch-dir` to the existing retrieval and desktop completion commands. Fetch each cohort's full evaluation bundle first. Its physical field retriever verifies the field score against that exact full aggregate, including the job's successful accounting. Raw native trial traces and native snapshots remain in the NEMO workspace.
