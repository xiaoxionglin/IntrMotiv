# NEMO accounting for the frozen goal-control releases

On November 30, 2026, `sacct -XnhP` printed its usage message and exited successfully on NEMO. The short option `-h` selects help in `sacct`. The explicit form `sacct -X --noheader -P` returned four allocation rows for the four original jobs. The different program `squeue` accepts `-h` for header suppression. [Slurm sacct options](https://slurm.schedmd.com/sacct.html) and [Slurm squeue options](https://slurm.schedmd.com/squeue.html).

| Consumer | Effect of the original query |
| --- | --- |
| Table scorer and subsequent full-cohort registration in `native/advance.py` | The parser skips help lines and falls back to the live queue. A retired job cannot pass the completed-packet check through that fallback. |
| Student pilot in `planner_distillation/native/schedule.py` | The parser expects three fields per row and can stop while unpacking the help text. Both the full-student decision registrar and full scheduler import this status function. |
| Physical pilot and full dispatch in `physical_audit/schedule.py` | Like the table scorer, it falls back to the live queue and loses accounting evidence for retired inputs. |
| Remote release recovery in `native/recover_releases.py` | Help text previously entered the accounting record and broke the job-name/work-directory lookup used to exclude duplicate submissions. The maintenance caller now uses separate explicit flags. |

The table rollout launcher `native/submit.py` reads the recorded discovery job ID for pilot `afterok` dependencies. A failed pre-rollout discovery and its cancelled dependents require explicit receipt reconciliation. The table scorer checks completed rollout packets and its own signed pilot outcome before full submission. The student scheduler separately recomputes the student's pilot gate. These checks continue to run in their original releases.

## Deployment and check

Place the executable `bin/sacct` ahead of the installed Slurm client on `PATH` in the registration process and its submitted dispatcher environments. The compatibility executable rewrites the affected initial option group and passes all other arguments, output streams, and exit status through to the installed client. The wrapper's SHA-256 is `d5912d29980d4364cbf22725853aaad75ded86f802b2ea390cae07fe8a5d3d18`.

```bash
study=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
export PATH="$study/native_runtime_scipy_20261130_r1/bin:$PATH"
command -v sacct
sacct -XnhP -j 8967780 --format=JobIDRaw,State,ExitCode
sacct -X --noheader -P -j 8967780 --format=JobIDRaw,State,ExitCode
```

Both accounting commands must return the same single pipe-delimited row beginning with `8967780|`. This checks the output contract even when a client returns zero for help.

The desktop test uses temporary stand-ins for the Slurm programs and calls the existing teacher, student, physical, and recovery functions with active, newly queued, completed, failed, or missing records. Run it in the source checkout with `python -m pytest -q -p no:cacheprovider test_sacct.py` from this directory.
