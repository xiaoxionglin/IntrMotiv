# What historical native trajectories reveal about the frozen planner

The original archive witnesses a requested-landmark arrival for **61 of 720** noninitial requests under the frozen planner. The other **659** outcomes at 256 decisions are unknown. The median longest exact action match is one decision. Each of the 16 landmark identities has at least one witnessed arrival. These are individual examples on historical starts. Estimating how much changing the command steers navigation still requires the prospective matched-command evaluation.

| Consecutive native decisions | Requests with an observed matching prefix at least this long | Requests whose arrival status by this deadline is known, including earlier hits |
|---:|---:|---:|
| 1 | 566 | 566 |
| 2 | 318 | 326 |
| 4 | 143 | 174 |
| 8 | 44 | 92 |
| 16 | 5 | 66 |
| 64 | 1 | 62 |
| 256 | 0 | 61 |

All 61 witnessed hits took 1–15 decisions. No timeout was established. The longest individual match ran for 66 decisions from DG0 repeat 0 under a request for DG6. The target had not appeared when the recorded action and planner diverged. The 48 initially satisfied requests are reported separately. The condition for arrival is the requested positive DG winner, so a witnessed hit can correspond to any field of that DG identity.

## Which parts of the trajectory are exact?

The transfer contains all 2,304 historical own-command paths from the source PPO actor, finite-horizon readout, and stationary readout. All three used each of the 16 commands on the same 48 starts. The original source receipts pin four matched-start files and eight native trajectory shards. The loader verifies matching seed, pre-command action prefix, six-dimensional start pose, initial DG vector and origin identity. Historical programs certified the whole observation and recurrent state before each command. All 92,500 repeated DG observations recorded at identical action prefixes agreed exactly. All 1,997 repeated six-dimensional poses at the first successor after a shared initial action also matched.

The first DG vector must be encoded into the saved **pre-observation** CA3 register. Shifting that register, clearing the first slot and adding the observed DG to its first eight slots reproduces the actual next CA3 state on all 100,000 valid transitions of the certified randomized native replay. All 113,600,000 float32 components and all 100,000 detailed table-state codes agreed exactly. The independently recovered winners also reproduce all 2,304 historical own-command first-hit times.

The candidate then selects its frozen action at each reconstructed state. A verified path ends at the first action mismatch, requested arrival or recorded end. Every witness starts from its own original reset and follows one uninterrupted recorded action history. Ground-truth DG signals and start poses come exclusively from the real archived DMLab trajectories. A path with an unobserved terminal successor would leave that successor unknown. No archived path ended at a physical terminal. Repeated measurements of the same action history supply consistency checks. These examples depend on the deterministic reset and action-to-observation behavior observed in the archive.

At the first decision, one start offered two distinct historical actions, 28 offered three, 18 offered four, and one offered all five. For DG11 at DG4 repeats 0 and 1, the existing table uses the same code 84 (no distinct recent DG) and selects action 2 for both the immediate and planned policies. At DG14 repeats 0 and 2, the previous distinct DGs are 6 and 0. Their detailed codes 244 and 238 yield actions 3 and 0 respectively under both policies.

## Reproduce

[inputs.json](inputs.json) pins the source paths and hashes. The read-only [extract.py](extract.py) takes that JSON on standard input and writes gzip bytes to standard output on a system with access to those archived NEMO workspace files. A successful exit verifies every original raw shard. The archived transfer used for these results is available on the desktop at `/tmp/intrmotiv-historical-exact-prefix-20261130.jsonl.gz`. Its transfer SHA-256 is recorded in [results.json](results.json).

From the project root, execute the following with the desktop SF_git interpreter.

```sh
dir=06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/historical_prefix
PYTHONPATH=. python "$dir/evaluate.py" /tmp/intrmotiv-historical-exact-prefix-20261130.jsonl.gz /tmp/intrmotiv-c05-randomized-replay-20261130/replay.npz
PYTHONPATH=. python -m pytest -q "$dir/test_evaluate.py"
```

[First-action support and signature by start](coverage.json) records historical coverage before the candidate is scored. [Initial actions](first_actions.csv) covers every candidate command at every start, including the 48 initially satisfied commands whose action entries are table lookups only. [Request witnesses](requests.csv) records longest exact matches, using a historical policy and command as the witness for every nonzero prefix. [Results](results.json) gives the complete per-goal denominator of 45 noninitial requests each. The [design](design.md) specifies the reconstruction, coverage and stopping rules.
