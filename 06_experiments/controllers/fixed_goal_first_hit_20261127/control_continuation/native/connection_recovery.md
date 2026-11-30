# Recovering the native pilot after a login interruption

The active job IDs and the evidence for replacing the original attempts are recorded in [the submission receipt](runtime_fix/submission.json). The four original jobs produced zero trial packets. Their discovery preflight required a SciPy import from the frozen fitting module. The replacement uses a hash-bound SciPy wheel installed in an isolated Python user base on the allocated workspace. The original actor, fitted probe, policy arrays, test, discovery seeds and command set are byte-identical.

The active workspace has a `native_runtime_scipy_20261130_r1` directory. Its `original/initial.json` preserves the original accounting and commands. Its `replacement.json` records new jobs and the dependency graph. [The replacement command](runtime_fix/replace_empty_pilot.py) validates the original terminal statuses and absence of any discoveries or sealed command packets, then imports the known replacement IDs on subsequent execution. The project accounting wrapper translates a bundled Slurm help flag used in the frozen launchers. The ten active job registrations are complete.

The earlier desktop recovery command below applies to the original receipts only. The default window is one hour. The runner verifies all archive and file hashes, retains their bytes throughout the watch, checks the three documented NEMO2 login hosts every two minutes, and makes a single key-based SSH connection after an SSH service greeting.

```bash
/home/xiaoxiong/miniforge3/envs/SF_git/bin/python \
  06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/native/recover_releases.py \
  --input-dir /tmp --output /tmp/intrmotiv-native-reconciliation-20261130 --minutes 90
```

The runner queries original jobs 8967780, 8967781, 8967782 and 8967822, verifies their stored identities, and invokes the frozen print-only and submission entry points for the distilled pilot, its conditional full dispatcher, and the physical scorer. Each package has a fixed destination in the existing allocated workspace. A durable attempt marker and the Slurm job/accounting names guard uncertain replies. A matching job without a validated receipt, or an interrupted registration missing receipts, stops that package for reconciliation. Previously complete registrations are imported by their saved IDs. Scientific steering and expansion decisions remain in the packages' original scorers.

The output folder records connection attempts in `monitor.jsonl`, confirmed scheduler readings and registrations in `remote_receipts.jsonl`, and optional downloaded evidence in timestamped `result_*` folders. The lightweight acknowledgements precede the trajectory transfer. The latest receipt and any optional download warnings survive an interruption during that transfer. An authentication error ends the runner and requires manual NEMO2 login confirmation under the project access rule.
