# Recovering the native pilot after a login interruption

From the repository root, run the following with the three frozen release archives in the input directory. The default window is one hour. The desktop runner verifies all archive and file hashes, retains their bytes throughout the watch, checks the three documented NEMO2 login hosts every two minutes, and makes a single key-based SSH connection after an SSH service greeting.

```bash
/home/xiaoxiong/miniforge3/envs/SF_git/bin/python \
  06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/native/recover_releases.py \
  --input-dir /tmp --output /tmp/intrmotiv-native-reconciliation-20261130 --minutes 90
```

The runner queries original jobs 8967780, 8967781, 8967782 and 8967822, verifies their stored identities, and invokes the frozen print-only and submission entry points for the distilled pilot, its conditional full dispatcher, and the physical scorer. Each package has a fixed destination in the existing allocated workspace. A durable attempt marker and the Slurm job/accounting names guard uncertain replies. A matching job without a validated receipt, or an interrupted registration missing receipts, stops that package for reconciliation. Previously complete registrations are imported by their saved IDs. Scientific steering and expansion decisions remain in the packages' original scorers.

The output folder records connection attempts in `monitor.jsonl`, confirmed scheduler readings and registrations in `remote_receipts.jsonl`, and optional downloaded evidence in timestamped `result_*` folders. The lightweight acknowledgements precede the trajectory transfer. The latest receipt and any optional download warnings survive an interruption during that transfer. An authentication error ends the runner and requires manual NEMO2 login confirmation under the project access rule.
