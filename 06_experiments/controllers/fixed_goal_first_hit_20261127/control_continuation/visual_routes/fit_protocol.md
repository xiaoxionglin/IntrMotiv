# Frozen route observations and training tapes

The three route libraries share the 16,384 transitions collected by the existing reward-free [native tape collector](../landmark_evidence/collect.py). Four tapes of 256 actions start from each of blocks 32–47. The canonical loader verifies each tape against its collection release and authenticated start receipt. The packer also checks the release SHA-256, ordered tape-digest list, lengths and target codes against the original evidence. A transition pairs the observed action with the next observed DG winner. Its route can continue up to the final observed successor on that tape. The final row of each tape closes that route.

Each library indexes the same origin state, comprising the current winner and trace code. In all three, the sensory vector includes the 13 frozen bypass channels at core indices 1136–1148. The active channels enter the distance. The raw arm appends the 16 outputs immediately before DG thresholding. The rectified arm appends the 16 processed DG outputs at core indices 0, 71, …, 1065. These channels are available before issuing each action. Recorded successors label witnessed routes. Pose, future observations, exact start identity and the command are excluded from the sensory vector.

For each sensory group, the packer fits its mean and population standard deviation across the 16,384 training origins. Each channel with standard deviation greater than $10^{-8}$ contributes its z-score divided by the square root of the group's active channel count. Thus each group's contribution to squared distance is its mean squared standardized difference. Train-only scaling is shared by the stored origin and each execution-time query. The same bypass coordinates appear first in every arm. Multiplication by a common scale preserves bypass-only neighbor ranking in exact arithmetic. Exact winner and trace matching and the route selection rule are shared across the three feature interventions.

## Reproduction

Expose the existing collection analysis modules `landmark_evidence/fit.py` and `partition.py` on `PYTHONPATH` for the fit. Point `calibration` at the native directory holding `release.sha256` and `tapes/`. Its sibling `independent_planner_64_20261130_r1/` supplies the original start receipts.

```bash
python test_pack.py
python pack.py "$calibration" "$banks" --release "$fit_release"
```

The destination contains `{raw,rectified,bypass}/library.npz` and `banks.json`. The latter records all 64 input hashes, active channel counts and each library's path and SHA-256. A final `receipt.json` binds these four outputs to the fit release and the tape-collection release. At execution, `transform(sensor, visual, bank)` applies the stored transform to a single observation or a batch.
