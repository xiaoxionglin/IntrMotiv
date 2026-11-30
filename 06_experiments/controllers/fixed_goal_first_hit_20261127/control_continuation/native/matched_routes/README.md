# Changing the request from a single fresh DMLab start

The two requests were issued at the same fresh DG0 history under each controller. The command-blind agent encountered both requested winners. Its two paths coincided until the shorter trial stopped at DG11 on decision 14. The one-step action table reached DG11 on decision 6 and DG4 on decision 119. The planner and the original actor trained to imitate it reached DG11 quickly, while their DG4 trials ran to the 256-decision limit. The two requests illustrate behavior on one history. The [complete pilot](../pilot_results.md) uses all requests at both starts.

![Decision-time paths to DG4 and DG11 from the same start](routes.png)

Each line connects recorded XY positions from one native execution. The star marks the common start. A circle marks the first requested DG winner and a cross marks the deadline. A relocation of more than 250 world units breaks the line. The independently recorded half-peak fields for each target are shown in pale blue and orange. A white bin had atlas observations but no mapped half-peak component of either target. A gray bin has unknown membership. Winner arrival may occur outside the mapped fields.

The selection uses the first pilot source (DG0, first repeat, discovery seed 51000) and DG4 and DG11, the two identities in the separately chosen DG4-to-DG11 action-conflict example. The two requests were selected to illustrate that question before inspecting these paths. All eight trajectories have verified start signatures. Each uses its own first-winner stopping time. The comparison of arrival order over all eligible pairs provides the quantitative steering test. [Receipt hashes and durations](inputs.json) · [Vector figure](routes.svg)

To regenerate the displayed figure from the compact measured coordinates and independently mapped field labels, run the following from the project root with the desktop SF_git interpreter.

```sh
PYTHONPATH=. python 06_experiments/controllers/fixed_goal_first_hit_20261127/control_continuation/native/matched_routes/figure.py
```

The optional runtime arguments `--packets` and `--atlas` regenerate [the figure inputs](routes.npz) from the native packet parent and the certified C05 common-panel field archive.
