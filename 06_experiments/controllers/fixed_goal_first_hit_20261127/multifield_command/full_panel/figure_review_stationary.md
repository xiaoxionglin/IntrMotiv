# Full-panel figure review · discounted readout and three-policy comparison

I inspected all seven stationary-cohort PNGs at their intended 1,000-pixel display width and verified each against both its native mapping and retrieval receipt. This cohort imports the same four PPO examples previously reviewed. The orange series in the native figures is the stationary discounted first-arrival readout. [Native mapping](../../runtime/full_stationary_results/figures/mapping.json) · [Retrieval receipt](../../runtime/full_stationary_results/retrieval.json)

| Native display | Visual check and scientific reading |
|---|---|
| [Requested arrival by DG](../../runtime/full_stationary_results/figures/per_goal_success.png) | All 16 goal rows and marker shapes are legible. The discounted controller reached DG0, DG5 and DG11 on 45/45 starts each, and DG4 on 16/45. With three matched histories per noninitial source, the per-goal denominator is 45 for both policies. |
| [Matched FIRST contrast](../../runtime/full_stationary_results/figures/per_goal_FIRST.png) | The title is clipped at the right and the theoretical scale compresses the points. The [corrected two-policy display](ordering_stationary/per_goal_first.png) shows the full title, distinct marker shapes and the same symmetric percentage-point scale as the [finite-horizon display](ordering_original/per_goal_first.png). Discounted FIRST ranged from −6.51 points for DG6 to +4.60 for DG14, with positive estimates for DG5, DG8 and DG14. Each point uses 630 matched competing-goal comparisons. |
| [Source-by-command arrival matrix](../../runtime/full_stationary_results/figures/source_target_success.png) | Both panels share the labeled 0–1 color scale and the initially satisfied diagonal is gray. All 240 off-diagonal cells per policy have three histories and identified outcomes. From source 0, discounted arrival was 1/3 for DG4 and 3/3 for DG10. PPO was 1/3 for both. The dark DG4 column persists for most source landmarks even as most other columns brighten. |

## Four matched trajectory pairs

The prespecified examples begin at $(1176.7,717.6)$ from DG0, repeat 0, seed 41000. I checked the shared physical axes, start dots, arrival stars, decision counts and legends for all four pairs. Every endpoint was observed, each path has one contiguous segment, and all samples lie within the plotted bounds. Each discounted path initially followed the same ten recorded positions, through decision 9. [Mapped paths](../../runtime/full_stationary_results/figures/mapping.json) · [Native first-event labels](../../runtime/full_stationary_results/fields/first_events.csv.gz)

| Requested DG | Matched outcomes and physical interpretation |
|---|---|
| [DG1](../../runtime/full_stationary_results/figures/trajectory_source_0_command_1.png) | PPO arrived at decision 18 at $(977.5,1013.8)$. The discounted policy circled before moving east and arrived at 101 at $(1416.1,1003.4)$. The independent panel never sampled the endpoint bin of the discounted policy. |
| [DG6](../../runtime/full_stationary_results/figures/trajectory_source_0_command_6.png) | PPO arrived at 23 at $(926.0,823.5)$ and the discounted policy at 26 at $(1071.1,1057.9)$. On the discounted trajectories the first position difference between commands 1 and 6 occurs at decision 15. |
| [DG10](../../runtime/full_stationary_results/figures/trajectory_source_0_command_10.png) | PPO arrived at 33 at $(1197.5,930.3)$ and the discounted policy at 37 at $(906.2,782.8)$. The discounted route matches the first 30 recorded positions of its DG1 route. |
| [DG15](../../runtime/full_stationary_results/figures/trajectory_source_0_command_15.png) | PPO arrived at 67 at $(961.9,776.7)$. The discounted policy arrived at 9 at $(971.4,715.5)$. Its short DG15 path is an exact position prefix of all three other discounted paths, so this early stopping point alone supplies no evidence for DG15-specific steering. |

All four discounted examples reached their DG. At the first hit for DG6, DG10 and DG15 the position fell in a sampled bin outside the corresponding half-peak field on both atlases. The DG1 endpoint was unmapped on both. [Winner calibration and held-out field stability](../winner_calibration/README.md)

## Combined landmark figure

The [full three-policy figure](../../runtime/full_local_followups/shared/landmark_control/landmark_control.png) is legible at 1,000 pixels wide. All 16 goal labels, both panel titles, the zero line, and the circle/square/triangle legend are visible. Horizontal marker offsets separate equal values. The companion caption defines the policies, deadline, units and denominators. For each point the arrival panel uses 45 noninitial trials and the FIRST panel uses 630 matched comparisons. Panel A shows 40/45 discounted arrivals for DG6 while panel B shows its −6.51-point matched ordering effect. Frequent arrival at DG6 and favorable command-dependent ordering therefore give different answers on these starts. [Caption](../../runtime/full_local_followups/shared/landmark_control/caption.md) · [Data and typography](../../runtime/full_local_followups/shared/landmark_control/mapping.json)
