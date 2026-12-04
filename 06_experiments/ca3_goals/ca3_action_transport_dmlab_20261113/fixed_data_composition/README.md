# Fixed-data sensory prediction and held-out action compositions

**Completed 4 December 2026.** Under this fixed-data protocol, the rank-2 tag
model performs worse than the parallel action register on the prespecified
unseen eight-action endpoint: active-DG mean squared error (MSE) is 51.46 versus
37.79. The paired difference is **13.67**, with a pointwise 95% bootstrap
interval of **9.81–17.60** across all ten optimizer seeds. Higher is worse.
This result does not support a rank-2 transport advantage in this test.

These are **20 separately accounted offline fits**, with zero additional
production DMLab runs. They are conditional on one sensory dataset and one
learned, frozen DG projection. The [80-cell production study](../README.md)
and its physical-control evaluation remain separate.

## Data, fitting and primary endpoint

The existing qualification common panel contains real DMLab observations and
executed actions. Export job `9013729` produced only DG/bypass features,
actions and episode boundaries; position and heading are excluded. Its encoded
panel SHA-256 is `9998c55cddb15236c5d7cd43359298be080813d96bb14e75b9410e97afe2c84e`.
The features comprise 16 DG coordinates, ten depth coordinates and three
numeric map-instruction coordinates. The latter are distinct from the worker's
DG target command.

PAR_LINEAR and TAG_R2 use the same ten learning seeds declared by the production
StudySpec. Fresh memory/predictor parameters are fitted for 100 chronological
passes through complete episodes 0–7, with recurrence 64 and the production
Adam settings and sensory replay loss. The source encoder, worker and manager
are not optimized. Differentiable replay uses numerical detached boundaries
and detached carry between chunks. The production recurrence and loss are
reused. The split and exact fitting support are audited before optimization.

Subsequent episode IDs supply test windows without crossing terminal boundaries.
All five actions and all 16 DG identities have fitting support. Of 347 scored
eight-action test windows, 263 contain words absent from every fitting episode.
The support audit conservatively includes chunk-boundary words. One- and
two-action words have complete fitting support and cannot support an unseen-word
claim. Held-out observation perturbation leaves fitted weights unchanged in the
focused test.

Job `9013914` completed all 20 fits in 16m44s. Original protocol SHA-256:
`320903c4a70b42da09fe22024e26005015b78b9fbc7592ccba6cec730c25322f`.
Aggregation `9014494` completed with all ten paired seeds. It uses 10,000 paired
bootstrap resamples with RNG seed 20261113; intervals are pointwise. Optimizer
seeds are the replication unit, not windows or independent environments.
No fit, seed or checkpoint was selected by performance.

![Paired unseen-composition error](figures/unseen_composition_contrast.png)

Each dot is one paired learning-seed difference on the 263 unseen eight-action
windows. The diamond is their arithmetic mean and the horizontal interval is
the existing paired-bootstrap 95% interval. Zero marks equal error. All ten
paired differences are positive. Source values are retained in
[paired contrasts](analysis/paired_contrasts.csv) and
[contrast summaries](analysis/contrast_summary.csv).

## Recursive prediction diagnostic

![Recursive sensory error](figures/recursive_prediction.png)

All test windows are included here, rather than only unseen words. Thin lines
show each of the ten fits; thick colored lines show arithmetic seed means.
Markers and line styles distinguish the models. The state-only fitted control
and persistence control are identical across model seeds on this fixed panel.
The state-only control is an affine ridge model fitted on training episodes,
using scalar CA3 and bypass, recursively updating both; its parameters and
compute are not matched to the trained predictors. Both axes are logarithmic;
no smoothing or clipping is applied. These diagnostic horizons were specified
before fitting, but the primary endpoint remains the unseen eight-action
comparison above.

| Active-DG MSE, all test windows | 1 decision | 8 decisions | 64 decisions |
| --- | ---: | ---: | ---: |
| Parallel register | 5.55 | 38.52 | $3.25\times10^8$ |
| Rank-2 tags | 5.65 | 53.87 | $1.44\times10^{10}$ |
| Fitted state-only control | 8.58 | 8.48 | 8.17 |
| Persistence | 9.87 | 8.57 | 8.77 |

Both predictors improve one-step active-DG error relative to these controls,
but recursive error grows sharply. This observation does not identify a unique
cause, and one-step improvement is not evidence for useful imagined control.
Forecasts recursively advance DG memory and the worker bypass without injecting
future observations. The active-event, zero-coordinate, bypass and candidate
action relabeling controls are retained in the complete
[scalar records](analysis/records.csv). Strata without active events remain
undefined rather than being scored as successful zero prediction.

## Post-hoc known-context check

After seeing recursive instability, job `9014708` re-evaluated the same 20
frozen predictors in 54s with **zero optimizer steps and zero new native
rollouts**. It holds the three map-instruction channels at their source-observed
values `[0, 0, 9]`, verified constant throughout the panel. Every changing depth
and DG component is still predicted. No future observation is supplied.
One-step DG forecasts remain unchanged; all weights remain bitwise unchanged.
Twenty focused local and remote tests passed.

| Known static instruction, all test windows | 8-decision active-DG MSE | 64-decision active-DG MSE |
| --- | ---: | ---: |
| Parallel register | 38.47 | $2.61\times10^8$ |
| Rank-2 tags | 51.05 | $2.11\times10^9$ |

Holding known context fixed reduces some error but does not resolve recursive
instability. On unseen eight-action words the post-hoc paired difference remains
positive: **10.93 [7.11, 14.79]**. This additional check does not replace the
primary result. Its [certificate](context_diagnostic/certificate.json)
verifies that every original primary-analysis row is unchanged. The post-hoc
protocol SHA-256 is
`83f99322e70e2874005726b0154bbceb87f08aa1fdb6149613932d327554b36c`.

## Scope and reproducibility

The result concerns fresh one-step-supervised predictors, the declared training
budget, one learned sensory representation, one dataset and one episode split.
It does not establish a universal limitation of action-conditioned recurrence,
rank 2, or other training objectives. It does not evaluate production-policy
reward, planning or physical goal-reaching. Those claims require the separately
executed 80-cell study and matched-start controls.

[Analysis provenance](analysis/analysis_manifest.json) binds the production
StudySpec fingerprint, offline protocol, all source-report hashes and complete
fit denominator. [Fit receipts](fits/fit_receipts.json) preserve the twenty
individual outcomes. Raw panels, model weights and logs remain under the
allocated NEMO2 workspace. This directory contains lightweight scalar artifacts.

[render_figures.py](render_figures.py) regenerates the figures from those CSVs
without refitting or new statistical estimation. It verifies all ten seeds and
seven horizons, uses a resolved scalable DejaVu Sans font, and preserves editable
[SVG](figures/recursive_prediction.svg) and [PDF](figures/recursive_prediction.pdf)
originals. The [figure manifest](figures/figure_manifest.json) records source
hashes, font, versions and encodings. Exported PNG previews were visually checked
for legibility, overlap and clipping, including a grayscale preview. Minimum
text remains 12.33 pt when the 1,217-pixel figure is displayed at 1,000 pixels
on a 220-PPI screen; the renderer checks this explicitly. Marker and line-style
differences retain the main distinction in grayscale.
