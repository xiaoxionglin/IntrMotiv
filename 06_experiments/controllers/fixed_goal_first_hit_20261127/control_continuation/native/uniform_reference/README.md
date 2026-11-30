# Uniform random actions from the sealed fresh starts

The baseline takes each of the five native actions with probability one fifth on every decision, ignoring the requested DG. Commands issued at the same start share the same subsequent random draws. This produces one coherent comparison with the deterministic controllers at the original eight-frame action repeat. A uniform policy can still find requested landmarks often by chance. Its command-dependent FIRST contrast is exactly zero on each signed comparison because the two commands follow the same actions and positive DG winners until the first member of the pair is observed or the trial ends. Its arrival frequency and time are measured empirically. The [design](design.md) specifies the six random streams and stopping-time argument.

## Observed native random baseline

The six streams from NEMO job 8969700 reproduced all 48 sealed starts exactly and ran for 3,770 decisions. All 720 noninitial outcomes are known. No stream encountered a physical terminal before its final required observation.

| Histories | Arrivals / noninitial requests | Arrival rate | Mean decisions including deadline misses |
|---|---:|---:|---:|
| 34 from five seeds distinct from the pilot | 254/510 | 49.80% | 161.98 |
| Other 14, all from seed 51000 | 141/210 | 67.14% | 134.16 |
| Two screened histories within seed 51000 | 19/30 | 63.33% | 142.27 |
| All 48 | 395/720 | 54.86% | 153.86 |

On the five seed-disjoint streams, descriptive seed-bootstrap intervals were 45.05–56.25% for random arrivals and 147.12–173.29 decisions for mean time. Random actions reached DG0, DG11 and DG15 in every eligible history (32/32 each), DG9 in 31/32 and DG12 in only 4/31. Across all fresh starts, third-command trajectories exhibited one order for 3,991 of 5,040 unordered goal pairs and neither order for the other 1,049. All commands share a single trajectory per history, so observing both directions is impossible. The [full random results](native.json) give rates and times per DG. The [native request records](native_requests.csv) retain all 720 timestamps and misses.

On the two screened histories, the immediate policy and random baseline each reached 19/30 goals. The immediate policy took 8.63 more decisions per request on average and had a positive matched FIRST difference. The planner reached 21/30 goals and took 8.10 fewer decisions than uniform random. The trained decoder reached 27/30 and took 66.23 fewer decisions. The deterministic goal-blind comparator reached 13/30 and took 10.37 more decisions than uniform random. These comparisons use one pilot seed. The [prospective pilot report](../pilot_results.md) supplies the matched-command outcomes.

## What the archived discovery starts already established

The sealed data give the first occurrence of each eligible DG in a seed. A later occurrence retained as another start can therefore establish an exact arrival or an exact deadline miss from an earlier start. A goal first recorded before the starting time may return during the following 256 decisions. Such outcomes remain unknown in this first-discovery-only analysis.

| Histories | Noninitial requests | Confirmed arrivals | Confirmed misses | Unresolved |
|---|---:|---:|---:|---:|
| All 48 | 720 | 181 | 177 | 362 |
| 34 from seeds 51001–51005 | 510 | 104 | 141 | 265 |
| 14 from pilot seed 51000 | 210 | 77 | 36 | 97 |
| Two screened histories within seed 51000 | 30 | 13 | 7 | 10 |

[Partial results](partial.json) include all targets and timing bounds. [Per-request evidence](partial_requests.csv) keeps every noninitial command. The partial bounds use only the discovery certificate and do not count an unassessed request as a miss.

## Matched comparisons

The native reference extends each original random stream to the latest sealed start plus 256 decisions or the first physical terminal. The six streams require at most 3,770 decisions in total. The separate [registration receipt](registration.json) records the reviewed command, Milan CPU constraint and NEMO test. [Reference scoring](score.py) checks exact prefix bindings, detector observations, physical terminal handling and agreement with every archived bound.

[Candidate extraction](extract_commands.py) reads the authenticated own-command rows from the immediate, planned, distilled and blind policies. [Paired scoring](compare.py) holds the sealed starting observation, recurrent state, requested DG, action repeat and 256-decision budget fixed. For each request, an observed arrival contributes its first time and a known miss contributes 256. An unobserved terminal successor gives a time interval from the terminal decision to 256. The signed time difference is candidate minus uniform, so negative values mean faster arrival. All aggregate and per-goal results retain misses and unknowns. The 95% descriptive intervals resample whole discovery seeds, preserving within-seed and within-request pairing. Seed 51000 alone has no such interval.
