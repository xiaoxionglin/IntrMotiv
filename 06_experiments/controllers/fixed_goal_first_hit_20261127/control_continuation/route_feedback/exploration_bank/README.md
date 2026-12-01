# Does broader exploration help the same route controller reach DG4?

With the neural network, controller and memory size fixed, changing the reward-free exploration data raised DG4 arrivals from 7 to 10 on the development panel and from 2 to 11 on the replication panel, each out of fifteen.

The original reward-free library contained 49 transitions entering DG4 from a different winner or silence. The replacement library contains 106 such entries. Both have **66,700 stored transitions** and use the same sensory normalization, state codes, route-ranking algorithm, motor actions and native deadline. We replaced the final 16,384 original rows with 64 already collected goal-blind tapes from 16 other resets. The new tapes contain 68 entries into DG4. The replacement preserves 38 of the original entries. It changes the distribution of exploration histories and actions together. Collecting the tapes cost 16,384 exploratory steps, plus reset prefixes. [Signed bank composition](bank.json) · [Native comparison protocol](native_protocol.md)

On a toy graph with two goals, replacing one redundant row with a new route let the same lookup reach both goals, compared with one of two before replacement. The toy demonstrates how memory coverage can limit a route controller. An approximate sensory match at an unfamiliar DMLab reset still requires native testing. [Toy cases and boundary tests](test_bank.py) · [Reproduce the banks](pack_bank.py)

## What the extra entries changed in held-out replay

On the same 6,705 held-out randomized DG4 decision origins, the replacement bank found a route predicting immediate arrival at 518 origins versus 101 with the original. It found no route at 429 origins versus 888, and changed the first primitive on 2,738 queries. All four *observed* immediate DG4 entries lay outside the predicted immediate set for both banks. Among opportunities where the uniformly assigned first action agreed with a predicted immediate move, neither bank reached DG4 (0/105 replacement, 0/18 original). This is a one-decision diagnosis. The 256-decision native test evaluates whether the new experience improves navigation despite weak immediate localization. [Held-out support and matched actions for every DG](support.json)

## Development panel

On 16 unfamiliar starts excluded from both stored libraries, replacing the exploration rows raised DG4 arrival to **10/15**, versus **7/15** with original ordered recall and **7/15** with the replacement bank's goal-blind cycle. Five starts reached DG4 under both goal-aware policies, five only under the replacement, two only under the original and three under neither. Across all targets the respective arrivals were **234/240**, **231/240** and **222/240**. The replacement reached DG8 on 15/15 versus 14/15 originally, and DG13 on 14/15 versus 15/15. All other differences in arrival came from DG4.

The new bank's command-order effect was **+15.60 points [10.80, 20.77]**, with positive estimates for every DG. The original effect was +11.04 points, making the paired change +4.55 [−1.40, +10.42]. Mean time including misses was 50.25 decisions with the replacement, 49.43 originally and 68.04 blind. Fifty-six replacement paths entered a mapped field of the requested identity, 211 crossed unsurveyed bins, and the paths traversed 133 distinct DG transitions. These previously examined starts triggered the registered replication. [Development native outcomes and scheduler receipts](native.json.gz) · [Original matched starts](../../ordered_routes/expanded.json.gz)

## Replication on 16 different unfamiliar starts

The replacement bank reached **234/240** requests on the replication panel. The original bank reached **226/240** with the same controller, and the replacement bank's goal-blind cycle reached **230/240**. The 16 new reset seeds were disjoint from the development and replacement-tape seeds. These starts were familiar to a separately tested exact-start controller, but neither transfer bank contained their calibration tapes. The frozen donor and map were the same. [All 768 issued commands, field audits and verified Slurm receipts](replication.json.gz)

| Policy at the same starts | Requested DG by 256 | DG4 | Mean decisions including misses | Command-order effect |
| --- | ---: | ---: | ---: | ---: |
| Ordered recall with replacement bank | 234/240 | 11/15 | 48.91 | +12.92 pp |
| Ordered recall with original bank | 226/240 | 2/15 | 51.79 | +8.24 pp |
| Replacement bank with goal-blind cycle | 230/240 | 9/15 | 65.35 | 0.00 pp |

**DG4.** Changing the bank preserved both original successes, rescued nine misses and left four misses. Arrival improved by +60.0 percentage points [33.3, 86.7] over the original bank. DG4 command ordering improved from +0.48 to +35.24 points, a paired gain of +34.76 [19.52, 51.43]. Compared with the matched blind control, the new rule's DG4 arrival gain was +13.33 points [−20.0, +46.67]. Its DG4 ordering effect was +35.24 [19.52, 51.90]. This establishes command-dependent steering towards DG4 on the replication cohort. It leaves uncertainty about how much the command adds to the chance of eventual arrival.

**All identities.** The command-order effect was +12.92 points [7.38, 18.27] relative to blind, and the goal-aware agent used 16.44 fewer decisions per request [4.41, 29.38]. Each DG had a positive order point estimate; several individual intervals included zero. Across the two panels, the replacement reached 468/480 goals, including DG4 on 21/30, versus 457/480 and 9/30 with the original bank. The replacement-bank blind totals were 452/480 and 16/30. These totals use all noninitial commands. Each panel excluded sixteen initially satisfied requests and had no unresolved outcomes. Confidence intervals are paired 95% bootstrap intervals over starts within the reported panel.

**Remaining failures.** The four replication DG4 misses were at blocks 49, 50, 56 and 58. DG13 also missed at block 58 and DG1 at block 59. Separate native exact-start route trials had already reached the requested identities from all six of those same states, in 11–80 decisions. Thus all six are transfer failures at known reachable goals. Replacement, original and blind paths respectively entered independently mapped fields of the requested identity on 59, 52 and 57 of 240 paths, crossed unsurveyed bins on 182, 189 and 193, and used 137, 130 and 110 distinct DG transitions. The goal predicate in every test was any activation of the requested DG identity. [Executed reachability witnesses](../../anchor_routes/native.json.gz)

| DG | Replacement arrivals, development | Replacement arrivals, replication | Original arrivals, replication | Blind arrivals, replication | Replacement ordering, replication (95% interval), pp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 15/15 | 15/15 | 15/15 | 15/15 | +9.05 [3.33, 14.76] |
| 1 | 15/15 | 14/15 | 15/15 | 14/15 | +9.52 [-2.86, 23.33] |
| 2 | 15/15 | 15/15 | 15/15 | 15/15 | +7.62 [-4.29, 18.57] |
| 3 | 15/15 | 15/15 | 15/15 | 13/15 | +12.38 [-0.48, 24.29] |
| 4 | 10/15 | 11/15 | 2/15 | 9/15 | +35.24 [19.52, 51.90] |
| 5 | 15/15 | 15/15 | 15/15 | 15/15 | +19.05 [9.52, 29.05] |
| 6 | 15/15 | 15/15 | 15/15 | 15/15 | +15.24 [3.81, 26.67] |
| 7 | 15/15 | 15/15 | 15/15 | 15/15 | +13.81 [3.33, 26.19] |
| 8 | 15/15 | 15/15 | 15/15 | 15/15 | +16.19 [7.14, 27.62] |
| 9 | 15/15 | 15/15 | 15/15 | 15/15 | +13.33 [0.00, 26.67] |
| 10 | 15/15 | 15/15 | 15/15 | 15/15 | +20.00 [9.52, 30.00] |
| 11 | 15/15 | 15/15 | 15/15 | 15/15 | +1.43 [-9.05, 10.95] |
| 12 | 15/15 | 15/15 | 15/15 | 15/15 | +5.71 [-2.38, 13.81] |
| 13 | 14/15 | 14/15 | 14/15 | 14/15 | +10.95 [1.43, 20.95] |
| 14 | 15/15 | 15/15 | 15/15 | 15/15 | +4.76 [-7.62, 17.62] |
| 15 | 15/15 | 15/15 | 15/15 | 15/15 | +12.38 [-2.38, 26.67] |

## Reproduction

The native work allocation under `analysis/first_hit_control_20261127` holds the signed input tapes and bulk trajectories. `bank_fit_20261201_r1` contains the two generated banks, `bank_transfer_20261201_r1` contains the development runs, and `bank_replication_20261201_r1` contains the replication. Only the fixed-size replacement bank was deployed. The native runner validates its SHA-256 before every query shard. To reproduce the fit, put the original `landmark_evidence/fit.py` and `partition.py` on the Python import path and invoke `pack_bank.py ORIGINAL_LIBRARY LANDMARK_EVIDENCE_DIRECTORY OUTPUT_DIRECTORY`. The two native command lists are generated from the signed panel declarations. [Bank fit manifest](fit.sha256) · [Development panel](transfer_panel.json) · [Replication panel](replication_panel.json)
