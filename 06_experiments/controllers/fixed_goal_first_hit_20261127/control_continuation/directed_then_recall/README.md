# Directed action selection followed by route recall

On four development resets, goal-specific action planning reached 48/60 requests with a 19.88-point ordering advantage. Retrieval from the original reward-free library reached 58/60 with a 4.29-point advantage. Both retrieval misses were DG4. This motivates a single generic policy switch. For the first 64 of 256 decisions use the corrected planner. If the goal is still outstanding, recall and check an observed route for the remaining 192 decisions. The switch is fixed across all goals. The quarter-budget choice was motivated by the existing DG4 timing audit; it has not been optimized. No new environment samples enter the library and no architecture weights change during evaluation. [Frozen protocol](protocol.md)

## Reserved native panel

On 16 independent exact resets the goal-aware handoff reached 223/240 initially absent targets within 256 decisions. Its matched blind version reached 215/240. The paired arrival difference was +3.33 percentage points (95% start-bootstrap interval −2.92 to +12.50). Mean time including misses was 79.72 decisions for both. The original corrected planner reached 167/240 in 114.38 decisions. Most of the gain in absolute arrivals is available to the blind fallback as well.

Changing the issued command increased requested-before-rival order by 11.61 points [5.63, 17.59], compared with zero for the matched blind version and +13.90 for the corrected planner. DG4 was reached on 7/15 requests versus 6/15 for blind, with +12.38 points of steering. DG2 and DG7 had negative order effects. All 240 noninitial trials were classified, excluding only the 16 goals already present. The intervals resample paired starts 20,000 times with seed 20261201, conditional on this donor and map.

The goal-aware paths entered an independently mapped field of the requested identity on 55/240 trials, versus 67/240 for the blind controller. Unsurveyed spatial bins occurred on 207 and 217 paths respectively. The paths used 151 and 117 distinct winner transitions. A requested winner can appear at several locations. [Matched outcomes, field audit and completed scheduler receipts](native.json.gz)
