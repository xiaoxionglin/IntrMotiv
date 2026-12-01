# Does a more predictable first move help a transferred route?

Prioritizing the route whose first winner was easiest to reproduce increased held-out successor agreement from **40.46% to 72.31%**, but reduced requested-goal arrival within 16 decisions from **32.23% to 28.40%**. The rule increasingly chose routes that predicted the same winner the agent could already see. The original controller predicted an unchanged first winner on 18.43% of supported requests, versus 73.96% after reranking. Immediate predicted arrival at the requested identity dropped from 23.92% to 0.39%. [Input hashes, measurements and intervals](results.json)

| Held-out outcome | Original ordered lookup | Prioritize first-successor agreement | Paired change in percentage points, 95% episode interval |
| --- | ---: | ---: | ---: |
| First DG winner matched the selected route, all supported requests | 40.46% | 72.31% | +31.85 [28.38, 35.29] |
| Requested DG reached on the first move, all requests | 3.18% | 1.04% | −2.15 [−2.45, −1.83] |
| Requested DG reached within 16, all requests | 32.23% | 28.40% | −3.83 [−5.76, −1.97] |
| Requested-before-rival command effect by 16, all requests | +1.39 pp | +0.26 pp | −1.13 [−1.54, −0.71] |
| First DG winner matched the selected route, DG4 requests with support | 46.24% | 62.58% | +16.33 [12.38, 20.45] |
| DG4 reached within 16, all DG4 requests | 1.27% | 1.34% | +0.07 [−0.37, +0.52] |
| DG4-before-rival command effect by 16, all DG4 requests | −0.30 pp | −0.16 pp | +0.14 [−0.51, +0.83] |

Every candidate already contained a training route to the goal. The selector estimated the probability of reproducing its first successor from other training episodes, conditional on its first action and neighbors in the existing sensory representation. In a toy with a misleading short route and a longer route with reproducible first step, reranking changed the first move and enabled arrival. In DMLab replay, selecting predictable first steps reduced command specificity. This test provides no support for using first-successor agreement as the primary route ranking. [Theory, toy and estimator](protocol.md) · [Executable comparison](probe.py)

Both methods used the same 66,700 training transitions and 32-neighbor lookup. The comparison used 6,718 held-out randomized action origins across 37 episodes, giving 104,358 noninitial requests. Of these, 103,456 had a route candidate. DG4 accounted for 6,705 requests and 5,817 candidate-supported requests. We used the original fallback on all 902 unsupported requests. Only the first primitive was intervened on. The next 15 decisions followed the reward-free collector. Actual randomized-action matching supplied the outcome estimates. The reported intervals resample complete held-out episodes and treat the trained library as fixed. Baseline actions matched the original implementation on 1,024 systematically spaced checks. Results concern new commands at cold retrieval and do not identify the effect of repeatedly reranking after a prediction error.
