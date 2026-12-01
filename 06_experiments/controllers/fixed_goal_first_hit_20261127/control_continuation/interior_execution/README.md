# Giving a command after the agent has already moved

After one left-turning or right-turning action, a route lookup that remembered its previous observation and action reached **55/64** chosen DGs. Using the current sensory and CA3 key alone reached **41/64**. Both methods used exactly the same reward-free experience. The four query origins came from two resets selected because opposite turns produced identical observable keys. In each pair the true headings differed by 33.79 degrees and the positions differed. Physical pose was used only to verify this difference. [Frozen protocol](protocol.md) · [Native paths, field audit and receipts](native.json.gz)

| Lookup at the time of the request | Requested DG reached within 255 decisions | Exactly reproduced stored action and winner sequence | Mean decisions including misses | Requested-before-rival effect |
| --- | ---: | ---: | ---: | ---: |
| Current observation alone | 41/64 | 32/64 | 113.95 | +16.88 pp |
| Previous observation and executed action, plus current observation | 55/64 | 64/64 | 96.70 | +11.25 pp |

The history-aware lookup reached all 55 goals witnessed from the same approach. For the other nine requests it followed the broadest recorded continuation and timed out. The sensory-only lookup treated every requested goal as witnessed because it pooled both turns. Half of its actual paths diverged from the selected tape. Remembering the previous action made playback reproducible; its ordering advantage decreased by 5.63 points. At the two origins with only one correctly matched continuation, the command had exactly zero ordering effect. The four history-aware panels had 16/16, 11/16, 14/16 and 14/16 arrivals. Their respective ordering effects were +25, 0, 0 and +20 points. Each goal was initially absent because no DG unit was active at these query origins.

Only two parent resets contributed these four correlated origins. DG4 was reached on 3/4 under either key. The history-aware paths visited an independently mapped field of their requested identity on 11/64 trials (7/64 sensory-only). The corresponding numbers of paths crossing unsurveyed bins were 47 and 21. Both path sets covered 66 distinct directed winner transitions. A toy with two motor mappings gave 4/4 versus 2/4, respectively. [Toy result](toy.json)

The physical scorer previously accepted only starts with an active DG. Its source check now accepts the reserved silent-state code only when the detector yields an empty initial winner set. A mismatched source in either direction still fails. Native scoring job 8975359 used the corrected verifier on all 128 existing trials. The initial scorer failed before producing an analysis. The native rollouts were retained. [Analysis integrity manifest](analysis.sha256)
