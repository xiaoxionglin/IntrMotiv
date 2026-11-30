# Could the observed routes serve every requested landmark?

Yes, when a selector knows what happened on each route from that exact start. The earlier three controllers individually showed zero or negative aggregate command steering, yet their archived paths contained a route to every one of the 720 requested landmarks. The four prospective pilot controllers likewise supplied a route to all 30 requests. This separates availability of usable actions in the pooled behavior from learning how to choose those actions for an unseen request and start.

| Available routes and retrospective selection | Witnessed requests | Mean decisions to target | Requested-before-rival advantage | Worst landmark advantage |
| --- | ---: | ---: | ---: | ---: |
| Historical, fewest competing landmarks encountered first | 720/720 | 38.27 | +66.03 pp | +46.67 pp |
| Historical, earliest target arrival | 720/720 | 16.26 | +53.41 pp | +46.35 pp |
| Fresh pilot, fewest competing landmarks encountered first | 30/30 | 13.53 | +77.62 pp | +53.57 pp |
| Fresh pilot, earliest target arrival | 30/30 | 9.40 | +69.52 pp | +42.86 pp |

Each choice specifies one uninterrupted prefix of a single observed path from that start. The outcome under a target command is determined by looking up what occurred on that prefix. Even choosing only by arrival time gave a positive requested-before-rival advantage for each of the 16 targets on each panel. For comparison, the learned one-step controller scored +9.52 points in the fresh pilot and the original actor trained to imitate the planner scored +5.71. The retrospective selector has advance knowledge of which path works at a particular start. It cannot be deployed at a new start without a way to predict that choice. The figures concern DG winner events.

The fewest-competitors rule is an exact maximum over the supplied routes conditional on reaching every target. Each distinct initially absent rival encountered before the target costs two signed comparisons after summing across all commands. The fastest rule trades some ordering advantage for shorter time to arrival. Both use the same candidate trajectories and fixed tie breaks. No new environment steps were taken. [Derivation](design.md) · [Scoring code](analyze.py) · [Historical route choices](historical.json.gz) · [Pilot route choices](pilot.json.gz)
