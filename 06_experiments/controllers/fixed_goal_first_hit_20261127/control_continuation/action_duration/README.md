# How long does a single goal-selected action steer DMLab exploration?

**One action selected by the frozen planning table affected which landmark appeared first, even after the original reward-free collector resumed.** Through 16 decisions, the requested landmark appeared before a rival an estimated 28.30% of the time after the action for the requested landmark and 25.65% after the action for the rival. On events occurring after the first decision, the advantage was 1.10 percentage points (episode-bootstrap interval 0.56 to 1.69). This tests one intervention at the collector's visited states. Repeated goal-conditioned actions during navigation change the distribution of states the controller encounters.

## Paired command intervention

We used the [frozen protocol](design.md) and scored all 6,718 randomized decisions from the 37 held-out episodes in the native C05 replay. Every horizon retains all 104,358 initially absent target requests, covering 1,518,420 directed target–rival comparisons. Each target request receives equal weight. At each decision the alternate action is selected by a uniform different, initially absent command. Each arm intervenes on the first action alone. All subsequent actions follow the original exploration collector, including its random overrides. Known terminals end the trial. The next episode contributes no outcomes to that trial.

| First action selected by | Budget in decisions | Target first with own command | Target first with alternate command | Difference, pp [95% interval] | Target estimates above zero |
| --- | ---: | ---: | ---: | ---: | ---: |
| Immediate-winner table | 1 | 3.78% | 1.60% | +2.18 [1.90, 2.46] | 16/16 |
| | 4 | 9.59% | 7.54% | +2.05 [1.59, 2.56] | 14/16 |
| | 16 | 27.77% | 25.65% | +2.11 [1.50, 2.73] | 14/16 |
| | 64 | 47.21% | 45.00% | +2.20 [1.45, 2.95] | 15/16 |
| Discounted planning table | 1 | 3.90% | 2.35% | +1.55 [1.31, 1.80] | 16/16 |
| | 4 | 10.18% | 7.94% | +2.24 [1.90, 2.61] | 15/16 |
| | 16 | 28.30% | 25.65% | +2.65 [2.03, 3.31] | 16/16 |
| | 64 | 46.81% | 44.61% | +2.20 [1.56, 2.89] | 16/16 |

The intervals resample entire held-out episodes and condition on this donor, map, training split and fitted policies. Individual landmark estimates vary in precision. At 64 decisions, eight of the 16 planning-table target intervals excluded zero on the positive side. The intervals are pointwise. [Complete per-landmark counts and intervals](results.json)

## How much comes from encounters after the first decision?

The cumulative score includes immediate encounters at every horizon. After seeing those estimates, we decomposed the same outcome into encounters on decision one and those strictly after decision one. Subtracting the short-window indicator from the long-window indicator on each original row retains every randomized start. Conditioning on survivors would select a group affected by the intervened action.

| First action selected by | Decisions 2–4, pp [95% interval] | Decisions 2–16 | Decisions 2–64 |
| --- | ---: | ---: | ---: |
| Immediate-winner table | −0.13 [−0.50, +0.26] | −0.06 [−0.63, +0.50] | +0.02 [−0.68, +0.73] |
| Discounted planning table | +0.69 [+0.48, +0.91] | +1.10 [+0.56, +1.69] | +0.65 [+0.07, +1.29] |

The planned first action shifted some subsequent encounter orders in the commanded direction. A score through 64 decisions includes any qualifying first encounter in that window, so it cannot locate an effect specifically at decision 64. DG winner events are the outcomes. Physical field entry and closed-loop navigation require separate tests.

The [scorer](score.py) verifies the raw replay, collector metadata, original split, frozen action tables, episode boundaries, window observability and one-step parity. Set `PYTHONPATH=.` at the repository root. Run `score.py --replay /tmp/intrmotiv-c05-randomized-replay-20261130` using the project Python, or pass the original replay directory. The [focused tests](test_score.py) cover endpoint handling, paired weighting and exact same-policy cancellation.
