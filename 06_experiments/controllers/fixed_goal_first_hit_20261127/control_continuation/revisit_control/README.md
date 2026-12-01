# Trying another action on a repeated state

At each new DG/CA3 state the controller takes the planned action for the requested goal. On repeat visits it picks another action with probability one half. Its blind counterpart uses the same random stream and the modal action without seeing the command. The static control uses the validated DG4 one-step column and exactly reproduced its previously executed native outcomes. [Frozen protocol and theory](protocol.md)

In the ambiguous ring, the static rule reached 50.0% and the revisit rule reached 61.7%, but the latter had only a +1.11-point ordering effect. Its finite-time steering remained weak. [Toy results](toy.json)

## Matched DMLab development starts

| How actions were chosen | Requested DG reached | Mean decisions including misses | Requested-before-rival effect | Mapped entries | Distinct directed winner transitions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static plan | 48/60 | 84.53 | +19.88 pp | 16/60 | 110 |
| Try another action after a revisit | 51/60 | 101.20 | +13.21 pp | 19/60 | 116 |
| Same revisit rule, command blind | 45/60 | 119.50 | +0.00 pp | 18/60 | 63 |

The goal-aware revisit rule changed arrivals by +3 versus the static plan and by +6 versus its own blind control. Its ordering effect changed by -6.67 percentage points relative to the static plan. DG4 was reached on 3/4 requests versus 3/4 blind. These four resets form a development panel on one frozen donor. All 192 assigned trials were included, including the initially satisfied commands for bookkeeping. The distinct-transition counts are descriptive of paths stopped at their requested winner. [Native outcomes, complete controls and atlas audit](native.json.gz)
