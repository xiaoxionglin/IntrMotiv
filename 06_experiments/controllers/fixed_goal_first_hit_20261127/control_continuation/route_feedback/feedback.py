"""Remember observed winner mismatches for the duration of a goal request."""
import numpy as np
from order import OrderedRoutes


class FeedbackRoutes(OrderedRoutes):
    def __init__(self, *args, feedback=True, **kwargs):
        self.feedback = feedback
        super().__init__(*args, **kwargs)

    def begin(self):
        super().begin()
        self.failed = {}
        self.route_origin = None
        self.route_start = None
        self.counts = dict(
            mismatches=0,
            mismatches_at_end=0,
            distinct_failed_witnesses=0,
            repeated_top_proposals=0,
            repeated_rows_executed=0,
            changed_rows=0,
            changed_actions=0,
            exhausted_groups=0,
            backoffs_after_exhaustion=0,
            fallbacks_after_exhaustion=0,
        )

    def choose(self, feature, state, winner, goal, remaining, fallback):
        if self.cursor is not None and self.next_winner[self.cursor - 1] != winner:
            self.counts["mismatches"] += 1
            self.counts["mismatches_at_end"] += int(self.cursor >= self.end)
            rejected = self.failed.setdefault(self.route_origin, set())
            if self.route_start not in rejected:
                self.counts["distinct_failed_witnesses"] += 1
                rejected.add(self.route_start)

        self.query = (int(state), tuple(feature), int(goal))
        self.top_proposal = None
        self.saw_exhaustion = False
        action = super().choose(feature, state, winner, goal, remaining, fallback)

        # rank() is called only when a retrieval group has at least one witness.
        # Its first preferred row is what the unchanged policy would choose now.
        if self.top_proposal is not None:
            self.route_origin = self.query
            self.route_start = self.cursor - 1 if self.cursor is not None else None
            if self.route_start != self.top_proposal:
                self.counts["changed_rows"] += 1
                self.counts["changed_actions"] += int(action != self.action[self.top_proposal])
            if self.route_start in self.failed.get(self.query, ()):
                self.counts["repeated_rows_executed"] += 1
            if self.saw_exhaustion:
                key = "fallbacks_after_exhaustion" if self.cursor is None else "backoffs_after_exhaustion"
                self.counts[key] += 1
        return action

    def rank(self, candidates, distances, goal):
        preferred = super().rank(candidates, distances, goal)
        if self.top_proposal is None:
            self.top_proposal = int(candidates[preferred])
        rejected = self.failed.get(self.query)
        if not rejected or candidates[preferred] not in rejected:
            return preferred
        self.counts["repeated_top_proposals"] += 1
        if not self.feedback:
            return preferred
        keep = np.array([i for i, row in enumerate(candidates) if row not in rejected], dtype=int)
        if not len(keep):
            self.saw_exhaustion = True
            self.counts["exhausted_groups"] += 1
            return None
        selected = super().rank(candidates[keep], distances[keep], goal)
        return keep[selected]

    def stats(self):
        """Counts from the current command, including the original actor's counters."""
        return dict(self.counts, retrievals=self.retrievals, fallbacks=self.fallbacks)
