"""Requery an ordered route only on measurable sensory drift within a comparable group."""

import numpy as np

from order import OrderedRoutes


class MembershipRoutes(OrderedRoutes):
    def begin(self):
        super().begin()
        self.continuation_checks = 0
        self.discrete_unmatched = 0
        self.outside_radius = 0
        self.changed_action = 0

    def continuation_status(self, feature, state):
        """Compare a continuation row only against its current discrete observation group."""
        index = next((self.indices[k] for k in self.retrieval_keys(state) if k in self.indices), None)
        if index is None:
            return "discrete_unmatched"
        rows, tree = index
        pos = np.searchsorted(rows, self.cursor)
        if pos == len(rows) or rows[pos] != self.cursor:
            return "discrete_unmatched"
        if len(rows) <= self.neighbors:
            return "inside"
        # Compare float64 distances using identical operations for both rows. A tied
        # row can lie outside the KD-tree's returned indices and still be admissible.
        _, kth = tree.query(feature, k=[self.neighbors])
        delta = tree.data[[pos, kth[0]]] - np.asarray(feature, dtype=np.float64)
        row_sq, cutoff_sq = np.einsum("ij,ij->i", delta, delta)
        return "outside" if row_sq > cutoff_sq else "inside"

    def choose(self, feature, state, winner, goal, remaining, fallback):
        planned_action = None
        if self.cursor is not None and self.cursor < self.end and self.next_winner[self.cursor - 1] == winner:
            self.continuation_checks += 1
            status = self.continuation_status(feature, state)
            if status == "discrete_unmatched":
                self.discrete_unmatched += 1
            elif status == "outside":
                self.outside_radius += 1
                planned_action = int(self.action[self.cursor])
                self.cursor = None
        action = super().choose(feature, state, winner, goal, remaining, fallback)
        if planned_action is not None and action != planned_action:
            self.changed_action += 1
        return action

    def stats(self):
        return dict(continuation_checks=self.continuation_checks,
                    comparable=self.continuation_checks - self.discrete_unmatched, discrete_unmatched=self.discrete_unmatched,
                    outside_radius=self.outside_radius, changed_action=self.changed_action)


def MembershipBlindRoutes(*args, modal, **kwargs):
    """Apply the same drift check to the existing surrogate-goal, modal-fallback controller."""
    from expanded import BlindRoutes

    class BlindMembership(BlindRoutes, MembershipRoutes):
        pass

    return BlindMembership(*args, modal=modal, **kwargs)
