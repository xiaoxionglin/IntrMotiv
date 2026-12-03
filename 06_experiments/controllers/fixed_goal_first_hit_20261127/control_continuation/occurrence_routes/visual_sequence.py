"""Align recent view sequences for goal-free occurrence matching."""
import numpy as np

from pose_belief import normalized_rows


class SequenceIndex:
    def __init__(self, packets, history=8, neighbors=32):
        self.history = history
        self.neighbors = neighbors
        self.views = normalized_rows(np.concatenate([
            p["projection_input"] for p in packets
        ]).astype(np.float32))
        self.actions = np.concatenate([np.r_[-1, p["actions"]] for p in packets])
        self.references = np.concatenate([
            offset + np.arange(history, len(p["actions"]) + 1)
            for offset, p in zip(np.cumsum([0, *[len(p["projection_input"]) for p in packets[:-1]]]), packets)
        ])

    def candidates(self, views):
        similarity = views @ self.views[self.references].T
        k = min(self.neighbors, len(self.references))
        sample = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(similarity, sample, axis=1), axis=1)
        rank = np.take_along_axis(sample, order, axis=1)
        return self.references[rank], np.take_along_axis(similarity, rank, axis=1)

    def match(self, view_sequence, actions):
        if len(actions) + 1 != len(view_sequence):
            raise ValueError("Actions and query views are not aligned")
        visual = normalized_rows(np.asarray(view_sequence, dtype=np.float32))
        stop = np.arange(self.history, len(view_sequence))
        batches = {"current": [], "history": [], "action_aligned": [], "candidate": []}
        previous = np.r_[-1, actions]
        for i in range(0, len(stop), 32):
            rows = stop[i:i + 32]
            candidates, current = self.candidates(visual[rows])
            similarity = np.empty((*current.shape, self.history), dtype=np.float32)
            matched = np.ones_like(similarity, dtype=bool)
            for j in range(self.history):
                lag = j + 1
                similarity[:, :, j] = np.einsum("nd,nkd->nk", visual[rows - lag], self.views[candidates - lag])
                aligned = previous[rows - j, None] == self.actions[candidates - j]
                matched[:, :, j] = aligned if j == 0 else aligned & matched[:, :, j - 1]
            count = matched.sum(axis=2)
            aligned_score = (similarity * matched).sum(axis=2) / np.maximum(count, 1)
            score = {"current": current, "history": (current + similarity.mean(axis=2)) / 2,
                     "action_aligned": np.where(count > 0, (current + aligned_score) / 2, current)}
            for name, value in score.items():
                batches[name].append(candidates[np.arange(len(rows)), value.argmax(axis=1)])
            batches["candidate"].append(candidates)
        return {name: np.concatenate(parts) for name, parts in batches.items()}
