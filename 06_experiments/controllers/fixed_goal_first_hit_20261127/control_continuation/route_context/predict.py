"""Cross-reset successor prediction with one to four observed state-action edges."""
import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path

import numpy as np


BANK_SHA = "953da8a572c179df2fb5a36742d47d5b29c48481f7b4aeb4a1b9b2dab81eb087"
TAPE_START = 50316
ROWS_PER_RESET = 1024


def histories(state, action, terminal):
    past = deque(maxlen=4)
    for i, current in enumerate(state):
        yield (int(current), *reversed(past))
        past.append(5 * int(current) + int(action[i]))
        if terminal[i]:
            past.clear()


def predict(bank, heldout):
    """Match the observed action after choosing a history supported on other resets."""
    state, action, terminal, feature = (bank[k] for k in ("state", "action", "terminal", "features"))
    segment = np.r_[0, np.cumsum(terminal[:-1])]
    observed = list(histories(state, action, terminal))
    members = defaultdict(list)
    for i, history in enumerate(observed):
        for size in range(1, len(history) + 1):
            members[history[:size]].append(i)
    members = {key: np.asarray(idx) for key, idx in members.items()}
    predictions = np.full((len(state), 2), -1, dtype=int)
    depths = np.full_like(predictions, -1)

    for block in np.unique(heldout[heldout >= 0]):
        groups = {}
        for i in np.flatnonzero(heldout == block):
            h = observed[i]
            selected = []
            for depth in range(len(h) - 1, -1, -1):
                key = h[:depth + 1]
                condition = (key, int(action[i]))
                if condition not in groups:
                    idx = members[key]
                    idx = idx[heldout[idx] != block]
                    if depth > 1 and (len(idx) < 2 or segment[idx[0]] == segment[idx[-1]]):
                        idx = idx[:0]
                    groups[condition] = idx[action[idx] == action[i]]
                candidates = groups[condition]
                if not len(candidates):
                    continue
                # Earliest original row breaks a sensory-distance tie in both arms.
                if not selected or depth <= 1:
                    delta = feature[candidates].astype(float) - feature[i]
                    best = candidates[np.einsum("ij,ij->i", delta, delta).argmin()]
                    selected.append((depth, bank["next_winner"][best]))
                    if depth <= 1:
                        break
            if selected:
                depths[i] = [selected[-1][0], selected[0][0]]
                predictions[i] = [selected[-1][1], selected[0][1]]
    return depths, predictions


def summarize(bank, heldout, depths, predictions):
    truth = bank["next_winner"]
    changed = bank["state"] // 17 != truth
    result = {}
    blocks = np.unique(heldout[heldout >= 0])
    draws = np.random.default_rng(20261201).integers(len(blocks), size=(10000,len(blocks)))
    for label, scope in (("all", heldout >= 0), ("winner_changes", changed),
                         ("entries_to_DG4", changed & (truth == 4))):
        def counts(mask):
            served = mask & (depths[:, 0] >= 0)
            hits = predictions[served] == truth[served, None]
            return dict(total=int(mask.sum()), served=int(served.sum()),
                        correct=hits.sum(axis=0).tolist(),
                        depth=np.bincount(depths[served,1], minlength=5).tolist())
        by_block = [counts((heldout == b) & scope) for b in blocks]
        paired = np.array([x["correct"][1] - x["correct"][0] for x in by_block])
        denom = np.array([x["served"] for x in by_block])
        n = denom[draws].sum(1)
        intervals = 100 * paired[draws].sum(1)[n > 0] / n[n > 0]
        result[label] = dict(pooled=counts((heldout >= 0) & scope), by_block=by_block,
                             difference_pp_ci95=np.quantile(intervals,[.025,.975]).tolist()
                             if len(intervals) else None)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    args = p.parse_args()
    if hashlib.sha256(args.bank.read_bytes()).hexdigest() != BANK_SHA:
        raise ValueError("Unexpected route bank bytes")
    with np.load(args.bank) as archive:
        bank = dict(archive)
    labels = np.r_[np.full(TAPE_START,-1), np.repeat(np.arange(32,48),ROWS_PER_RESET)]
    if (len(labels) != len(bank["action"]) or not bank["terminal"][TAPE_START-1] or
            not np.array_equal(np.flatnonzero(bank["terminal"][TAPE_START:]),
                               np.arange(255,16384,256))):
        raise ValueError("Unexpected independent tape boundaries")
    depth, prediction = predict(bank, labels)
    print(json.dumps(dict(bank_sha256=BANK_SHA, blocks=list(range(32,48)),
                          results=summarize(bank, labels, depth, prediction)),indent=2))
