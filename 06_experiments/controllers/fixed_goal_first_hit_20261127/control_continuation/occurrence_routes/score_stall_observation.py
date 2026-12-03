"""Fit stall detection on exploration views and score untouched tape blocks."""
import argparse
import json
from pathlib import Path

import numpy as np

from score import tapes
from stall_observation import same_action_counts, stall_samples, stall_threshold


def run(root):
    data = [(block, stall_samples(tape)) for block, tape in tapes(root)]
    distance, stalled, actions = (np.concatenate(part) for part in zip(
        *(example for block, example in data if block < 44), strict=True))
    thresholds = [stall_threshold(distance[actions == a], stalled[actions == a]) for a in range(5)]
    rows = []
    for block, (distance, stalled, actions) in data:
        if block < 44:
            continue
        for action, threshold in enumerate(thresholds):
            use = actions == action
            called = distance <= threshold
            truth = stalled[use]
            previous = use[:-1] & use[1:]
            visual_repeat = [previous & ~called[:-1], previous & called[:-1]]
            repeated_twice = use[:-2] & use[1:-1] & use[2:] & called[:-2] & called[1:-1]
            prognosis = [[int(mask.sum()), int((mask & stalled[1:]).sum())]
                         for mask in visual_repeat]
            prognosis.append([int(repeated_twice.sum()), int((repeated_twice & stalled[2:]).sum())])
            rows.append(dict(block=block, action=action, trials=int(use.sum()), stalls=int(truth.sum()),
                             detections=int(called[use].sum()),
                             true_detections=int((called[use] & truth).sum()),
                             repeat_after_motion_and_stall=same_action_counts(actions, stalled, action),
                             repeat_after_visual_evidence=prognosis))
    return dict(thresholds=thresholds, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2))
