"""Test whether reward-free temporal training improves visual place retrieval."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pose_belief import normalized_rows
from score import entry_indices, tapes
from score_projection import nearest
from visual_embedding import fit, projection


def frames(packets):
    return normalized_rows(np.concatenate([t["projection_input"] for t in packets]).astype(np.float32))


def transitions(packets, features):
    origin, successor, actions = [], [], []
    offset = 0
    for tape in packets:
        end = offset + len(tape["projection_input"])
        origin.append(features[offset:end - 1])
        successor.append(features[offset + 1:end])
        actions.append(tape["actions"])
        offset = end
    return np.concatenate(origin), np.concatenate(successor), np.concatenate(actions)


def entries(packets, features):
    poses, labels, embeddings = [], [], []
    offset = 0
    for tape in packets:
        i = entry_indices(tape["winner"])
        poses.append(tape["position"][i, :2])
        labels.append(tape["winner"][i])
        embeddings.append(features[offset + i])
        offset += len(tape["projection_input"])
    return np.concatenate(poses), np.concatenate(labels), np.concatenate(embeddings)


def grounding(train, test, before, after):
    ref_pose, ref_dg, ref = entries(train, before)
    goal_pose, goal_dg, query = entries(test, after)
    result = []
    for g in range(16):
        ref_idx, query_idx = np.flatnonzero(ref_dg == g), np.flatnonzero(goal_dg == g)
        report = dict(goal=g, queries=len(query_idx), supported=len(query_idx) if len(ref_idx) else 0,
                      within_100=0, within_200=0)
        if len(ref_idx) and len(query_idx):
            index = nearest(ref[ref_idx], query[query_idx], cosine=True)
            distance = np.linalg.norm(ref_pose[ref_idx[index]] - goal_pose[query_idx], axis=1)
            report.update(within_100=int((distance <= 100).sum()), within_200=int((distance <= 200).sum()))
        result.append(report)
    return result


def embeddings(data):
    training = [t for block, t in data if block < 44]
    probe = [t for block, t in data if block >= 44]
    a, b = frames(training), frames(probe)
    matrix, center, scale = projection(a)
    x, y = (a @ matrix - center) / scale, (b @ matrix - center) / scale
    supervision = transitions(training, x)
    yield "frozen", (a, b), {}
    yield "random_projection", (x, y), {}
    for mode in ("reconstruction", "inverse"):
        model, trace = fit(*supervision, auxiliary=mode == "inverse")
        with torch.no_grad():
            embedded = [model.embed(torch.as_tensor(z)).numpy() for z in (x, y)]
            query, successor, action = transitions(probe, y)
            prediction = model.actions(torch.as_tensor(query), torch.as_tensor(successor))
            mask = np.concatenate([np.full(len(t["actions"]), i % 2 == 0) for i, t in enumerate(probe)])
            observed_accuracy = float(np.mean(prediction.argmax(axis=-1).numpy()[mask] == action[mask]))
        yield mode, embedded, dict(training_loss=trace, uniform_probe_action_accuracy=observed_accuracy)


def run(root):
    data = list(tapes(root))
    training = [t for block, t in data if block < 44]
    probe = [t for block, t in data if block >= 44]
    result = {}
    for mode, keys, fit_metrics in embeddings(data):
        hits = grounding(training, probe, *keys)
        result[mode] = dict(grounding=hits, **fit_metrics) if fit_metrics else hits
    return result


def score_actions(root, panel, fallback):
    from score_belief_actions import score

    data = list(tapes(root))
    arms = {}
    for mode, (training, probe), _ in embeddings(data):
        if mode == "frozen":
            arms[mode] = data
            continue
        arm = []
        offsets = [0, 0]
        for block, tape in data:
            split = int(block >= 44)
            start = offsets[split]
            end = start + len(tape["projection_input"])
            arm.append((block, dict(tape, projection_input=(training, probe)[split][start:end])))
            offsets[split] = end
        arms[mode] = arm
    return score(data, panel, fallback, arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--actions", nargs=2, type=Path, metavar=("PANEL", "FALLBACK"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.actions:
        panel, fallback = args.actions
        with np.load(fallback) as archive:
            result = score_actions(args.bank, json.loads(panel.read_text()), archive["planned_action"])
    else:
        result = run(args.bank)
    print(json.dumps(result, indent=2))
