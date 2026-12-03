"""Diagnostic upper reference for reaching regions by composing reward-free transitions."""
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path

import numpy as np

from route_order import first_region
from score import tapes


def pose_key(position, yaw, width):
    """Quantize movement pose into a position cell and a circular heading bin."""
    xy = np.floor(position[:, :2] / width + 0.5).astype(int)
    heading = np.floor((yaw % 360) / 15 + 0.5).astype(int) % 24
    return [tuple(x) for x in np.column_stack((xy, heading))]


def predecessors(origins, successors):
    graph = defaultdict(set)
    for a, b in zip(origins, successors):
        graph[b].add(a)
        graph[a]  # Retain origins with no observed incoming transition.
    return graph


def reachable(graph, targets, blocked, horizon=128):
    """Compute bounded first-goal reachability, refusing paths through a rival."""
    distance = {node: 0 for node in targets if node not in blocked}
    queue = deque(distance)
    while queue:
        node = queue.popleft()
        if distance[node] == horizon:
            continue
        for prev in graph[node]:
            if prev not in blocked and prev not in distance:
                distance[prev] = distance[node] + 1
                queue.append(prev)
    return distance


def zone(pos, centers, width, choice):
    """Certify target cells and reject cells that could intersect the rival."""
    distance = np.linalg.norm(np.asarray(pos)[:, None] - np.asarray(centers)[None], axis=-1)
    margin = width / np.sqrt(2)
    target = distance[:, choice] <= 200 - margin
    rival = distance[:, 1 - choice] <= 200 + margin
    return np.where(rival, 1 - choice, np.where(target, choice, -1))


def count_fold(packets, panel, block, width):
    reference, query = ([p for b, p in packets if b != block], [p for b, p in packets if b == block])

    def keys(p):
        return pose_key(p["position"], p["rotation"][:, 1], width)

    ref_keys = [keys(p) for p in reference]
    origin = [k for kset in ref_keys for k in kset[:-1]]
    successor = [k for kset in ref_keys for k in kset[1:]]
    terminal = np.concatenate([np.arange(len(p["actions"])) == len(p["actions"]) - 1
                               for p in reference])
    graph = predecessors(origin, successor)
    nodes = list(graph)
    query_key = [k for p in query for k in keys(p)[:-1:16]]
    query_pose = np.concatenate([p["position"][:-1:16, :2] for p in query])
    result = []
    for item in panel:
        centers = [t["position"] for t in item["targets"]]
        eligible = np.linalg.norm(query_pose[:, None] - np.asarray(centers)[None], axis=-1).min(axis=1) > 200
        xy = np.asarray(nodes)[:, :2] * width
        for choice in (0, 1):
            node_zone = dict(zip(nodes, zone(xy, centers, width, choice)))
            start_zone = np.array([node_zone[n] for n in origin])
            reached_zone = np.array([node_zone[n] for n in successor])
            recorded_first, _ = first_region(start_zone, reached_zone, terminal)
            direct = {origin[i] for i in np.flatnonzero((recorded_first == choice) & (start_zone == -1))}
            target = {n for n, z in node_zone.items() if z == choice}
            blocked = {n for n, z in node_zone.items() if z != -1 and z != choice}
            composed = reachable(graph, target, blocked)
            row = dict(goal=item["goal"], choice=choice, queries=int(eligible.sum()),
                       origin_supported=0, suffix=0, graph=0, added=0)
            for use, key in zip(eligible, query_key):
                if not use or node_zone.get(key) != -1:
                    continue
                row["origin_supported"] += 1
                row["suffix"] += int(key in direct)
                row["graph"] += int(key in composed)
                row["added"] += int(key in composed and key not in direct)
            result.append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    data = list(tapes(args.bank))
    panel = [x for x in json.loads((args.bank / "physical_panel.json").read_text()) if len(x["targets"]) == 2]
    print(json.dumps({width: [dict(block=block, **row) for block in range(32, 48)
                             for row in count_fold(data, panel, block, width)]
                      for width in (50, 100)}, indent=2))
