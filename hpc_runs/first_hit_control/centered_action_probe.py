"""Read-only intervention on action selection for saved projected grid weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .neural import digest, evaluate_readout
from .projected_grid import ENVIRONMENT, SETTINGS, ROOT, archived_path, finite_view, fixed_config, load_environment
from .stationary_readout import StationaryReadout, original_classes, summarize_trials


class RelativeAction:
    def __init__(self, model):
        self.model = model

    def __call__(self, memory, goal, remaining, route):
        if route == "continuing_main":
            return self.model(memory, goal, remaining, route)
        ids = torch.arange(memory.shape[1])
        keep = memory[0, :, 0] <= 0
        values = self.model(memory.expand(len(ids), -1, -1), ids, remaining, route)
        return values[goal] - values[keep].mean(dim=0)


def main(directory):
    torch.set_num_threads(1)
    grid = directory.parent / "projected_grid_r1"
    protocol = json.loads((grid / "pre_data_manifest.json").read_text())
    env = finite_view(load_environment(archived_path(grid, protocol, ENVIRONMENT)))
    cfg = fixed_config()
    decoder, action, _ = original_classes()
    output = []
    for seed in cfg.seeds:
        folder = grid / f"seed_{seed}/projected"
        weights = folder / "readout.pt"
        model = StationaryReadout(16, cfg, decoder, action, SETTINGS, action_count=4)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.eval()
        for policy, acting in [("raw", model), ("centered", RelativeAction(model))]:
            rows = evaluate_readout(acting, env, np.eye(16, dtype=np.float32), tuple(range(16)), cfg, seed)
            summary, _ = summarize_trials(rows, env, cfg)
            own = [r for r in rows if r["route"] == "first_hit"]
            output.append(dict(policy=policy, seed=seed, weights_sha256=digest(weights),
                               summary=summary, own_trials=own))
    with (directory / "centered_action_results.json").open("x") as stream:
        json.dump(dict(protocol_sha256=digest(directory / "centered_action_prediction.md"),
                       source_sha256=digest(Path(__file__)), trials=output), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory.resolve())
