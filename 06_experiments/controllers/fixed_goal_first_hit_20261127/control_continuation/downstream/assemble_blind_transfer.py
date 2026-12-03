"""Reassemble independent blind trials without changing their reset or command schedules."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from belief_transfer import TEST, TRAIN, blind_commands, reset_seeds, worker_releases
from score_belief_transfer import validate_trial


def assemble(folder, seed, worker, shards):
    expected_commands = blind_commands(seed)
    expected_resets = reset_seeds(seed)
    rows = []
    metadata = None
    for start, stop in shards:
        assert start == len(rows) and start < stop <= TRAIN + TEST
        part = json.loads((folder / f"result_blind_{seed}_{start}_{stop}.json").read_text())
        trials = part.pop("rows")
        assert (part["arm"], part["seed"], part["inputs"]) == ("blind", seed, worker_releases(worker))
        if metadata is None:
            metadata = part
        assert metadata == part
        for index, row in zip(range(start, stop), trials, strict=True):
            validate_trial(row)
            assert (row["reset_seed"], row["goal"], row["training"]) == (
                expected_resets[index], expected_commands[index], index < TRAIN)
        rows.extend(trials)
    assert len(rows) == TRAIN + TEST
    return dict(metadata, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int, choices=(1, 2, 3))
    parser.add_argument("--worker", choices=("endpoint", "whole-cell"), required=True)
    parser.add_argument("boundaries", type=int, nargs="+")
    args = parser.parse_args()
    pairs = list(zip(args.boundaries[:-1], args.boundaries[1:], strict=True))
    result = assemble(args.folder, args.seed, args.worker, pairs)
    target = args.folder / f"result_blind_{args.seed}.json"
    with NamedTemporaryFile(mode="w", dir=args.folder, delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(result, f)
            f.flush()
            target.hardlink_to(temporary)
        finally:
            temporary.unlink()
