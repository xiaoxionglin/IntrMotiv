"""Index pooled histories and execute exact route recall after 16 observed actions."""

import argparse
from pathlib import Path

import deep_bank
from deep_bank import DEPTH


HERE = Path(__file__).resolve().parent


def query_key(packet):
    """Last observed directed edge, using only the two sensory keys and motor action."""
    return (bytes(packet["key"][DEPTH - 1]), int(packet["actions"][DEPTH - 1]),
            bytes(packet["key"][DEPTH]))


def make_bank(packets):
    from routes import Anchor

    bank = {}
    for packet in packets:
        key = query_key(packet)
        source = int(packet["winner"][DEPTH])
        if key not in bank:
            bank[key] = Anchor(source)
        if bank[key].source != source:
            raise ValueError("Different current winners under the same query key")
        bank[key].observe(packet["actions"][DEPTH:], packet["winner"][DEPTH + 1:])
    return bank


def act(block, mode, goals):
    import interior_worker

    packets, hashes = deep_bank.prepared(HERE)
    parents = list(deep_bank.BLOCKS)
    tapes_per_parent = 1 + len(deep_bank.NEW_TAPES)
    if len(packets) != tapes_per_parent * len(parents) or len(hashes) != len(packets):
        raise ValueError("Expected seven certified tapes at each parent")
    movements = list(map(int, deep_bank.prefix(block)))
    archive = packets[parents.index(block) * tapes_per_parent]
    reference = [(bytes(k), int(w)) for k, w in zip(archive["key"][:DEPTH + 1],
                                                      archive["winner"][:DEPTH + 1])]
    # Only signed reset validation uses the schedule. Both policies see the pooled bank.
    bank = make_bank(packets)
    interior_worker.run(mode, block, movements[-1], goals,
                        prepared_bank=lambda *_: (bank, hashes), query_prefix=movements,
                        reference_trace=reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("block", type=int, choices=deep_bank.BLOCKS)
    collect.add_argument("indices", type=int, choices=range(1, 7), nargs="+")
    evaluate = sub.add_parser("act")
    evaluate.add_argument("block", type=int, choices=deep_bank.BLOCKS)
    evaluate.add_argument("mode", choices=("aware", "blind"))
    evaluate.add_argument("goals", type=int, choices=range(16), nargs="+")
    args = parser.parse_args()
    if args.task == "collect":
        deep_bank.collect(args.block, args.indices)
    else:
        act(args.block, args.mode, args.goals)
