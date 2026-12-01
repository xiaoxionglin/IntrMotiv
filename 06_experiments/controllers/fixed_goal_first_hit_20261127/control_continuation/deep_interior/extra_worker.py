"""Fill an absent route from additional reward-free tapes, keeping witnessed routes fixed."""

import argparse
from pathlib import Path

import deep_bank
from native_deep import make_bank, query_key


HERE = Path(__file__).resolve().parent
BLOCK = 42
GOAL = 10
OLD_PER_PARENT = 1 + len(deep_bank.NEW_TAPES)
OLD_COUNT = len(deep_bank.BLOCKS) * OLD_PER_PARENT
REFERENCE = list(deep_bank.BLOCKS).index(BLOCK) * OLD_PER_PARENT


def make_extended_bank(packets):
    """Retain the first bank's choices and broadest tapes. Fill missing entries only."""
    if len(packets) != OLD_COUNT + 12:
        raise ValueError("The extension requires both original banks and twelve additional tapes")
    old = make_bank(packets[:OLD_COUNT])
    additions = make_bank(packets[OLD_COUNT:])
    key = query_key(packets[REFERENCE])
    missing = {key0: a.missing for key0, a in old.items() if a.missing}
    if missing != {key: [GOAL]}:
        raise ValueError("Original witness gaps differ from the registered panel")
    if set(additions) != {key} or additions[key].source != old[key].source:
        raise ValueError("Additional continuations do not reproduce the original approach key")
    for goal in old[key].missing:
        if goal in additions[key].routes:
            old[key].routes[goal] = additions[key].routes[goal]
    return old


def act():
    import extend
    import interior_worker

    packets, hashes = extend.prepared(HERE)
    bank = make_extended_bank(packets)
    movements = deep_bank.prefix(BLOCK)
    archive = packets[REFERENCE]
    stop = len(movements) + 1
    reference = [(bytes(k), int(w)) for k, w in zip(archive["key"][:stop], archive["winner"][:stop])]
    interior_worker.run("aware", BLOCK, movements[-1], [GOAL],
                        prepared_bank=lambda *_: (bank, hashes), query_prefix=movements,
                        reference_trace=reference)


if __name__ == "__main__":
    import extend

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("block", type=int, choices=[BLOCK])
    collect.add_argument("indices", type=int, choices=range(7, 19), nargs="+")
    evaluate = sub.add_parser("act")
    evaluate.add_argument("block", type=int, choices=[BLOCK])
    evaluate.add_argument("mode", choices=["aware"])
    evaluate.add_argument("goal", type=int, choices=[GOAL])
    args = parser.parse_args()
    if args.task == "collect":
        extend.collect(args.block, args.indices)
    else:
        act()
