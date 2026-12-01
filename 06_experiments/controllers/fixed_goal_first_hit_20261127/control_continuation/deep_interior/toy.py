"""Use native Anchor/Replay on a fork reached after sixteen shared motor steps."""
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "anchor_routes"))
from routes import Anchor, Replay


def approach(hidden, aliased):
    # The first cue identifies the branch. In the alias condition it is gone
    # by the final two observations. Sixteen advances preserve the hidden branch.
    position = 0
    def observation():
        return (position, hidden if position == 0 or not aliased else -1)
    for _ in range(16):
        previous = observation()
        position += 1
    return previous, 2, observation()


def run(aliased, single_turn):
    bank = {}
    for hidden in (0, 1):
        key = approach(hidden, aliased)
        anchor = bank.setdefault(key, Anchor(2, goals=2))
        for tape in range(7):
            turn = 0 if single_turn else tape % 2
            successor = hidden ^ turn
            # The selected branch is absorbing. One continuation can witness only one goal.
            anchor.observe([turn, 2], [successor, successor])
    output = {}
    for blind in (False, True):
        grounded = 0
        hits = 0
        effect = 0
        for hidden in (0, 1):
            outcomes = []
            key = approach(hidden, aliased)
            for goal in (0, 1):
                agent = Replay(bank, blind)
                action = agent.choose(key, 2, goal)
                actual = hidden ^ action
                outcomes.append(actual)
                hits += actual == goal
                grounded += agent.route.winners[0] == actual
            effect += sum(int(outcomes[g] == g) - int(outcomes[1-g] == g) for g in (0, 1))
        output["blind" if blind else "aware"] = dict(requests=4, arrivals=hits,
                                                      reproduced_first_successor=int(grounded),
                                                      order=effect/4)
    return output


if __name__ == "__main__":
    cases = dict(identified=run(False,False), uncovered=run(False,True), aliased=run(True,False))
    assert [(r["aware"]["arrivals"],r["aware"]["order"]) for r in cases.values()] == [(4,1),(2,0),(2,0)]
    assert [r["aware"]["reproduced_first_successor"] for r in cases.values()] == [4,4,2]
    assert all(r["blind"]["arrivals"] == 2 and r["blind"]["order"] == 0 for r in cases.values())
    print(json.dumps(cases, indent=2))
