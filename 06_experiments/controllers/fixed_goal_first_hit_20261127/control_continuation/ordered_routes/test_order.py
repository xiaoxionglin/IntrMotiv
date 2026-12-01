from pathlib import Path
import runpy
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"route_memory"))
from order import OrderedRoutes
run = runpy.run_path(str(Path(__file__).with_name("toy.py")))["run"]


def test_new_rivals_change_the_choice_only_while_unresolved():
    rows = run()
    assert rows["RouteLibrary"]["arrivals"] == rows["OrderedRoutes"]["arrivals"] == 3
    assert np.isclose(rows["RouteLibrary"]["order"], 1/3)
    assert rows["OrderedRoutes"]["order"] == 1
    assert rows["OrderedRoutes"]["first_action_after_rival"] == 0


def test_repeated_rival_counts_once_and_ties_use_duration():
    agent = OrderedRoutes(np.zeros((1,1)), [0], [0], [0], [False], 4)
    agent.times = np.array([[4, 1, 0, 3], [3, 1, 2, 0], [5, 1, 0, 0]])
    assert agent.rank(np.array([0,1,2]),np.zeros(3),0)==2
    agent.seen[2:] = True
    assert agent.rank(np.array([0,1,2]),np.zeros(3),0)==1
