from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.extend([str(HERE.parent/"ordered_routes"), str(HERE.parent/"route_memory")])
from feedback import FeedbackRoutes
from order import OrderedRoutes
from toy_feedback import library, run


def test_goal_steering_and_hidden_state_change():
    rows = run()
    by_mode = {(r["changing"],r["policy"]):r for r in rows}
    for changing in (False,True):
        assert by_mode[changing,"ordered"]["trials"] == by_mode[changing,"observe_only"]["trials"]
    assert [by_mode[False,k]["hits"] for k in ("ordered","feedback")] == [2,4]
    assert [by_mode[False,k]["order"] for k in ("ordered","feedback")] == [0.5,1.0]
    assert [by_mode[True,k]["hits"] for k in ("ordered","feedback")] == [4,2]


def test_rejections_reset_and_exhaustion_uses_fallback():
    agent = library(FeedbackRoutes)
    for _ in range(2):
        agent.begin()
        moves = [agent.choose([0], 0, 2, 0, 5-t, 4) for t in range(3)]
        assert moves == [0,1,4]
        assert agent.stats()["distinct_failed_witnesses"] == 2
        assert agent.stats()["fallbacks_after_exhaustion"] == 1


def test_failure_at_later_step_uses_retrieval_origin():
    # The first route wins at its first step but fails on its second. At the
    # original observation take another route. A different observation is free.
    a = FeedbackRoutes(np.array([[0.],[8.],[0.],[8.]]), [0,1,0,1], [0,1,2,3], [1,0,1,0],
                       [False,True,False,True], 2)
    assert a.choose([0],0,2,0,8,4) == 0
    assert a.choose([8],1,1,0,7,4) == 1
    assert a.choose([0],0,2,0,6,4) == 2
    assert a.choose([0.5],0,2,0,5,4) == 0


def test_observe_only_preserves_choices_on_arbitrary_sequences():
    rng = np.random.default_rng(108)
    n = 400
    args = (rng.integers(3,size=(n,2)), rng.integers(5,size=n), rng.integers(5,size=n),
            rng.integers(5,size=n), np.arange(n)%20==19, 4)
    old, observer = OrderedRoutes(*args), FeedbackRoutes(*args, feedback=False)
    for g in range(4):
        old.begin()
        observer.begin()
        for t in range(100):
            row = int(rng.integers(n))
            q = (args[0][row],args[1][row],int(rng.integers(5)),g,100-t,0)
            assert old.choose(*q) == observer.choose(*q)
        assert old.retrievals == observer.retrievals
        assert observer.stats()["changed_rows"] == 0
