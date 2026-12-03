import numpy as np

from visual_graph import VisualGraph, prototype_prefix


def test_visual_graph_composes_without_pose_inputs():
    a, b, goal, rival = np.eye(4, dtype=np.float32)
    packets = [dict(projection_input=np.asarray([a, b]), actions=[1]),
               dict(projection_input=np.asarray([b, goal]), actions=[2]),
               dict(projection_input=np.asarray([a, rival]), actions=[3])]
    prototypes = prototype_prefix(np.vstack([p["projection_input"] for p in packets]), 4)
    model = VisualGraph(packets, prototypes)
    qa = model.assign([a])[0][0]
    assert model.solve([goal, rival], choice=0, horizon=2)[2, qa] == 1
    assert model.solve([goal, rival], choice=1, horizon=2)[2, qa] == 3
    assert model.solve([goal, goal], choice=0) is None
