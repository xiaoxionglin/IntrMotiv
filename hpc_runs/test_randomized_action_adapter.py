import numpy as np
import pytest
import torch

from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable
from hpc_runs.first_hit_control.runtime_adapter import GoalLayout


def test_table_uses_distinct_trace_and_disregards_supplied_goal_slice():
    layout = GoalLayout(11, 8, 3)
    table = np.zeros((16, 3), dtype=int)
    table[1] = [1, 2, 2]
    table[3] = [2, 2, 1]
    core = torch.zeros(3, layout.width)
    core[:, 0] = 1
    core[:2, 3] = 1  # Distinct DG 1 in the preceding slot.
    core[:, 8:] = torch.tensor([0., 0., 1.])
    ids = torch.tensor([0, 1, 2])
    adapter = ActionTable(table, layout, 2, 3)
    assert adapter(core, ids, None).argmax(1).tolist() == [1, 2, 1]
    blind = ActionTable(table, layout, 2, 3, blind=True)
    assert blind(core, ids, None).argmax(1).tolist() == [2, 2, 2]


def test_bad_table_cannot_be_used():
    with pytest.raises(ValueError):
        ActionTable(np.full((16, 3), 3), GoalLayout(11, 8, 3), 2, 3)
