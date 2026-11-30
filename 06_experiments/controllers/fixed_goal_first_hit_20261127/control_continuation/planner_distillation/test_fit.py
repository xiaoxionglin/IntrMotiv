import numpy as np
import torch

from fit import action_logits, agreement
from hpc_runs.first_hit_control.projected_grid import fixed_config, SETTINGS
from hpc_runs.first_hit_control.stationary_readout import StationaryReadout, original_classes


def test_goal_vectorization_retains_each_native_action_index():
    torch.manual_seed(8)
    decoder, actions, _ = original_classes()
    config = fixed_config()
    model = StationaryReadout(3, config, decoder, actions, SETTINGS, action_count=4)
    memory = torch.rand((2, 3, config.memory_length))
    expected = torch.stack([model(memory, torch.full((2,), g)) for g in range(3)], dim=1)
    with torch.no_grad():
        torch.testing.assert_close(action_logits(model, memory), expected)


def test_common_action_agreement_does_not_imply_correct_command_choices():
    # The third command is already satisfied in both states and must be excluded.
    teacher = np.array([[1, 2, 3], [2, 1, 3]])
    blind = np.array([[1, 1, 3], [2, 2, 3]])
    current = np.array([2, 2])
    result = agreement(blind, teacher, current)
    assert result["eligible"] == 4
    assert result["ordered_different_action_pairs"] == 4
    assert result["teacher_agreement"] == .5
    assert result["per_goal_agreement"] == [1., 0., None]
    assert result["both_correct_given_distinct_actions"] == 0
    assert agreement(teacher, teacher, current)["both_correct_given_distinct_actions"] == 1
