"""Execute a fixed action-consequence table using only pre-action DG and CA3."""
import numpy as np
import torch
from torch import nn

from .randomized_action_probe import state_codes


class ActionTable(nn.Module):
    def __init__(self, table, layout, expanded, action_count, *, blind=False):
        super().__init__()
        self.layout = layout
        self.expanded = expanded
        self.action_count = action_count
        if (expanded < 1 or layout.goals * expanded > layout.goal_start or
                table.shape != ((layout.goals + 1) ** 2, layout.goals) or
                not np.issubdtype(table.dtype, np.integer) or
                np.any((table < 0) | (table >= action_count))):
            raise ValueError("Invalid goal table or CA3 layout")
        if blind:
            # Smallest action ID breaks ties, as in the fitted tables.
            modal = np.apply_along_axis(lambda row: np.bincount(row, minlength=action_count).argmax(), 1, table)
            table = np.repeat(modal[:, None], layout.goals, axis=1)
        self.register_buffer("actions", torch.as_tensor(table.copy(), dtype=torch.long))

    def forward(self, core, goals, remaining):
        _, states = state_codes(core.detach().cpu().numpy(), self.layout.goals, self.expanded)
        actions = self.actions[torch.as_tensor(states, device=goals.device), goals]
        return torch.nn.functional.one_hot(actions, self.action_count).to(core.dtype)
