from types import SimpleNamespace

import numpy as np
import torch

from recover import projection_inputs


def test_projection_hook_records_input_without_changing_results():
    module = torch.nn.Linear(3, 2)
    actor = SimpleNamespace(encoder=SimpleNamespace(DG_projection=module))
    feature = torch.tensor([[1., 2., 3.]])
    expected = module(feature).detach()
    with projection_inputs(actor) as capture:
        out = module(feature)
        assert np.array_equal(capture.pop(), [1., 2., 3.])
        assert torch.equal(out, expected)
    module(feature)
    assert capture == []
