import importlib.util
from pathlib import Path

import numpy as np


spec = importlib.util.spec_from_file_location("history_prediction", Path(__file__).with_name("predict.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_separate_resets_and_cross_segment_support():
    # Two replicated approaches have identical last edges and different motor consequences.
    approach = [17, 34, 17, 34, 17, 34]
    truth = np.array([0, 0, 4] * 6)
    truth[[5, 11, 17]] = 5
    bank = dict(state=np.array([[first,51,68] for first in approach]).ravel(),
                terminal=np.tile([False,False,True],6), action=np.zeros(18,int),
                next_winner=truth, features=np.zeros((18,1)))
    labels = np.repeat([-1,-1,-1,-1,32,32],3)
    depth, predicted = audit.predict(bank,labels)
    assert predicted[17].tolist() == [4,5] and depth[17].tolist() == [1,2]
    assert depth[12].tolist()==[0,0]
    # Remove one training segment for the second approach. Its matching test tape cannot supply support.
    labels[9:12]=32
    depth, predicted = audit.predict(bank,labels)
    assert depth[17].tolist()==[1,1] and predicted[17].tolist()==[4,4]
