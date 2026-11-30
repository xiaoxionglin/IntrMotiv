import unittest

import numpy as np

from evaluate import mixture_terms


class TestMixtureEstimator(unittest.TestCase):
    def test_two_step_intervention_matches_enumeration_at_unequal_propensities(self):
        # First action 0 terminates at goal 0. First action 1 offers a second choice.
        # Enumerate all three factual paths under the unequal behavior probabilities.
        first = np.array([0, 1, 1])
        second = np.array([0, 0, 1])
        live = first == 1
        mu = np.array([.25, .75, .75])
        mu_next = np.array([1, .2, .8])
        path_probability = mu * mu_next
        commands = np.array([[0, 1, 0]] * 3)
        terms = mixture_terms(np.full(3,2), np.array([0,3,3]), np.array([3,0,1]),
                              commands,commands,first,second,live,mu,mu_next)
        own, rival = terms["cumulative"]
        np.testing.assert_allclose(path_probability @ own, [1,1,0])
        np.testing.assert_allclose(path_probability @ rival, [0,0,0])
        repeated, switched = terms["second_choice_given_first_target"]
        np.testing.assert_allclose(path_probability @ (repeated-switched), [0,1,0])
        self.assertEqual(terms["eligible"].sum(),6)


if __name__ == "__main__":
    unittest.main()
