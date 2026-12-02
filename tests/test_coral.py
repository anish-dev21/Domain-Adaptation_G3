import unittest

import torch
from src.coral import coral_loss


class CoralTest(unittest.TestCase):
    def test_known_covariances(self):
        # Covariance diagonals (2, 0) and (0, 2). Squared distance 8, divisor 16.
        s = torch.tensor([[0., 0.], [2., 0.]], requires_grad=True)
        t = torch.tensor([[0., 0.], [0., 2.]], requires_grad=True)
        self.assertAlmostEqual(coral_loss(s, t).item(), 0.5)
        self.assertEqual(coral_loss(s, s).item(), 0)
        self.assertTrue(torch.autograd.gradcheck(coral_loss, (s.double(), t.double())))
