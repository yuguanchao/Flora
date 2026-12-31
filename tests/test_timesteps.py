import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from models.fm import MappingNet
from run_timesteps import MID, TIMES, score_batches, variants


class Draw(nn.Module):
    def forward(self, x, eps=None):
        return x + torch.randn_like(x), None, None


class Velocity(nn.Module):
    def forward(self, x, t):
        return x + t[:, None, None]


class TimeTests(unittest.TestCase):
    def test_same_draw_as_each_original_single_time(self):
        model = MappingNet.__new__(MappingNet)
        nn.Module.__init__(model)
        model.args = SimpleNamespace(step_ratio=.5, max_length=1, use_features=True, test_batch_size=3)
        model.sigma_min, model.sigma_max = 1e-5, 1.
        model.motion_encoder, model.semantic_encoder = Draw(), Draw()
        model.velocity_predictor = Velocity()
        x = torch.arange(10).float().reshape(5, 2)
        fused = torch.arange(16).float().reshape(4, 2, 2)
        ids = [1, 3]
        path, mc, _ = score_batches(model.eval(), fused, ids, x, 93)
        np.testing.assert_array_equal(path[MID], mc[0])
        self.assertFalse(np.array_equal(mc[0], mc[1]))
        self.assertFalse(np.array_equal(path[0], path[-1]))
        for i, t in enumerate(TIMES):
            torch.manual_seed(93)
            model.args.step_ratio = t
            separate = [model.predict_zsl(b, ids, fused, None)["candidate_mse"] for b in x.split(3)]
            np.testing.assert_array_equal(path[i], torch.cat(separate).numpy())

    def test_votes_and_calibration(self):
        # First query: A wins three times but B has the lowest mean.
        # Second query: A and B tie with two votes, C only one. B beats A by mean.
        q = np.array([[[1,2,3], [1,3,2]], [[1,2,3], [1,3,2]], [[1,2,3], [9,1,2]],
                      [[9,1,3], [9,1,2]], [[9,1,3], [9,3,1]]], dtype=float)
        r = np.ones((5, 4, 3))
        r[0, :, 0] += 15
        r[1, :, 1] += 3
        mq = np.repeat(q[MID:MID+1], 5, 0)
        mr = np.repeat(r[MID:MID+1], 5, 0)
        v = variants(q, r, mq, mr, [1,1,2,2])
        np.testing.assert_array_equal(v["T3"].argmin(1), [0, 1])
        np.testing.assert_array_equal(v["T2"].argmin(1), [1, 2])
        np.testing.assert_array_equal(v["T0+S"], q[MID])
        np.testing.assert_array_equal(v["MC5+S"], q[MID])
        bias = r.mean((0,1)) - r.mean()
        np.testing.assert_allclose(v["T4"], q.mean(0) - .25*bias)
        mq[0, 0, 0] += 1
        with self.assertRaises(AssertionError):
            variants(q, r, mq, mr, [1,1,2,2])


if __name__ == "__main__":
    unittest.main()
