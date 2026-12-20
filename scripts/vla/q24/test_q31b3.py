"""Synthetic regression checks for the retrospective scoring rules, CPU only."""
import unittest

import numpy as np

from scripts.vla.q24 import analyze_q31b3 as audit


class TestOfflineScoring(unittest.TestCase):
    def setUp(self):
        self.pos = np.zeros((15, 6, 3))
        self.pos[:, :, 2] = .04
        self.pos[0, :, 0] = .25
        self.plate = np.zeros((6, 2))
        self.lift = np.zeros((15, 6), bool)
        self.lift[1] = True
        self.hand = np.full((15, 6), .12)
        self.complete = np.ones(6, bool)

    def finish(self, radius=.04):
        return audit.finish(self.pos, self.hand, self.plate, np.zeros(6), self.complete, self.lift, radius)

    def test_end_checks(self):
        self.complete[1] = False
        self.lift[1, 2] = False
        self.hand[-1, 3] = .05
        self.pos[-11, 4, 1] = .006
        self.pos[:, 5, 2] = .09
        entry, stable = self.finish()
        self.assertEqual(entry.tolist(), [True, True, False, True, True, True])
        self.assertEqual(stable.tolist(), [True, False, False, False, False, False])

    def test_temporal_order_and_radius(self):
        self.pos[1:, 0, 0] = .045
        self.pos[0, 0, 0] = 0  # proximity before lift must not count
        self.assertFalse(self.finish()[0][0])
        self.assertTrue(self.finish(.05)[1][0])

    def test_zero_effect_under_paired_resampling(self):
        rng = np.random.default_rng(42)
        ids = rng.integers(0, audit.N, size=(100, audit.N))
        self.assertEqual(audit.bootstrap(np.zeros(audit.N), ids), [0, 0, 0])

    def test_auto_reset_and_early_termination(self):
        shape = (600, audit.N)
        d = {k: np.zeros(shape, bool) for k in ("c_thumb", "c_fing", "c_palm")}
        d.update(alive=np.ones(shape, bool), table_h=np.zeros(audit.N), d_g=np.full(shape, .1),
                 kept=np.zeros(audit.N, bool), fell=np.zeros(audit.N, bool),
                 obj_pos=np.zeros((*shape, 3)), obj_quat=np.zeros((*shape, 4)),
                 tips=np.zeros((*shape, 4, 3)), hand_q=np.zeros((*shape, 7)),
                 hand_tgt=np.zeros((*shape, 7)))
        d["obj_quat"][..., 0] = 1
        d["obj_pos"][..., 2] = .03
        d["obj_pos"][-1, :, 2] = .12  # reset at time limit
        d["alive"][11:, 0] = False
        d["obj_pos"][10:, 0, 2] = .09  # earlier reset in env 0
        d["d_g"][:, :2] = .02
        d["obj_pos"][2, 1:3, 2] = .1
        d["obj_quat"][4, 1] = [0, 1, 0, 0]  # tilt after rise must not count
        x = audit.score(d, "mj", np.zeros((audit.N, 2)))
        self.assertEqual(x["rise"].sum(), 2)
        self.assertEqual(x["lift"].sum(), 1)
        self.assertFalse(x["tip"].any())
        self.assertFalse(x["stable"].any())


if __name__ == "__main__":
    unittest.main()
