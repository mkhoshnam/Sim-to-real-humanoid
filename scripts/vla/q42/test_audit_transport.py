"""CPU-only tests for the exploratory transport audit."""
import unittest
import numpy as np
from scripts.vla.q42.audit_transport import best_pass, extent
from scripts.vla.q42.audit_inspection_cue import DEFAULT, FINGERS, request


class ObservationCue(unittest.TestCase):
    def test_only_first_delivered_rise_with_both_fingers(self):
        x = np.zeros((10, 4, 63))
        x[:, :3, 53] = 1
        x[3:, :, 52] = .04
        x[:, :, FINGERS] = .5 - DEFAULT
        x[3:5, 1, 54] = .02
        x[:, 2, FINGERS[0]] = -DEFAULT[0]
        np.testing.assert_array_equal(request(x), [3, 5, 10, 10])
        np.testing.assert_array_equal(request(x[:4]), [3, 4, 4, 4])

    def test_first_detection_becomes_baseline(self):
        x = np.zeros((8, 1, 63))
        x[4:, :, 53] = 1
        x[4:, :, 52] = .12
        x[:, :, FINGERS] = .45 - DEFAULT
        np.testing.assert_array_equal(request(x), [8])


class AuditGeometry(unittest.TestCase):
    def test_support(self):
        a = np.sqrt(.5)
        q = np.array([[1., 0, 0, 0], [a, a, 0, 0], [0, 1., 0, 0]])
        np.testing.assert_allclose(extent(q, "cyl54x58", .029), [.029, .027, .029])
        np.testing.assert_allclose(extent(q, "box46x46x70", .035), [.035, .023, .035])

    def test_rotated_box(self):
        rng = np.random.default_rng(42)
        q = rng.normal(size=(64, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        from itertools import product
        from scipy.spatial.transform import Rotation
        corners = np.array(list(product([-.023, .023], [-.023, .023], [-.035, .035])))
        rotations = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        heights = (rotations @ corners.T)[:, 2, :].max(axis=1)
        np.testing.assert_allclose(extent(q, "box46x46x70", .035), heights)

    def test_multiple_attempts_and_terminal_state(self):
        p = np.array([0., .25, .48, .8, .2, .5, .76])[:, None].repeat(3, axis=1)
        c = np.array([0., 0., .003, .005, 0., .031, .025])[:, None].repeat(3, axis=1)
        live = np.ones_like(p, dtype=bool)
        live[6:, 1] = False
        live[3:, 2] = False
        np.testing.assert_allclose(best_pass(p, c, live), [.025, .003, -np.inf])

    def test_minimum_over_complete_passes(self):
        rng = np.random.default_rng(18)
        p = rng.random((40, 100))
        p[0] = 0
        c = rng.normal(size=p.shape)
        live = np.arange(len(p))[:, None] < rng.integers(1, 41, size=(1, 100))
        ref = []
        for u, h, alive in zip(p.T, c.T, live.T):
            values = [-np.inf]
            for i in np.flatnonzero(alive & (u >= .75)):
                j = np.flatnonzero(u[:i] <= .25)[-1]
                values.append(h[j+1:i+1].min())
            ref.append(max(values))
        np.testing.assert_allclose(best_pass(p, c, live), ref)
