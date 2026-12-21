"""Unit tests of the predictor scoring rule (CPU): uv run python -m unittest tests.test_predictor_scoring"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/vla/q24"))
import predictor_scoring as PS  # noqa: E402


def ref(c, lo, hi, emj, eis):
  return dict(C=(c, [lo, hi]), E_mj=emj, E_is=eis)


def item(p4, full, held):
  return dict(P4=p4, full=full, held=held)


class FlagTest(unittest.TestCase):
  def test_flag_needs_size_and_interval(self):
    self.assertTrue(PS.flag((-0.05, [-0.08, -0.01])))
    self.assertFalse(PS.flag((-0.02, [-0.03, -0.01])))  # below 3 pp
    self.assertFalse(PS.flag((-0.05, [-0.10, 0.01])))  # interval includes 0

  def test_flip_needs_flag_and_opposite_signs(self):
    self.assertTrue(PS.is_flip(ref(-0.06, -0.09, -0.03, -0.01, 0.05)))
    self.assertFalse(PS.is_flip(ref(-0.06, -0.09, -0.03, 0.01, 0.07)))  # same direction
    self.assertFalse(PS.is_flip(ref(-0.06, -0.12, 0.01, -0.01, 0.05)))  # not flagged


class ConsistentReferenceTest(unittest.TestCase):
  """A borderline full-data flip disappears once the probe is removed from the reference."""

  def setUp(self):
    border_full = ref(-0.031, -0.060, -0.0005, -0.010, 0.021)  # flagged flip in the full data
    border_held = ref(-0.030, -0.070, 0.010, -0.010, 0.020)  # not flagged without the probe
    clear = ref(-0.08, -0.11, -0.05, -0.02, 0.06)
    quiet = ref(0.0, -0.02, 0.02, 0.01, 0.01)
    self.rows = [item((-0.01, [-0.05, 0.03]), border_full, border_held),  # probe misses the borderline item
                 item((-0.07, [-0.12, -0.02]), clear, clear)] + \
                [item((0.0, [-0.03, 0.03]), quiet, quiet) for _ in range(6)]

  def test_consistent_reference_uses_held_out_flips(self):
    s = PS.score(self.rows, "P4", "held")
    self.assertEqual((s["flag_agreement"], s["flips_caught"], s["flips"]), (8, 1, 1))
    self.assertTrue(s["meets_answer_rule"])

  def test_mixed_reference_reproduces_as_run_verdict(self):
    s = PS.score(self.rows, "P4", "held", flip_ref="full")
    self.assertEqual((s["flag_agreement"], s["flips_caught"], s["flips"]), (8, 1, 2))
    self.assertFalse(s["meets_answer_rule"])

  def test_flagging_nothing_cannot_pass_with_a_flip(self):
    rows = [dict(r, P4=(0.0, [-0.01, 0.01])) for r in self.rows]
    s = PS.score(rows, "P4", "held")
    self.assertEqual(s["flag_agreement"], 7)
    self.assertFalse(s["meets_answer_rule"])


if __name__ == "__main__":
  unittest.main()
