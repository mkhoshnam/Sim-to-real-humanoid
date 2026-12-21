"""Scoring of cross-engine sensitivity predictors against a reference (Step 37 registered rule).

A predictor score and the reference C are (point, [lo, hi]) in fractions. An item is flagged when |point| >= 3 pp and the
95% interval excludes 0. A reference is dict(C=(point, [lo, hi]), E_mj=float, E_is=float); it is a flip (opposite
decisions) when it is flagged and the two engines' point effects have opposite signs.

Dec 21 correction: the as-run Step 37 analysis scored P4 agreement against the reference without the probe but took the
flips from the full data, which includes the probe. score() now uses one reference for every metric. Passing flip_ref
reproduces the as-run mixed verdict and exists only for that record (analyze_q37.py --p4_ref as_run).
"""
import numpy as np

TOL = 0.03


def flag(r, tol=TOL):
  pt, (lo, hi) = r
  return bool(abs(pt) >= tol and (lo > 0 or hi < 0))


def is_flip(ref, tol=TOL):
  return bool(flag(ref["C"], tol) and np.sign(ref["E_mj"]) != np.sign(ref["E_is"]))


def spearman(x, y):
  from scipy.stats import rankdata  # average ranks for ties
  rx, ry = rankdata(x), rankdata(y)
  return float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 0 and np.std(ry) > 0 else float("nan")


def score(rows, q, ref, flip_ref=None, min_agree=7, tol=TOL):
  """rows[i][q]: predictor score; rows[i][ref]: reference dict. All metrics use rows[i][ref] unless flip_ref is given."""
  fr = flip_ref or ref
  agree = sum(flag(r[q], tol) == flag(r[ref]["C"], tol) for r in rows)
  flips = [r for r in rows if is_flip(r[fr], tol)]
  caught = sum(flag(r[q], tol) for r in flips)
  sens = [r for r in rows if flag(r[ref]["C"], tol)]
  sign_ok = sum(np.sign(r[q][0]) == np.sign(r[ref]["C"][0]) for r in sens)
  rho = spearman([abs(r[q][0]) for r in rows], [abs(r[ref]["C"][0]) for r in rows])
  return dict(flag_agreement=int(agree), flips_caught=int(caught), flips=len(flips), sign_ok=int(sign_ok),
              sensitive=len(sens), spearman=rho, meets_answer_rule=bool(agree >= min_agree and caught == len(flips)))
