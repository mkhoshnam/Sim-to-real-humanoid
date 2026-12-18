"""Parallel version of gr00t.data.stats.generate_rel_stats (same functions, same numbers, same cache file with the same
fingerprints): GR00T computes relative-action stats single-threaded (~1 h for 181k frames). Episodes are loaded in a
process pool; the statistics are computed exactly as in calculate_stats_for_key.
  uv run --no-sync python fast_rel_stats.py <dataset> [--check 40]   (run from ~/Mohammad/vla/Isaac-GR00T)"""
import argparse, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import real_g1_config  # noqa: F401  registers REAL_G1
from gr00t.data import stats as S
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionRepresentation

TAG = EmbodimentTag.REAL_G1
_L = {}


def _load(args):
    ds, key, ep = args
    if key not in _L:
        _L[key] = S.RelativeActionLoader(ds, TAG, key)
    return np.asarray(_L[key].load_relative_actions(ep), np.float32)


def stats_for(ds, key, n_ep, pool):
    tr = np.concatenate([t for t in pool.imap(_load, [(ds, key, e) for e in range(n_ep)], chunksize=8) if len(t)])
    return {"max": np.max(tr, axis=0), "min": np.min(tr, axis=0), "q01": np.quantile(tr, 0.01, axis=0),
            "q99": np.quantile(tr, 0.99, axis=0), "mean": np.mean(tr, axis=0), "std": np.std(tr, axis=0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--check", type=int, default=0, help="compare with GR00T on the first N episodes and exit")
    a = ap.parse_args()
    ds = Path(a.dataset)
    ac = S.MODALITY_CONFIGS[TAG.value]["action"]
    keys = sorted(k for k, c in zip(ac.modality_keys, ac.action_configs) if c.rep == ActionRepresentation.RELATIVE)
    n_ep = len(S.RelativeActionLoader(ds, TAG, keys[0]))
    with Pool(40) as pool:
        if a.check:
            for k in keys:
                ref = S.calculate_stats_for_key(ds, TAG, k, max_episodes=a.check)
                new = stats_for(ds, k, a.check, pool)
                print(k, "max abs diff", max(float(np.abs(np.asarray(ref[m]) - new[m]).max()) for m in ref))
            return
        path = ds / S.LE_ROBOT_REL_STATS_FILENAME
        st = S._load_stats_cache(path)
        fps = st.setdefault(S.STATS_FINGERPRINTS_KEY, {})
        for k in keys:
            print("relative stats", k, n_ep, "episodes", flush=True)
            st[k] = stats_for(ds, k, n_ep, pool)
            fps[k] = S._compute_relative_action_fingerprint(TAG, k)
        S._dump_stats_cache_atomic(path, S.to_json_serializable(dict(st)))
    print("wrote", path)


if __name__ == "__main__":
    main()
