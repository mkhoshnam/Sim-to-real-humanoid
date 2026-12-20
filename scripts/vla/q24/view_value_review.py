"""Retrospective feasibility audit. Reads existing results only. No robot or simulator imports."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'output/vla/view_value_review'
NAMES = ['kept', 'strict', 'abstain', 'wrong', 'moved', 'fall']
DRAWS = np.random.default_rng(12802).multinomial(256, np.full(256, 1 / 256), size=10000).astype(float)
HASHES = {}


def first_reading(instruction, first):
    # Both archives use the same two nouns and have one or two first-view candidates.
    noun = instruction.split()[3]
    assert noun in ('block', 'cylinder')
    scores = np.asarray(first['scores'])
    assert len(scores) in (1, 2) and ((scores >= 0) & (scores <= 1)).all()
    agree = scores if noun == 'cylinder' else 1 - scores
    k = first['index']
    assert agree[k] == agree.max()
    u, v = first['uv']  # chosen component centre from q22/identity.py
    assert np.isfinite([u, v]).all()
    return len(scores), agree[k], agree.min(), int(noun == 'cylinder'), u, v


def read_archive(folder, start, arms):
    meta, inputs, outcomes, triggered = {}, {}, {}, {}
    for arm in arms:
        xs, ys, ts = [], [], []
        for seed in range(start, start + 8):
            for r in range(3):
                path = Path('output/vla') / folder / f'{arm}_{seed}_r{r}.json'
                raw = (ROOT / path).read_bytes()
                HASHES[str(path)] = hashlib.sha256(raw).hexdigest()
                j = json.loads(raw)
                log = j['summary']['look']
                assert len(j['episodes']) == len(log) == 64
                for i, (e, l) in enumerate(zip(j['episodes'], log)):
                    # Metadata used only to reject unpaired or reordered records.
                    key = (seed, i)
                    value = [e[name] for name in ('instruction', 'pos', 'objects', 'plates', 'target', 'target_plate')]
                    assert e['env'] == i and e['pair']['id'] == i // 2 and meta.setdefault(key, value) == value
                    if i % 2:
                        prev = meta[seed, i-1]
                        assert prev[1:4] == value[1:4] and prev[4] != value[4]
                    xs.append(first_reading(e['instruction'], l['first']))
                    ts.append(l['trigger'] is not None)
                    wrong = e['first_lifted'] >= 0 and e['first_lifted'] != e['target']
                    ys.append([e['success'], e['success'] and not e['other_moved'],
                               l['final'] == 'abstain', wrong, e['other_moved'], e['fell']])
        # Each row is a whole layout, then repeat, then request.
        def pack(a):
            return np.array(a, float).reshape(8, 3, 32, 2, -1).transpose(0, 2, 1, 3, 4).reshape(256, 3, 2, -1)
        inputs[arm], outcomes[arm], triggered[arm] = pack(xs), pack(ys), pack(ts)[..., 0]
    for arm in ('look_raise', 'look_raise_abs'):
        if arm in inputs:
            name = 'rank' if arm == 'look_raise' else 'abs'
            assert np.array_equal(groups(inputs[arm])[name], triggered[arm])
    return inputs, outcomes


def groups(x):
    n, best = x[..., 0], x[..., 1]
    return dict(all=n > 0, rank=(n == 1) & (best < .5), extra=(n == 2) & (best < .5),
                single_ok=(n == 1) & (best >= .5), double_ok=(n == 2) & (best >= .5),
                abs=best < .5, passed=best >= .5)


def contrast(delta, mask):
    num = (delta * mask).reshape(256, -1).sum(1)
    den = mask.reshape(256, -1).sum(1)
    d = DRAWS @ den
    draws = (DRAWS @ num)[d > 0] / d[d > 0]
    return [round(float(v) * 100, 3) for v in (num.sum()/den.sum(), *np.quantile(draws, [.025, .975]))]


def compare(turn, stay, g):
    res = {}
    for label, m in g.items():
        row = dict(n=int(m.sum()), layouts=int(m.any(axis=(1, 2)).sum()))
        for i, name in enumerate(NAMES):
            t, s = turn[..., i], stay[..., i]
            row[name] = dict(t=int(t[m].sum()), s=int(s[m].sum()), pp=contrast(t-s, m))
        res[label] = row
    return res


def pairs(y):
    return y[..., :2].prod(axis=2)


def regression_probe(train, test_x):
    """CPU diagnostic only. Fit once on 108xx. No layout or outcome features."""
    x, y = train
    def features(z, spatial):
        n, best, worst, noun, u, v = np.moveaxis(z, -1, 0)
        main = [best, worst, noun]
        if spatial:
            main += [u, v, u*u, v*v, u*v]
        a = np.stack(main, axis=-1).reshape(-1, len(main))
        g = groups(z)
        h = np.stack([g[k] for k in ('rank','extra','single_ok','double_ok')], axis=-1)
        return a, h.reshape(-1, 4)

    def predict(spatial):
        a, b = features(x, spatial)
        avg, sd = a.mean(0), a.std(0)
        def design(m, h):
            centered = (m-avg)/sd
            return np.column_stack((h, centered, (centered[:, :, None]*h[:, None, :]).reshape(len(h), -1)))
        X = design(a, b)
        # Fixed shrinkage on all columns, training-only cut at training abs turn count.
        w = np.linalg.solve(X.T @ X + 32*np.eye(X.shape[1]), X.T @ y.flatten())
        k = int(groups(x)['abs'].sum())
        pred = np.sort(X @ w)
        threshold = (pred[-k-1] + pred[-k])/2
        out = design(*features(test_x, spatial)) @ w
        return (out > threshold).reshape(test_x.shape[:-1])
    return dict(scores_probe=predict(False), pixels_probe=predict(True))


def one_turn(t, s, x):
    """Matched language contrast across two separate episode resets, no shared robot memory."""
    g = groups(x)
    m = g['abs']
    # These are descriptive strata, NEVER deployment gates. Each constituent
    # abs decision can be made from its own delivered view and instruction.
    subsets = {'all': m.sum(axis=-1) == 1,
               'one_visible': g['rank'].any(axis=-1) & g['single_ok'].any(axis=-1),
               'two_visible': g['extra'].any(axis=-1) & g['double_ok'].any(axis=-1)}
    by_word = pairs(np.where(m[..., None], t, s))
    opposite = pairs(np.where(m[..., None], s, t))
    cylinder = x[..., 3].astype(bool)
    assert (cylinder.sum(axis=-1) == 1).all()
    cyl = pairs(np.where(cylinder[..., None], t, s))
    block = pairs(np.where(cylinder[..., None], s, t))
    assert np.array_equal((cyl+block)[subsets['all']], (by_word+opposite)[subsets['all']])
    result = {}
    for label, valid in subsets.items():
        row = dict(n=int(valid.sum()), layouts=int(valid.any(axis=1).sum()))
        for i, name in enumerate(NAMES[:2]):
            a, b = by_word[..., i], opposite[..., i]
            row[name] = dict(by_request=int(a[valid].sum()), reversed=int(b[valid].sum()),
                             cylinder_turn=int(cyl[..., i][valid].sum()), block_turn=int(block[..., i][valid].sum()),
                             both_turn=int(pairs(t)[..., i][valid].sum()), both_stay=int(pairs(s)[..., i][valid].sum()),
                             pp_vs_random=contrast((a-b)/2, valid),
                             pp_vs_turn=contrast(a-pairs(t)[..., i], valid))
        result[label] = row
    result['all_pair_repeats'] = {name: contrast((by_word[..., i]-opposite[..., i])/2, np.ones_like(m[..., 0]))
                                  for i, name in enumerate(NAMES[:2])}
    return result


def selector_check(t, s, x, train):
    # Synthetic mixtures use the first view from a third run. No online policy is evaluated.
    # Best-in-sample and leave-one-repeat-out lookups use outcomes, solely as noise diagnostics.
    diff = t[..., 1] - s[..., 1]
    g = groups(x)
    votes = diff.sum(axis=1, keepdims=True) - diff
    rules = dict(stay=~g['all'], turn=g['all'], rank=g['rank'], abs=g['abs'],
                 hindsight_same_trial=diff > 0, other_two_repeats=np.where(votes == 0, g['abs'], votes > 0))
    if train is not None:
        rules.update(regression_probe(train, x))
    ref = np.where(g['abs'][..., None], t, s)
    out = {}
    for key, mask in rules.items():
        y = np.where(mask[..., None], t, s)
        row = dict(turns=int(mask.sum()), changed=int(np.sum(mask != g['abs'])))
        for i, name in enumerate(NAMES[:2]):
            row[name] = [int(y[..., i].sum()), contrast(y[..., i]-ref[..., i], g['all'])]
            dp = pairs(y)[..., i] - pairs(ref)[..., i]
            row['both_' + name] = [int(pairs(y)[..., i].sum()), contrast(dp, np.ones_like(dp))]
        out[key] = row
    # Non-deployable diagnostic. For each held repeat, spend the same number
    # of turns as abs. Break other-repeat vote ties by abs, then random order.
    # Retain layout dependence across repeats in any descriptive averages.
    rng = np.random.default_rng(10809)
    priority = 2*votes + g['abs']
    totals = []
    for _ in range(250):
        order = (priority + rng.random(priority.shape)).transpose(1, 0, 2).reshape(3, -1).argsort(axis=1)
        mask = (order.argsort(axis=1) >= (512-g['abs'].sum(axis=(0, 2)))[:, None])
        mask = mask.reshape(3, 256, 2).transpose(1, 0, 2)
        assert np.array_equal(mask.sum(axis=(0, 2)), g['abs'].sum(axis=(0, 2)))
        totals.append(pairs(np.where(mask[..., None], t, s)).sum(axis=(0, 1)))
    out['other_repeats_same_turn_count'] = dict(turns=int(g['abs'].sum()),
        mean_both_counts=np.mean(totals, axis=0).tolist(),
        delta_pp_vs_abs=((np.mean(totals, axis=0)-pairs(ref).sum(axis=(0, 1)))*100/768).round(3).tolist())
    return out


def review(folder, start, split, tests, train=None):
    arms = sorted(set([split, 'look_raise'] + [a for pair in tests for a in pair]))
    x, y = read_archive(folder, start, arms)
    g = groups(x[split])
    result = dict(group_source=split, files=len(arms)*24, totals={}, comparisons={}, sensitivity={})
    for arm in arms:
        result['totals'][arm] = dict(
            both=pairs(y[arm]).sum(axis=(0, 1)).astype(int).tolist(),
            counts=y[arm].sum(axis=(0, 1, 2)).astype(int).tolist(),
            abs_disagrees=int(np.sum(g['abs'] != groups(x[arm])['abs'])))
    for a, b in tests:
        assert split not in (a, b)
        label = f'{a}-{b}'
        result['comparisons'][label] = compare(y[a], y[b], g)
        pair_delta = (pairs(y[a])-pairs(y[b]))[..., 1].mean(axis=1)
        result['sensitivity'][label] = dict(
            strict_pair_pp_by_seed=(100*pair_delta.reshape(8, 32).mean(axis=1)).round(2).tolist(),
            approx_layouts_3pp=int(np.ceil((1.96+.84)**2 * pair_delta.var(ddof=1)/.03**2)))
        if a in ('always', 'always_rank'):
            result['sensitivity'][label]['selector'] = selector_check(y[a], y[b], x[split], train)
            result['sensitivity'][label]['one_turn'] = one_turn(y[a], y[b], x[split])
    return result, (x[split], y['always'][..., 1]-y['hold'][..., 1])


def main():
    first, train = review('q28', 10800, 'look_raise', [('always', 'hold'), ('always_raise', 'always')])
    second, _ = review('q28a2', 10900, 'none', [('always', 'hold'), ('always_rank', 'hold_rank'),
                                                ('look_raise_abs', 'look_raise')], train)
    data = dict(metrics=NAMES, order='[difference in pp, 2.5%, 97.5%] over 10,000 paired layout resamples',
                q28=first, q28a2=second)
    assert len(HASHES) == 264
    assert data['q28a2']['totals']['look_raise_abs']['both'][0] == 425
    assert data['q28a2']['totals']['always_rank']['both'][0] == 376
    assert data['q28a2']['totals']['hold_rank']['both'][0] == 304
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / 'audit.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    (OUT / 'inputs.sha256').write_text(''.join(f'{v}  {k}\n' for k, v in sorted(HASHES.items())))
    print(f'Checked {len(HASHES)} files. Results in {OUT}')


if __name__ == '__main__':
    main()
