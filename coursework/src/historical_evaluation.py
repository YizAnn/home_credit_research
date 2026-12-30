"""Frozen holdout evaluation; fit on development, export aggregate results only."""
import argparse
import json
import time
import platform
import gc
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import lightgbm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from data_exploration import ID, Y, digest, split_data
from applicant_features import FeatureBuilder, prepare_main, read_columns, aggregate, CAT, NUM, SCORES, BU, PR, make_preprocessor
from credit_history import build_d
from model_comparison import verify, tree_frames, evaluate
from model_diagnostics import odds
from model_selection import sha

class WeightedRanking:
    """Compute weighted ranking metrics for paired bootstrap resamples."""

    def __init__(self, y, p):
        self.order = np.argsort(-p, kind='stable')
        s = p[self.order]
        self.starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
        self.pos = y[self.order].astype(float)
        self.loss = (y - p) ** 2

    def metrics(self, w):
        v = w[self.order]
        a = np.add.reduceat(v * self.pos, self.starts)
        b = np.add.reduceat(v * (1 - self.pos), self.starts)
        pa = a.sum()
        nb = b.sum()
        cp = np.cumsum(a)
        ct = np.cumsum(a + b)
        return np.array([np.sum(b * (cp - 0.5 * a)) / (pa * nb),
            np.sum(a * np.divide(cp, ct, out=np.zeros_like(cp),
            where=ct > 0)) / pa, np.dot(w, self.loss) / w.sum()])

def boot(y, preds, contrasts, n, seed, out):
    """Historical paired bootstrap implementation; not called by the course entry point."""
    names = list(dict.fromkeys((i for pair in contrasts for i in pair)))
    rs = [WeightedRanking(y, preds[i]) for i in names]
    idx = {v: i for i, v in enumerate(names)}
    pairs = np.array([(idx[a], idx[b]) for a, b in contrasts])
    rng = np.random.default_rng(seed)
    r = np.empty((n, len(pairs), 3))
    L = len(y)
    for j in range(n):
        w = np.bincount(rng.integers(0, L, size=L), minlength=L).astype(float)
        assert 0 < np.dot(w, y) < L
        m = np.array([s.metrics(w) for s in rs])
        r[j] = m[pairs[:, 0]] - m[pairs[:, 1]]
        if (j + 1) % 250 == 0:
            print('bootstrap', j + 1, flush=True)
    point = np.array([s.metrics(np.ones(L)) for s in rs])
    d = point[pairs[:, 0]] - point[pairs[:, 1]]
    rows = []
    for k, (a, b) in enumerate(contrasts):
        for z, metric in enumerate(['auc', 'ap', 'brier']):
            lo, hi = np.quantile(r[:, k, z], [0.025, 0.975])
            rows.append(dict(first=a, second=b, metric=metric, estimate=d[k, z],
                lower95=lo, upper95=hi, resamples=n))
    pd.DataFrame(rows).to_csv(out / 'paired_bootstrap.csv', index=False)

def run(root, base, private):
    """Historical holdout evaluation entry point, retained for provenance only."""
    t = time.monotonic()
    out = base / 'outputs/phase5'
    out.mkdir(exist_ok=True, parents=True)
    f = json.loads((base / 'configs/phase5_freeze.json').read_text())
    g = json.loads((base / 'outputs/feature_groups_abcd.json').read_text())
    m = json.loads((base / 'outputs/phase1_split_manifest.json').read_text())
    v = json.loads((base / 'outputs/phase4b/specification.json').read_text())
    assert f['status'] == 'frozen_before_holdout' and (not f['holdout_evaluated']) and (len(f['models']) == 12) and (f['bootstrap']['resamples'] == 2000)
    for path, key in {'outputs/feature_groups_abcd.json': 'feature_groups_sha256', 'outputs/phase1_split_manifest.json': 'split_manifest_sha256', 'outputs/phase4c/verification.json': 'phase4c_verification_sha256', 'outputs/phase4c/sensitivity_fold_metrics.csv': 'phase4c_results_sha256'}.items():
        assert sha(base / path) == f[key], path
    versions = dict(python=platform.python_version(), numpy=np.__version__,
        pandas=pd.__version__, sklearn=sklearn.__version__,
        lightgbm=lightgbm.__version__)
    assert versions == v['versions'], versions
    source = json.loads((base / 'outputs/phase4c/source_verification.json').read_text())['source_sha256']
    assert all((sha(root / name) == h for name, h in source.items()))
    raw = read_columns(root / 'application_train.csv', [ID,
        Y] + CAT + NUM + SCORES)
    dev, hold = split_data(raw[[ID, Y]])
    dev = dev.sort_values(ID).reset_index(drop=True)
    hold = hold.sort_values(ID).reset_index(drop=True)
    ids = hold[ID].to_numpy()
    assert len(ids) == m['holdout_n'] and digest(ids) == m['holdout_id_sha256'] and (not np.intersect1d(ids, dev[ID]).size)
    print('freeze, versions, source and split hashes verified', flush=True)
    private.mkdir(exist_ok=True, parents=True)
    dp = private / 'development.csv'
    hp = private / 'holdout.csv'
    if not dp.exists():
        x, y, _, qa = FeatureBuilder(root).build(m)
        d, q = build_d(root, x[ID].to_numpy())
        x = x.merge(d, on=ID, validate='one_to_one', how='left', sort=False)
        del d
        assert qa['history'] == json.loads((base / 'outputs/phase2a_audit.json').read_text())['history']
        assert q == json.loads((base / 'outputs/phase2b_audit.json').read_text())['sources']
        x.assign(TARGET=y.to_numpy()).to_csv(dp, index=False)
        del x, y
        gc.collect()
    assert sha(dp) == f['development_features_sha256'], sha(dp)
    print('development feature hash verified', flush=True)
    if not hp.exists():
        h = prepare_main(raw.loc[raw[ID].isin(ids)].drop(columns=Y).sort_values(ID).reset_index(drop=True))
        q = {}
        for kind, cols in [('bureau', BU), ('previous_application', PR)]:
            a = read_columns(root / (kind + '.csv'), cols)
            agg, q[kind] = aggregate(a, kind, h[ID])
            del a
            h = h.merge(agg, on=ID, how='left', validate='one_to_one',
                sort=False)
            del agg
        d, q['monthly'] = build_d(root, ids)
        h = h.merge(d, on=ID, how='left', validate='one_to_one', sort=False)
        del d
        assert list(h) == [ID] + g['D'] and np.array_equal(h[ID], ids)
        h.to_csv(hp, index=False)
        (out / 'holdout_feature_audit.json').write_text(json.dumps(q, indent=2))
        del h
        gc.collect()
    del raw
    gc.collect()
    x = pd.read_csv(dp)
    h = pd.read_csv(hp)
    verify(x, g, m)
    assert list(h) == [ID] + g['D'] and np.array_equal(h[ID],
        ids) and (Y not in h) and (not np.isinf(h.select_dtypes('number').to_numpy()).any())
    print('holdout schema and IDs verified', flush=True)
    y = x[Y].to_numpy()
    preds = {}
    times = {}
    fail = []
    with threadpool_limits(limits=3):
        for spec in f['models']:
            k = spec['id']
            fam = spec['family']
            start = time.monotonic()
            try:
                if fam == 'constant':
                    p = np.full(len(h), y.mean())
                else:
                    cols = g[spec['group']]
                    aa = x[cols]
                    bb = h[cols]
                    if fam == 'lightgbm':
                        u, w = tree_frames(aa, bb)
                        est = lightgbm.LGBMClassifier(**spec['params'])
                    else:
                        pre = make_preprocessor(cols)
                        u = pre.fit_transform(aa)
                        w = pre.transform(bb)
                        del pre
                        if fam == 'random_forest':
                            u = u.astype('float32')
                            w = w.astype('float32')
                            est = RandomForestClassifier(**spec['params'])
                        else:
                            est = LogisticRegression(**spec['params'])
                    with warnings.catch_warnings():
                        warnings.simplefilter('error', ConvergenceWarning)
                        est.fit(u, y)
                    p = est.predict_proba(w)[:, 1]
                    del aa, bb, u, w, est
                assert len(p) == len(h) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
                preds[k] = p
                times[k] = time.monotonic() - start
                print('prediction complete', k, round(times[k], 2), flush=True)
                gc.collect()
            except Exception as e:
                fail.append({'model': k, 'error': repr(e)})
                (out / 'failures.json').write_text(json.dumps(fail, indent=2))
                raise
    assert len(preds) == 12
    del x, h
    gc.collect()
    hy = hold[Y].to_numpy()
    rows = []
    bins = []
    for k, p in preds.items():
        r = evaluate(hy, p, ids)
        r.update(model=k, n=len(hy), events=int(hy.sum()), seconds=times[k])
        if np.ptp(p) > 0:
            with threadpool_limits(limits=1):
                cal = LogisticRegression(C=np.inf, max_iter=500,
                    tol=1e-09).fit(odds(p), hy)
            r['calibration_intercept'] = float(cal.intercept_[0])
            r['calibration_slope'] = float(cal.coef_[0, 0])
        else:
            r['calibration_intercept'] = None
            r['calibration_slope'] = None
        rows.append(r)
        for b, ix in enumerate(np.array_split(np.lexsort((ids, p)), 10)):
            bins.append(dict(model=k, bin=b + 1, n=len(ix),
                events=int(hy[ix].sum()), mean_pred=p[ix].mean(),
                observed=hy[ix].mean()))
    pd.DataFrame(rows).to_csv(out / 'holdout_metrics.csv', index=False)
    pd.DataFrame(bins).to_csv(out / 'calibration_bins.csv', index=False)
    np.savez_compressed(private / 'predictions.npz', y=hy, **preds)
    meta = dict(status='predictions_complete',
        freeze_sha256=sha(base / 'configs/phase5_freeze.json'),
        development_feature_sha256=sha(dp), holdout_feature_sha256=sha(hp),
        raw_sources_verified=len(source), holdout_id_sha256=digest(ids),
        versions=versions, model_count=len(rows), n=len(hy),
        events=int(hy.sum()), holdout_evaluated=True,
        holdout_used_for_selection=False,
        bootstrap_resamples=f['bootstrap']['resamples'],
        bootstrap_seed=f['bootstrap']['seed'])
    (out / 'verification.json').write_text(json.dumps(meta, indent=2))
    (out / 'failures.json').write_text('[]')
    print('ALL HOLDOUT METRICS SAVED', flush=True)
    with threadpool_limits(limits=1):
        boot(hy, preds, f['primary_contrasts'] + f['secondary_contrasts'],
            f['bootstrap']['resamples'], f['bootstrap']['seed'], out)
    meta.update(status='complete', seconds=time.monotonic() - t,
        bootstrap_contrasts=len(f['primary_contrasts'] + f['secondary_contrasts']))
    (out / 'verification.json').write_text(json.dumps(meta, indent=2))
    print('COMPLETE', meta['seconds'], flush=True)
if __name__ == '__main__':
    raise SystemExit("Historical evaluation source is provided for inspection; use the saved aggregate results.")
