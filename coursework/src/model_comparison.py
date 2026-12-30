"""Development-only fixed-fold comparison; exports aggregate metrics, never row data."""
import argparse
import hashlib
import json
import platform
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import lightgbm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from data_exploration import ID, Y, SEED, digest
from applicant_features import CAT, make_preprocessor
PARAMS = {'logistic': dict(C=1.0, solver='lbfgs', max_iter=500, tol=0.0001,
    random_state=SEED), 'lightgbm': dict(n_estimators=150, learning_rate=0.05,
    num_leaves=31, min_child_samples=100, random_state=SEED, n_jobs=3,
    verbosity=-1, deterministic=True, force_col_wise=True),
    'random_forest': dict(n_estimators=30, max_depth=10, min_samples_leaf=30,
    max_features='sqrt', random_state=SEED, n_jobs=3)}
METRICS = ['auc', 'ap', 'brier', 'logloss', 'precision10', 'recall10',
    'mean_pred']

def evaluate(y, p, ids):
    """Calculate the frozen binary ranking and probability metrics."""
    y = np.asarray(y)
    p = np.asarray(p)
    ids = np.asarray(ids)
    if len(p) != len(y) or not np.isfinite(p).all() or (not ((p >= 0) & (p <= 1)).all()):
        raise ValueError('invalid probabilities')
    k = int(np.ceil(0.1 * len(y)))
    order = np.lexsort((ids, -p))
    hits = y[order[:k]].sum()
    return dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p),
        brier=brier_score_loss(y, p), logloss=log_loss(y, p, labels=[0, 1]),
        precision10=float(hits / k), recall10=float(hits / y.sum()),
        mean_pred=float(p.mean()))

def verify(x, g, m):
    """Validate nested features, development membership, labels and folds."""
    if list(g) != list('ABCD') or [len(g[k]) for k in g] != [21, 28, 69, 122]:
        raise ValueError('feature group size')
    if any((len(set(v)) != len(v) or any((c == Y or c.startswith('SK_ID') for c in v)) for v in g.values())):
        raise ValueError('ID/label or duplicate feature')
    if any((not set(g[a]) < set(g[b]) for a, b in zip('ABC', 'BCD'))):
        raise ValueError('nested groups')
    if set(x) != set(g['D']) | {ID, Y}:
        raise ValueError('feature schema')
    if not x[ID].is_unique or not x[ID].is_monotonic_increasing or len(x) != m['dev_n'] or (digest(x[ID]) != m['dev_id_sha256']) or (int(x[Y].sum()) != m['dev_events']) or (not x[Y].isin([0, 1]).all()):
        raise ValueError('development manifest mismatch')
    if np.isinf(x.select_dtypes('number').to_numpy()).any():
        raise ValueError('infinite input')
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x,
        x[Y]))
    seen = np.zeros(len(x), int)
    for i, (tr, va) in enumerate(folds):
        actual = dict(fold=i, train_n=len(tr), val_n=len(va),
            train_id_sha256=digest(x.iloc[tr][ID]),
            val_id_sha256=digest(x.iloc[va][ID]))
        if actual != m['folds'][i] or np.intersect1d(tr, va).size:
            raise ValueError('fold mismatch')
        seen[va] += 1
    if not (seen == 1).all():
        raise ValueError('validation coverage')
    return folds

def tree_frames(train, val):
    """Apply training-derived categorical levels and historical numeric dtypes."""
    a = train.copy()
    b = val.copy()
    for c in a:
        if c in CAT:
            levels = sorted(a[c].dropna().unique().tolist())
            a[c] = pd.Categorical(a[c], categories=levels)
            b[c] = pd.Categorical(b[c], categories=levels)
        else:
            a[c] = a[c].astype('float32')
            b[c] = b[c].astype('float32')
    return (a, b)

class BaselineRunner:
    """Run fixed-fold development comparisons and save aggregate metrics."""

    def __init__(self, x, groups, folds, out):
        self.x = x
        self.groups = groups
        self.folds = folds
        self.out = out
        self.rows = []
        self.oof = {}
        self.failures = []

    def record(self, model, group, i, tr, va, p, seconds, iterations=None):
        """Store one fold and reject duplicate out-of-fold assignments."""
        key = (model, group)
        target = self.oof.setdefault(key, np.full(len(self.x), np.nan))
        if np.isfinite(target[va]).any():
            raise ValueError('duplicate OOF assignment')
        metrics = evaluate(self.x[Y].iloc[va], p, self.x[ID].iloc[va])
        target[va] = p
        self.rows.append(dict(model=model, group=group, fold=i, train_n=len(tr),
            val_n=len(va), events=int(self.x[Y].iloc[va].sum()),
            seconds=seconds, iterations=iterations, **metrics))
        self.flush()
        print(model, group, i, round(metrics['auc'], 6), round(seconds, 2),
            flush=True)

    def flush(self):
        """Persist completed folds and summaries; omit incomplete OOF summaries."""
        pd.DataFrame(self.rows).to_csv(self.out / 'fold_metrics.csv',
            index=False)
        (self.out / 'failures.json').write_text(json.dumps(self.failures,
            indent=2))
        summary = []
        for (model, group), p in self.oof.items():
            if not np.isfinite(p).all():
                continue
            subset = pd.DataFrame(self.rows).query('model==@model and group==@group')
            assert len(subset) == 5
            row = dict(model=model, group=group, folds=5, n=len(p),
                seconds=float(subset.seconds.sum()))
            for k in METRICS:
                row[k + '_mean'] = float(subset[k].mean())
                row[k + '_sd'] = float(subset[k].std(ddof=1))
            row.update({k + '_oof': v for k, v in evaluate(self.x[Y], p,
                self.x[ID]).items()})
            summary.append(row)
        pd.DataFrame(summary).to_csv(self.out / 'summary.csv', index=False)

    def run(self, models):
        """Evaluate fixed baseline configurations on the registered development folds."""
        y = self.x[Y].to_numpy()
        for i, (tr, va) in enumerate(self.folds):
            self.record('constant', 'none', i, tr, va, np.full(len(va),
                y[tr].mean()), 0.0)
        for model in models:
            for group, cols in self.groups.items():
                for i, (tr, va) in enumerate(self.folds):
                    a = self.x.iloc[tr][cols]
                    b = self.x.iloc[va][cols]
                    t = time.monotonic()
                    try:
                        if model == 'lightgbm':
                            u, v = tree_frames(a, b)
                            est = lightgbm.LGBMClassifier(**PARAMS[model])
                            est.fit(u, y[tr])
                            p = est.predict_proba(v)[:, 1]
                            it = est.n_iter_
                            del u, v
                        else:
                            pre = make_preprocessor(cols)
                            u = pre.fit_transform(a)
                            v = pre.transform(b)
                            if model == 'random_forest':
                                u = u.astype('float32')
                                v = v.astype('float32')
                                est = RandomForestClassifier(**PARAMS[model])
                            else:
                                est = LogisticRegression(**PARAMS[model])
                            with warnings.catch_warnings():
                                warnings.simplefilter('error',
                                    ConvergenceWarning)
                                est.fit(u, y[tr])
                            p = est.predict_proba(v)[:, 1]
                            it = int(est.n_iter_[0]) if model == 'logistic' else len(est.estimators_)
                            del u, v, pre
                        self.record(model, group, i, tr, va, p,
                            time.monotonic() - t, it)
                        del est, p
                    except Exception as e:
                        self.failures.append(dict(model=model, group=group,
                            fold=i, error=repr(e)))
                        self.flush()
                        print('FAILED', model, group, i, repr(e), flush=True)
        self.flush()

def main(args):
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'fold_metrics.csv').exists():
        raise FileExistsError('use a fresh output directory')
    m = json.loads(args.manifest.read_text())
    g = json.loads(args.groups.read_text())
    x = pd.read_csv(args.features)
    folds = verify(x, g, m)
    hashes = {}
    for filename in ['phase2a_audit.json', 'phase2b_audit.json']:
        q = json.loads((args.manifest.parent / filename).read_text())
        assert q['split']['folds'] == m['folds']
        for name, expected in q['source_sha256'].items():
            with (args.data_dir / name).open('rb') as f:
                actual = hashlib.file_digest(f, 'sha256').hexdigest()
            if actual != expected:
                raise ValueError('raw source hash mismatch ' + name)
            hashes[name] = actual
    with args.features.open('rb') as f:
        feature_hash = hashlib.file_digest(f, 'sha256').hexdigest()
    meta = dict(params=PARAMS, models=args.models, feature_hash=feature_hash,
        raw_hashes=hashes, split_verified=True, holdout_evaluated=False,
        versions=dict(python=platform.python_version(), numpy=np.__version__,
        pandas=pd.__version__, sklearn=sklearn.__version__,
        lightgbm=lightgbm.__version__), thread_limit=3)
    (args.out / 'specification.json').write_text(json.dumps(meta, indent=2))
    print('Verified sources, feature schema and folds', flush=True)
    r = BaselineRunner(x, g, folds, args.out)
    with threadpool_limits(limits=3):
        r.run(args.models)
    meta.update(seconds=time.monotonic() - start, completed_folds=len(r.rows),
        failed_folds=len(r.failures), complete_models=[list(k) for k,
        p in r.oof.items() if np.isfinite(p).all()])
    (args.out / 'specification.json').write_text(json.dumps(meta, indent=2))
    print('COMPLETE', meta['seconds'], flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--groups', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--models', nargs='+', choices=list(PARAMS),
        default=list(PARAMS))
    main(p.parse_args())
