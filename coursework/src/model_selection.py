"""Fixed budget model search; aggregate-only outputs; no holdout input."""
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
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from model_comparison import PARAMS, METRICS, evaluate, verify, tree_frames
from applicant_features import make_preprocessor
from data_exploration import ID, Y

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def validate_config(cfg):
    """Check that the registered candidate configuration is admissible."""
    assert set(cfg['candidates']) == {'logistic', 'lightgbm'}
    ids = []
    for family, cs in cfg['candidates'].items():
        assert 2 <= len(cs) <= 12 and sum((c['reuse'] for c in cs)) == 1
        for c in cs:
            ids.append(c['id'])
            assert not c['reuse'] or not c['overrides']
            permitted = {'C'} if family == 'logistic' else {'n_estimators',
                'learning_rate', 'num_leaves', 'min_child_samples',
                'reg_alpha', 'reg_lambda', 'max_depth'}
            assert set(c['overrides']) <= permitted
    assert len(ids) == len(set(ids))

def choose(rows):
    """Apply the historical candidate selection rule to completed fold results."""
    q = rows[rows.folds == 5]
    if q.empty:
        raise ValueError('no complete candidate')
    return q.sort_values(['auc_mean', 'rank', 'logloss_mean', 'candidate'],
        ascending=[False, True, True, True]).iloc[0]

class TuningRunner:
    """Evaluate the finite set of registered development candidates."""

    def __init__(self, x, g, folds, cfg, out, base):
        self.x = x
        self.g = g
        self.folds = folds
        self.cfg = cfg
        self.out = out
        self.rows = []
        self.summaries = []
        self.failures = []
        self.b = pd.read_csv(base / 'fold_metrics.csv')
        self.bs = pd.read_csv(base / 'summary.csv')

    def flush(self):
        pd.DataFrame(self.rows).to_csv(self.out / 'fold_metrics.csv',
            index=False)
        pd.DataFrame(self.summaries).to_csv(self.out / 'candidate_summary.csv',
            index=False)
        (self.out / 'failures.json').write_text(json.dumps(self.failures,
            indent=2))

    def run(self):
        y = self.x[Y].to_numpy()
        ids = self.x[ID].to_numpy()
        for family, cs in self.cfg['candidates'].items():
            for group, cols in self.g.items():
                for c in cs:
                    p_all = np.full(len(y), np.nan)
                    rows = []
                    for i, (tr, va) in enumerate(self.folds):
                        start = time.monotonic()
                        try:
                            if c['reuse']:
                                q = self.b.query('model==@family and group==@group and fold==@i')
                                assert len(q) == 1
                                m = q.iloc[0].to_dict()
                                assert m['train_n'] == len(tr) and m['val_n'] == len(va) and (m['events'] == int(y[va].sum()))
                            else:
                                a = self.x.iloc[tr][cols]
                                b = self.x.iloc[va][cols]
                                params = {**PARAMS[family], **c['overrides']}
                                if family == 'logistic':
                                    pre = make_preprocessor(cols)
                                    u = pre.fit_transform(a)
                                    v = pre.transform(b)
                                    est = LogisticRegression(**params)
                                else:
                                    u, v = tree_frames(a, b)
                                    est = lightgbm.LGBMClassifier(**params)
                                with warnings.catch_warnings():
                                    warnings.simplefilter('error',
                                        ConvergenceWarning)
                                    est.fit(u, y[tr])
                                p = est.predict_proba(v)[:, 1]
                                assert not np.isfinite(p_all[va]).any()
                                p_all[va] = p
                                m = dict(model=family, group=group, fold=i,
                                    train_n=len(tr), val_n=len(va),
                                    events=int(y[va].sum()),
                                    seconds=time.monotonic() - start,
                                    iterations=int(est.n_iter_[0]) if family == 'logistic' else int(est.n_iter_), **evaluate(y[va], p, ids[va]))
                                del a, b, u, v, est, p
                                if family == 'logistic':
                                    del pre
                            m.update(candidate=c['id'], reused=c['reuse'])
                            rows.append(m)
                            self.rows.append(m)
                            print(family, group, c['id'], i, round(m['auc'], 6),
                                round(m['seconds'], 2), flush=True)
                        except Exception as e:
                            self.failures.append(dict(model=family, group=group,
                                candidate=c['id'], fold=i, error=repr(e)))
                            print('FAILED', self.failures[-1], flush=True)
                        self.flush()
                    s = dict(model=family, group=group, candidate=c['id'],
                        rank=c['rank'], reused=c['reuse'], folds=len(rows),
                        params=json.dumps({**PARAMS[family], **c['overrides']},
                        sort_keys=True))
                    if len(rows) == 5:
                        r = pd.DataFrame(rows)
                        assert r.fold.nunique() == 5
                        s['seconds'] = r.seconds.sum()
                        for k in METRICS:
                            s[k + '_mean'] = r[k].mean()
                            s[k + '_sd'] = r[k].std(ddof=1)
                        if c['reuse']:
                            q = self.bs.query('model==@family and group==@group')
                            assert len(q) == 1
                            for k in METRICS:
                                assert abs(q.iloc[0][k + '_mean'] - s[k + '_mean']) < 1e-12
                                s[k + '_oof'] = q.iloc[0][k + '_oof']
                        else:
                            assert np.isfinite(p_all).all()
                            s.update({k + '_oof': v for k, v in evaluate(y,
                                p_all, ids).items()})
                    self.summaries.append(s)
                    self.flush()

    def finish(self):
        s = pd.DataFrame(self.summaries)
        expected = sum((len(v) for v in self.cfg['candidates'].values())) * len(self.g)
        if len(s) != expected or self.failures or (not (s.folds == 5).all()):
            raise RuntimeError('incomplete registered search; no winners selected')
        w = pd.DataFrame([choose(q) for _, q in s.groupby(['model', 'group'],
            sort=False)])
        w.to_csv(self.out / 'winners.csv', index=False)
        shared = w.query('model=="lightgbm" and group=="D"').iloc[0].candidate
        q = s.query('model=="lightgbm" and candidate==@shared').copy()
        q.to_csv(self.out / 'shared_lightgbm.csv', index=False)
        inc = []
        for scope, frame in [('individually_tuned', w), ('shared_D_config', q)]:
            for family, r in frame.groupby('model'):
                r = r.set_index('group')
                for a, b in zip('ABC', 'BCD'):
                    inc.append(dict(scope=scope, model=family,
                        transition=a + '->' + b, **{k + '_delta': r.loc[b,
                        k + '_mean'] - r.loc[a, k + '_mean'] for k in ['auc',
                        'ap', 'brier', 'logloss']}))
        pd.DataFrame(inc).to_csv(self.out / 'incremental_value.csv',
            index=False)

def main(a):
    t = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / 'fold_metrics.csv').exists():
        raise FileExistsError('fresh output directory required')
    cfg = json.loads(a.config.read_text())
    validate_config(cfg)
    base = json.loads((a.baseline / 'specification.json').read_text())
    if base['params'] != PARAMS or not base['split_verified'] or base['holdout_evaluated'] or (base['failed_folds'] != 0):
        raise ValueError('invalid baseline provenance')
    if sha(a.features) != base['feature_hash']:
        raise ValueError('feature hash mismatch')
    versions = dict(python=platform.python_version(), numpy=np.__version__,
        pandas=pd.__version__, sklearn=sklearn.__version__,
        lightgbm=lightgbm.__version__)
    if versions != base['versions']:
        raise ValueError('baseline environment mismatch')
    if json.loads((a.baseline / 'failures.json').read_text()):
        raise ValueError('baseline failure')
    for name, h in base['raw_hashes'].items():
        if sha(a.data_dir / name) != h:
            raise ValueError('raw hash mismatch: ' + name)
    m = json.loads(a.manifest.read_text())
    g = json.loads(a.groups.read_text())
    x = pd.read_csv(a.features)
    folds = verify(x, g, m)
    meta = dict(config=cfg, config_sha256=sha(a.config),
        feature_hash=base['feature_hash'], manifest_sha256=sha(a.manifest),
        groups_sha256=sha(a.groups),
        baseline_fold_sha256=sha(a.baseline / 'fold_metrics.csv'),
        baseline_summary_sha256=sha(a.baseline / 'summary.csv'),
        versions=versions, split_verified=True, holdout_evaluated=False,
        status='running')
    (a.out / 'specification.json').write_text(json.dumps(meta, indent=2))
    print('verified hashes, versions, whitelist and folds', flush=True)
    r = TuningRunner(x, g, folds, cfg, a.out, a.baseline)
    with threadpool_limits(limits=3):
        r.run()
    r.finish()
    meta.update(status='complete', seconds=time.monotonic() - t,
        new_fits=sum((not row['reused'] for row in r.rows)),
        reused_folds=sum((row['reused'] for row in r.rows)),
        failed_folds=len(r.failures))
    (a.out / 'specification.json').write_text(json.dumps(meta, indent=2))
    print('COMPLETE', meta['seconds'], flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ['features', 'manifest', 'groups', 'config', 'baseline',
        'data-dir', 'out']:
        p.add_argument('--' + k, type=Path, required=True)
    main(p.parse_args())
