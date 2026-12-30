"""Development-only calibration, conditional ablations, subgroup audit and TreeSHAP."""
import argparse
import json
import time
import platform
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm
import sklearn
from scipy.special import logit
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from data_exploration import ID, Y, digest
from applicant_features import make_preprocessor
from model_comparison import verify, tree_frames, evaluate, METRICS
from model_selection import sha
EPS = 1e-07

def odds(p):
    return logit(np.clip(p, EPS, 1 - EPS)).reshape(-1, 1)

def calibrate(method, p, y):
    if method == 'raw':
        return None
    if method == 'sigmoid':
        return LogisticRegression(C=np.inf, max_iter=500,
            tol=1e-09).fit(odds(p), y)
    if method == 'isotonic':
        return IsotonicRegression(out_of_bounds='clip', y_min=EPS,
            y_max=1 - EPS).fit(p, y)
    raise ValueError(method)

def apply(method, est, p):
    return p.copy() if method == 'raw' else est.predict_proba(odds(p))[:,
        1] if method == 'sigmoid' else est.predict(p)

def choose(rows):
    best = min((r['logloss'] for r in rows))
    return next((m for m in ['raw', 'sigmoid',
        'isotonic'] if any((r['method'] == m and r['logloss'] <= best + 0.0001 for r in rows))))

def remove(g, s, cfg):
    if s == 'external_scores':
        return set(g['B']) - set(g['A'])
    if s == 'selected_proxies':
        return set(cfg['proxy_exclusions'])
    if s == 'bureau_combined':
        return {c for c in g['D'] if c.startswith(('bureau__',
            'bureau_balance__'))}
    return {c for c in g['D'] if c.startswith(s + '__')}

def fit(x, cols, tr, va, family, params, explain=False):
    a = x.iloc[tr][cols]
    b = x.iloc[va][cols]
    y = x[Y].to_numpy()
    if family == 'lightgbm':
        u, v = tree_frames(a, b)
        est = lightgbm.LGBMClassifier(**params)
    else:
        pre = make_preprocessor(cols)
        u = pre.fit_transform(a)
        v = pre.transform(b)
        est = LogisticRegression(**params)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        est.fit(u, y[tr])
    p = est.predict_proba(v)[:, 1]
    return (p, est, v) if explain else (p, None, None)

def masks(x):
    score = x.score_count
    age = x.age_years
    h = ['bureau__eligible_count', 'previous_application__eligible_count',
        'POS_CASH_balance__month_count', 'credit_card_balance__month_count',
        'installments_payments__record_count', 'bureau_balance__month_count']
    hist = (x[h].fillna(0) > 0).sum(axis=1)
    for k in range(4):
        yield ('score_count', str(k), (score == k).to_numpy())
    for lo, hi in [(0, 30), (30, 40), (40, 50), (50, 60), (60, 100)]:
        yield ('age', f'[{lo},{hi})', ((age >= lo) & (age < hi)).to_numpy())
    for lo, hi in [(0, 2), (2, 4), (4, 7)]:
        yield ('history_sources', f'[{lo},{hi})',
            ((hist >= lo) & (hist < hi)).to_numpy())
    for c in [h[0], h[3], h[4]]:
        for has in [False, True]:
            yield (c, 'present' if has else 'absent',
                ((x[c].fillna(0) > 0) == has).to_numpy())

def main(a):
    t = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(a.config.read_text())
    spec = json.loads((a.previous / 'specification.json').read_text())
    assert spec['status'] == 'complete' and spec['new_fits'] == 80 and (spec['reused_folds'] == 40) and (spec['failed_folds'] == 0) and (not spec['holdout_evaluated'])
    assert not json.loads((a.previous / 'failures.json').read_text()) and (a.previous / 'exit_code.txt').read_text().strip() == '0'
    assert sha(a.features) == spec['feature_hash'] and sha(a.manifest) == spec['manifest_sha256'] and (sha(a.groups) == spec['groups_sha256'])
    versions = dict(python=platform.python_version(), numpy=np.__version__,
        pandas=pd.__version__, sklearn=sklearn.__version__,
        lightgbm=lightgbm.__version__)
    assert versions == spec['versions']
    x = pd.read_csv(a.features)
    g = json.loads(a.groups.read_text())
    m = json.loads(a.manifest.read_text())
    folds = verify(x, g, m)
    y = x[Y].to_numpy()
    ids = x[ID].to_numpy()
    w = pd.read_csv(a.previous / 'winners.csv')
    q = pd.read_csv(a.previous / 'candidate_summary.csv')
    prior = pd.read_csv(a.previous / 'fold_metrics.csv')
    assert len(q) == 24 and len(prior) == 120

    def params(cid):
        return json.loads(q[(q.group == 'D') & (q.candidate == cid)].iloc[0].params)
    gb = w.query('model=="lightgbm" and group=="D"').iloc[0].candidate
    lr = w.query('model=="logistic" and group=="D"').iloc[0].candidate
    assert (gb, lr) == ('GB02', 'LR02')
    rows = []
    fail = []
    oof = np.full(len(x), np.nan)
    fold0 = {}
    meta = dict(config=cfg, config_sha256=sha(a.config),
        feature_hash=spec['feature_hash'], manifest_sha256=sha(a.manifest),
        groups_sha256=sha(a.groups),
        previous_winners_sha256=sha(a.previous / 'winners.csv'),
        versions=versions, holdout_evaluated=False, status='running',
        base_params={k: params(k) for k in [gb, lr, 'GB01']})

    def save(name, data):
        pd.DataFrame(data).to_csv(a.out / name, index=False)

    def flush():
        (a.out / 'specification.json').write_text(json.dumps(meta, indent=2))
        (a.out / 'failures.json').write_text(json.dumps(fail))
        save('ablation_fold_metrics.csv', rows)

    def record(s, i, cols, p, start):
        tr, va = folds[i]
        rows.append(dict(variant=s, fold=i, features=len(cols), n=len(va),
            events=int(y[va].sum()), seconds=time.monotonic() - start,
            **evaluate(y[va], p, ids[va])))
        flush()
        print(s, i, round(rows[-1]['auc'], 6), flush=True)
    flush()
    try:
        with threadpool_limits(limits=3):
            for i, (tr, va) in enumerate(folds):
                start = time.monotonic()
                p, est, v = fit(x, g['D'], tr, va, 'lightgbm', params(gb),
                    i == 0)
                oof[va] = p
                ref = prior.query('model=="lightgbm" and group=="D" and candidate==@gb and fold==@i').iloc[0]
                assert abs(evaluate(y[va], p, ids[va])['auc'] - ref.auc) < 1e-10
                record('full_D', i, g['D'], p, start)
                if i == 0:
                    fold0[gb] = p
                    samp = np.random.default_rng(cfg['shap_seed']).choice(len(va), cfg['shap_n'], replace=False)
                    z = v.iloc[samp]
                    con = np.asarray(est.booster_.predict(z, pred_contrib=True))
                    raw = est.booster_.predict(z, raw_score=True)
                    err = float(np.max(np.abs(con.sum(axis=1) - raw)))
                    assert err < 1e-08
                    save('shap_importance.csv',
                        pd.DataFrame(dict(feature=g['D'],
                        mean_abs_shap=np.abs(con[:, :-1]).mean(axis=0),
                        mean_shap=con[:,
                        :-1].mean(axis=0))).sort_values('mean_abs_shap',
                        ascending=False))
                    meta['shap'] = dict(n=len(samp), fold=0,
                        scale='raw log odds', max_additivity_error=err,
                        sample_id_sha256=digest(ids[va][samp]))
                    del est, v, con, z
            assert np.isfinite(oof).all()
            tr, va = folds[0]
            cal, ass = train_test_split(np.arange(len(va)), test_size=0.5,
                random_state=cfg['calibration_seed'], stratify=y[va])
            assert not np.intersect1d(cal,
                ass).size and len(cal) + len(ass) == len(va)
            meta['calibration_split'] = dict(base_train_n=len(tr),
                cal_n=len(cal), assessment_n=len(ass),
                cal_events=int(y[va][cal].sum()),
                assessment_events=int(y[va][ass].sum()),
                cal_id_sha256=digest(ids[va][cal]),
                assessment_id_sha256=digest(ids[va][ass]))
            for cid, fam in [(lr, 'logistic'), ('GB01', 'lightgbm')]:
                fold0[cid] = fit(x, g['D'], tr, va, fam, params(cid))[0]
            cr = []
            rel = []
            dec = []
            for cid, p in fold0.items():
                local = []
                yy = y[va][ass]
                for method in cfg['methods']:
                    pred = apply(method, calibrate(method, p[cal], y[va][cal]),
                        p[ass])
                    diag = calibrate('sigmoid', pred, yy)
                    r = dict(candidate=cid, method=method, n=len(ass),
                        events=int(yy.sum()), **evaluate(yy, pred,
                        ids[va][ass]),
                        calibration_intercept=float(diag.intercept_[0]),
                        calibration_slope=float(diag.coef_[0, 0]))
                    idx = np.minimum((pred * cfg['bins']).astype(int),
                        cfg['bins'] - 1)
                    ece = 0
                    for b in range(cfg['bins']):
                        mask = idx == b
                        if mask.any():
                            n = int(mask.sum())
                            pm = float(pred[mask].mean())
                            er = float(yy[mask].mean())
                            ece += n * abs(pm - er) / len(ass)
                            rel.append(dict(candidate=cid, method=method, bin=b,
                                n=n, mean_pred=pm, event_rate=er))
                    r['ece'] = ece
                    local.append(r)
                    cr.append(r)
                selected = choose(local)
                dec.append(dict(candidate=cid, method=selected,
                    final_recipe='if calibrated: base train folds 1-4, calibrator refit all fold 0; raw full-dev comparator evaluated separately'))
                print('calibration', cid, selected, flush=True)
            save('calibration_metrics.csv', cr)
            save('reliability.csv', rel)
            save('calibration_selection.csv', dec)
            group = []
            top = np.zeros(len(x), bool)
            top[np.lexsort((ids, -oof))[:int(np.ceil(0.1 * len(x)))]] = True
            for typ, label, mask in masks(x):
                yy = y[mask]
                p = oof[mask]
                n = len(yy)
                ev = int(yy.sum())
                r = dict(dimension=typ, group=label, n=n, events=ev,
                    event_rate=float(yy.mean()) if n else np.nan,
                    mean_pred=float(p.mean()) if n else np.nan,
                    global_top10_selection_rate=float(top[mask].mean()) if n else np.nan)
                if n >= cfg['min_group_n'] and min(ev,
                    n - ev) >= cfg['min_group_events']:
                    r.update(evaluate(yy, p, ids[mask]))
                    r['global_top10_recall'] = float(y[mask & top].sum() / ev)
                    r['global_top10_precision'] = float(y[mask & top].mean()) if (mask & top).any() else np.nan
                    r['status'] = 'reported'
                else:
                    r['status'] = 'insufficient size/events'
                group.append(r)
            save('subgroup_metrics.csv', group)
            flush()
            for s in cfg['sources']:
                removed = remove(g, s, cfg)
                assert removed and removed <= set(g['D'])
                cols = [c for c in g['D'] if c not in removed]
                for i in cfg['ablation_folds']:
                    tr, va = folds[i]
                    start = time.monotonic()
                    p = fit(x, cols, tr, va, 'lightgbm', params(gb))[0]
                    record(s, i, cols, p, start)
            f = pd.DataFrame(rows)
            base = f.query('variant=="full_D"').set_index('fold')
            summary = []
            for s, q in f.query('variant!="full_D"').groupby('variant',
                sort=False):
                q = q.set_index('fold')
                assert list(q.index) == cfg['ablation_folds']
                b = base.loc[q.index]
                r = dict(variant=s, features=int(q.features.iloc[0]),
                    removed=122 - int(q.features.iloc[0]), folds=len(q))
                for k in METRICS:
                    r[k + '_mean'] = q[k].mean()
                    r[k + '_full_mean'] = b[k].mean()
                    r[k + '_delta'] = (q[k] - b[k]).mean()
                    r[k + '_delta_sd'] = (q[k] - b[k]).std(ddof=1)
                summary.append(r)
            save('ablation_summary.csv', summary)
            meta.update(status='complete', seconds=time.monotonic() - t,
                reference_fits=5, additional_calibration_base_fits=2,
                ablation_fits=len(rows) - 5, failed_fits=0)
            flush()
            print('COMPLETE', meta['seconds'], flush=True)
    except Exception as e:
        fail.append(dict(error=repr(e)))
        meta.update(status='failed', seconds=time.monotonic() - t)
        flush()
        raise
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ['features', 'manifest', 'groups', 'config', 'previous', 'out']:
        p.add_argument('--' + k, type=Path, required=True)
    main(p.parse_args())
