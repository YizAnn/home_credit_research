"""Phase 4C development-only recovery; paired fixed folds; no holdout evaluation."""
import argparse
import json
import hashlib
import tempfile
import time
import gc
from pathlib import Path
import numpy as np
import pandas as pd
from applicant_features import *
from credit_history import *
from model_comparison import verify, evaluate
from model_diagnostics import fit
from threadpoolctl import threadpool_limits

def aggregate_variant(df, kind, ids, strict=False, negative=False):
    bu = kind == 'bureau'
    unique(df, 'SK_ID_BUREAU' if bu else 'SK_ID_PREV')
    if df[ID].isna().any():
        raise ValueError('Missing parent ID')
    d = df[df[ID].isin(ids)].copy()
    seen = d.groupby(ID).size()
    day = 'DAYS_CREDIT' if bu else 'DAYS_DECISION'
    p = kind + '__'
    dt = numeric(d[day])
    ok = dt.notna() & (dt.lt(0) if strict else dt.le(0))
    q = {'source_rows': len(df), 'dev_rows': len(d), 'raw_coverage': len(seen),
        'invalid_origin_date': int((~ok).sum()),
        'origin_day_zero': int(dt.eq(0).sum())}
    if bu:
        u = numeric(d.DAYS_CREDIT_UPDATE)
        good = u.notna() & (u.lt(0) if strict else u.le(0))
        q['invalid_update_date'] = int((~good).sum())
        q['update_day_zero'] = int(u.eq(0).sum())
        ok &= good
    d = d[ok].copy()
    g = d.groupby(ID)
    q['eligible_rows'] = len(d)
    q['excluded_rows'] = q['dev_rows'] - len(d)
    q['eligible_origin_day_zero'] = int(d[day].eq(0).sum())
    if bu:
        q['eligible_update_day_zero'] = int(d.DAYS_CREDIT_UPDATE.eq(0).sum())
        q['eligible_either_day_zero'] = int((d[day].eq(0) | d.DAYS_CREDIT_UPDATE.eq(0)).sum())
    f = pd.DataFrame(index=pd.Index(ids, name=ID))
    f[p + 'raw_history_present'] = f.index.isin(seen.index).astype('int8')
    f[p + 'eligible_count'] = g.size().reindex(f.index, fill_value=0)
    f[p + 'eligible_history_present'] = f[p + 'eligible_count'].gt(0).astype('int8')
    f[p + 'days_since_latest'] = -g[day].max()
    f[p + 'days_since_oldest'] = -g[day].min()
    col, states = ('CREDIT_ACTIVE', ['Active', 'Closed', 'Sold',
        'Bad debt']) if bu else ('NAME_CONTRACT_STATUS', ['Approved',
        'Refused', 'Canceled', 'Unused offer'])
    den = d[col].isin(states).groupby(d[ID]).sum()
    f[p + 'status_known_count'] = den.reindex(f.index, fill_value=0)
    for s in states:
        f[p + 'status_' + s.lower().replace(' ',
            '_') + '_share'] = ratio(d[col].eq(s).groupby(d[ID]).sum(), den)
    money = ['AMT_CREDIT_SUM', 'AMT_CREDIT_SUM_DEBT', 'AMT_CREDIT_SUM_OVERDUE']
    if bu:
        q['eligible_other_currency'] = int((~d.CREDIT_CURRENCY.eq('currency 1')).sum())
    for c in ['CREDIT_DAY_OVERDUE',
        'CNT_CREDIT_PROLONG'] + money if bu else ['AMT_APPLICATION',
        'AMT_CREDIT', 'AMT_ANNUITY', 'CNT_PAYMENT']:
        q.setdefault('negative_numeric_rows',
            {})[c] = int(numeric(d[c]).lt(0).sum())
        v = numeric(d[c]) if negative and bu and (c == 'AMT_CREDIT_SUM_DEBT') else nonnegative(d[c])
        if bu and c in money:
            v = v.where(d.CREDIT_CURRENCY.eq('currency 1'))
        if not bu and c != 'AMT_APPLICATION':
            v = v.where(d.NAME_CONTRACT_STATUS.eq('Approved'))
        grp = v.groupby(d[ID])
        name = p + c.lower()
        f[name + '_mean'] = grp.mean()
        f[name + '_observed_count'] = grp.count().reindex(f.index, fill_value=0)
        if bu and c in money:
            f[name + '_sum'] = grp.sum(min_count=1)
        if c == 'CREDIT_DAY_OVERDUE':
            f[name + '_max'] = grp.max()
            f[name + '_positive_share'] = ratio(v.gt(0).where(v.notna()).groupby(d[ID]).sum(min_count=1), grp.count())
    assert int(f[p + 'eligible_count'].sum()) == len(d)
    shares = [p + 'status_' + s.lower().replace(' ',
        '_') + '_share' for s in states]
    assert np.allclose(f.loc[f[p + 'status_known_count'] > 0,
        shares].sum(axis=1), 1)
    for c in [c for c in f if c.endswith('_observed_count')]:
        assert f[c].le(f[p + 'eligible_count']).all()
    assert f.loc[f[p + 'eligible_count'].eq(0),
        p + 'days_since_latest'].isna().all()
    q['aggregate_invariants_passed'] = True
    q['eligible_coverage'] = int(f[p + 'eligible_history_present'].sum())
    q['raw_but_no_eligible'] = int((f[p + 'raw_history_present'].eq(1) & f[p + 'eligible_history_present'].eq(0)).sum())
    return (f.drop(columns=[p + 'raw_history_present']).reset_index(), q)

def bill_rates(d, ids):
    d = d.loc[d.DAYS_INSTALMENT.le(0) & d.DAYS_ENTRY_PAYMENT.le(0) & np.isfinite(d.DAYS_INSTALMENT) & np.isfinite(d.DAYS_ENTRY_PAYMENT)].drop_duplicates().dropna(subset=BILL).copy()
    d['late'] = d.DAYS_ENTRY_PAYMENT.gt(d.DAYS_INSTALMENT)
    b = d.groupby(BILL, sort=False, observed=True).late.max().reset_index()
    f = pd.DataFrame(index=pd.Index(ids, name=ID))
    for w in [None, 180, 365]:
        a = b if w is None else b[b.DAYS_INSTALMENT.ge(-w)]
        rate(f,
            INS + '__' + ('all' if w is None else f'due_last{w}d') + '_late_record', a, a.late.notna(), a.late)
    return f.reset_index()

def signed_cc(d, ids):
    t = unique_months(d[d[M].le(-1)], PREV, {})
    z = pd.DataFrame(index=pd.Index(ids, name=ID))
    stats(z, CC + '__nonnegative_balance_to_limit', t, ratio(t.AMT_BALANCE,
        t.AMT_CREDIT_LIMIT_ACTUAL))
    return z.reset_index()

def build_variants(root, ids, chunk_size=400000, nparts=12):
    root = Path(root)
    q = {}
    parts = []
    strict_parts = []
    neg_parts = []
    bill_parts = []
    prev = pd.read_csv(root / 'previous_application.csv', usecols=[PREV, ID,
        'DAYS_DECISION'], dtype={PREV: 'int32', ID: 'int32'})
    unique(prev, PREV)
    maps = [owners(prev)]
    pmap = prev.set_index(PREV)[ID]
    pdate = prev.set_index(PREV).DAYS_DECISION
    with tempfile.TemporaryDirectory(prefix='hc2b_') as td:
        tmp = Path(td)
        for name in [POS, CC, INS]:
            t = time.monotonic()
            a = q[name] = {'source_rows': 0, 'dev_rows': 0}
            local = []
            for j, d in enumerate(source_chunks(root, name, chunk_size)):
                a['source_rows'] += len(d)
                local.append(owners(d))
                d = d[d[ID].isin(ids)]
                a['dev_rows'] += len(d)
                store_partition(d, tmp, name, j, nparts)
            maps.append(pd.concat(local).groupby(level=0).agg({'min': 'min',
                'max': 'max'}))
            del local, d
            print(name, 'partitioned', a, round(time.monotonic() - t, 2),
                flush=True)
        bad = conflicts(maps)
        q['cross_source_conflicting_prev_ids'] = len(bad)
        del maps, prev
        for name in [POS, CC, INS]:
            a = q[name]
            pieces = []
            strict_pieces = []
            neg_pieces = []
            bill_pieces = []
            for k in range(nparts):
                d = load_partition(tmp, name, k)
                pa = {'raw_coverage': int(d[ID].nunique())}
                p = d[PREV].map(pmap)
                dt = d[PREV].map(pdate)
                pa['unmatched_previous_rows'] = int(p.isna().sum())
                pa['owner_conflict_rows'] = int(d[PREV].isin(bad).sum())
                pa['matched_invalid_decision_rows'] = int((p.notna() & ~dt.le(0)).sum())
                ok = ~d[PREV].isin(bad) & (p.isna() | dt.le(0))
                d = d[ok]
                pa['rows_after_owner_and_decision_checks'] = len(d)
                strict_d = d.loc[p[ok].isna() | dt[ok].lt(0)]
                del p, dt, ok
                k_ids = ids[ids % nparts == k]
                pieces.append(installments(d, k_ids,
                    pa) if name == INS else monthly(d, k_ids, name, pa))
                add_audit(a, pa)
                if name == INS:
                    strict_d = strict_d.loc[strict_d.DAYS_INSTALMENT.lt(0) & strict_d.DAYS_ENTRY_PAYMENT.lt(0)]
                strict_pieces.append(pieces[-1] if len(strict_d) == len(d) else installments(strict_d, k_ids, {}) if name == INS else monthly(strict_d, k_ids, name, {}))
                if name == CC:
                    neg_pieces.append(signed_cc(d, k_ids))
                if name == INS:
                    bill_pieces.append(bill_rates(d, k_ids))
                del d, strict_d
            parts.append(pd.concat(pieces, ignore_index=True))
            strict_parts.append(pd.concat(strict_pieces, ignore_index=True))
            if neg_pieces:
                neg_parts.append(pd.concat(neg_pieces, ignore_index=True))
            if bill_pieces:
                bill_parts.append(pd.concat(bill_pieces, ignore_index=True))
            del pieces, strict_pieces, neg_pieces, bill_pieces
            print(name, 'aggregated', a, flush=True)
        b = pd.read_csv(root / 'bureau.csv', usecols=[ID, BBID, 'DAYS_CREDIT',
            'DAYS_CREDIT_UPDATE'], dtype={ID: 'int32', BBID: 'int32'})
        unique(b, BBID)
        bm = b.set_index(BBID)[ID]
        valid = b[b.DAYS_CREDIT.le(0) & b.DAYS_CREDIT_UPDATE.le(0) & b[ID].isin(ids)]
        vm = valid.set_index(BBID)[ID]
        strictkeys = valid.loc[valid.DAYS_CREDIT.lt(0) & valid.DAYS_CREDIT_UPDATE.lt(0), BBID]
        del b, valid
        devkeys = bm.index[bm.isin(ids)]
        a = q[BB] = {'source_rows': 0, 'unmatched_bureau_rows': 0,
            'matched_dev_rows': 0, 'rows_after_eligible_bureau_link': 0}
        for j, d in enumerate(source_chunks(root, BB, chunk_size)):
            a['source_rows'] += len(d)
            a['unmatched_bureau_rows'] += int((~d[BBID].isin(bm.index)).sum())
            a['matched_dev_rows'] += int(d[BBID].isin(devkeys).sum())
            d = d[d[BBID].isin(vm.index)].copy()
            d[ID] = d[BBID].map(vm).astype('int32')
            a['rows_after_eligible_bureau_link'] += len(d)
            store_partition(d, tmp, BB, j, nparts)
        del d, bm, vm, devkeys
        pieces = []
        strict_pieces = []
        for k in range(nparts):
            d = load_partition(tmp, BB, k)
            pa = {'raw_coverage': int(d[ID].nunique())}
            pieces.append(monthly(d, ids[ids % nparts == k], BB, pa))
            add_audit(a, pa)
            strict_pieces.append(monthly(d[d[BBID].isin(strictkeys)],
                ids[ids % nparts == k], BB, {}))
            del d
        parts.append(pd.concat(pieces, ignore_index=True))
        strict_parts.append(pd.concat(strict_pieces, ignore_index=True))
        del pieces, strict_pieces
        print(BB, 'aggregated', a, flush=True)
    f = pd.DataFrame({ID: ids})
    for part in parts:
        f = f.merge(part, on=ID, how='left', validate='one_to_one', sort=False)
    assert np.array_equal(f[ID], ids) and (not f[ID].duplicated().any())
    return (f, q, strict_parts, neg_parts, bill_parts)

def overlay(x, parts):
    x = x.copy()
    for p in parts:
        p = p.set_index(ID).reindex(x[ID])
        assert p.index.is_unique and len(p) == len(x)
        for c in p:
            x[c] = p[c].to_numpy()
    return x

def main(args):
    root = args.data_dir
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads(args.manifest.read_text())
    g = json.loads(args.groups.read_text())
    spec = json.loads((args.previous / 'specification.json').read_text())
    assert spec['status'] == 'complete' and (not spec['holdout_evaluated'])
    assert set(pd.read_csv(args.previous / 'calibration_selection.csv').method) == {'raw'}
    prior = pd.read_csv(args.previous / 'ablation_fold_metrics.csv').query('variant=="full_D" and fold<3').set_index('fold')
    x, y, _, a = FeatureBuilder(root).build(m)
    ids = x[ID].to_numpy()
    strict_main = []
    neg_main = []
    for kind, cols in [('bureau', BU), ('previous_application', PR)]:
        h = read_columns(root / (kind + '.csv'), cols)
        s, q = aggregate_variant(h, kind, ids, strict=True)
        strict_main.append(s)
        if kind == 'bureau':
            s, q = aggregate_variant(h, kind, ids, negative=True)
            neg_main.append(s[[ID] + [c for c in s if 'amt_credit_sum_debt' in c]])
        del h
    base, audit, strict, neg, bill = build_variants(root, ids)
    x = x.merge(base, on=ID, how='left', validate='one_to_one',
        sort=False).assign(TARGET=y.to_numpy())
    folds = verify(x, g, m)
    path = args.private_dir / 'base.csv'
    args.private_dir.mkdir(parents=True, exist_ok=True)
    x.to_csv(path, index=False)
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    print('base hash', actual, 'prior', spec['feature_hash'], flush=True)
    x = pd.read_csv(path)
    folds = verify(x, g, m)
    rows = []
    changes = []
    counts = []
    params = spec['base_params']['GB02']
    y = x[Y].to_numpy()
    variants = [('strict_time', strict_main + strict), ('signed_amounts',
        neg_main + neg), ('versioned_schedule', bill)]
    with threadpool_limits(limits=3):
        tr, va = folds[0]
        p, _, _ = fit(x, g['D'], tr, va, 'lightgbm', params)
        check = evaluate(y[va], p, ids[va])
        assert abs(check['auc'] - prior.loc[0, 'auc']) < 1e-10, (check,
            prior.loc[0, 'auc'])
        print('reference fold reproduced', flush=True)
        for name, parts in variants:
            z = overlay(x, parts)
            verify(z, g, m)
            changed = []
            for c in g['D']:
                u = x[c]
                v = z[c]
                different = ~(u.eq(v) | u.isna() & v.isna())
                if pd.api.types.is_numeric_dtype(u):
                    different = ~np.isclose(u, v, rtol=1e-10, atol=1e-10,
                        equal_nan=True)
                if different.sum():
                    changes.append({'variant': name, 'feature': c,
                        'changed_n': int(different.sum())})
                    changed.append(np.asarray(different))
            counts.append({'variant': name,
                'changed_applicants': int(np.logical_or.reduce(changed).sum()) if changed else 0, 'changed_columns': len(changed)})
            print(counts[-1], flush=True)
            pd.DataFrame(changes).to_csv(out / 'changed_features.csv',
                index=False)
            pd.DataFrame(counts).to_csv(out / 'changed_applicants.csv',
                index=False)
            for i, (tr, va) in enumerate(folds[:3]):
                t = time.monotonic()
                p, _, _ = fit(z, g['D'], tr, va, 'lightgbm', params)
                metrics = evaluate(y[va], p, ids[va])
                rows.append(dict(variant=name, fold=i,
                    seconds=time.monotonic() - t, **metrics,
                    delta_auc=metrics['auc'] - prior.loc[i, 'auc']))
                pd.DataFrame(rows).to_csv(out / 'sensitivity_fold_metrics.csv',
                    index=False)
                print(name, i, metrics['auc'], flush=True)
            del z
            gc.collect()
    pd.DataFrame(rows).groupby('variant').agg(auc=('auc', 'mean'),
        delta_auc=('delta_auc', 'mean'), ap=('ap', 'mean'), brier=('brier',
        'mean'), logloss=('logloss',
        'mean')).to_csv(out / 'sensitivity_summary.csv')
    (out / 'specification.json').write_text(json.dumps(dict(status='complete',
        holdout_evaluated=False, base_hash=actual,
        expected_hash=spec['feature_hash'], reference_fold_verified=True,
        folds=3, variant_fits=len(rows)), indent=2))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ['data-dir', 'manifest', 'groups', 'previous', 'out',
        'private-dir']:
        p.add_argument('--' + k, type=Path, required=True)
    main(p.parse_args())
