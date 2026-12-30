#!/usr/bin/env python3
"""A6 development-only descriptive tables. Reads only named ZIP members; never trains."""
import argparse, csv, hashlib, io, itertools, json, platform, sys, zipfile
from collections import Counter
from decimal import Decimal
from pathlib import Path
import numpy as np
import pandas as pd

N, E = 246008, 19860
MATRIX_SHA = '24dc85187805b8c0b7ad68e3f6f32f8df876339e638091d8fc294cedf4f081e1'
FREEZE_SHA = 'fef75b8cb6ab6a92ac45ba0cab7f13f3b055ba0007d58d8d2dc0c8fd4220e258'
MEMBER_SHA = '5607b13963347604958b1a7f7b160c5a55aaeec49eb93222ba11d995b3104c32'
ID_SHA = 'a811c13479010c4726f44e5f2f3d8d6f2d88a7504288db6777765bdf6e5eb945'
P = 'Route_A_A6_course_project/'
ID, Y = 'SK_ID_CURR', 'TARGET'
SCORE = 'EXT_SOURCE_2'
SCORE_BINS = [f'[{i/10:.1f},{(i+1)/10:.1f}{"]" if i==9 else ")"}' for i in range(10)] + ['missing']
BEH_BINS = ['0','(0,0.1]','(0.1,0.3]','(0.3,1]','missing']
HIST = [('installments_payments','all','late_record'),('installments_payments','due_last180d','late_record'),('POS_CASH_balance','all','dpd_positive'),('POS_CASH_balance','last6','dpd_positive'),('credit_card_balance','all','dpd_positive'),('credit_card_balance','last6','dpd_positive'),('bureau_balance','all','adverse_status'),('bureau_balance','last6','adverse_status')]
COV = [('bureau','bureau__eligible_count','征信主表'),('previous_application','previous_application__eligible_count','历史申请'),('pos','POS_CASH_balance__month_count','POS现金贷款'),('credit_card','credit_card_balance__month_count','信用卡'),('installments','installments_payments__record_count','分期支付'),('bureau_monthly','bureau_balance__month_count','征信月度')]
RATIOS = ['credit_income_ratio','annuity_income_ratio']
CAT = ['NAME_CONTRACT_TYPE','NAME_INCOME_TYPE','NAME_EDUCATION_TYPE','NAME_FAMILY_STATUS','NAME_HOUSING_TYPE','FLAG_OWN_CAR','FLAG_OWN_REALTY','REGION_RATING_CLIENT']

def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_path(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def id_hash(ids): return sha_bytes('\n'.join(map(str,ids)).encode())
def check(c,msg):
    if not c: raise ValueError(msg)
def score_code(s):
    if s=='': return 10
    x=Decimal(s); check(x.is_finite() and 0<=x<=1,'score outside [0,1]')
    return min(int(x*10),9)
def behavior_code(s):
    if s=='': return 4
    x=Decimal(s); check(x.is_finite() and 0<=x<=1,'behavior outside [0,1]')
    return 0 if x==0 else 1 if x<=Decimal('.1') else 2 if x<=Decimal('.3') else 3

def grid(c1,c2,y,k1,k2):
    x=np.asarray(c1,dtype=np.int64); z=np.asarray(c2,dtype=np.int64)
    check(((0<=x)&(x<k1)).all() and ((0<=z)&(z<k2)).all(),'invalid bin')
    n=np.bincount(x*k2+z,minlength=k1*k2).reshape(k1,k2)
    ev=np.bincount((x*k2+z)[y==1],minlength=k1*k2).reshape(k1,k2)
    alt=Counter(zip(x.tolist(),z.tolist())); alte=Counter(zip(x[y==1].tolist(),z[y==1].tolist()))
    check(all(n[i,j]==alt[i,j] and ev[i,j]==alte[i,j] for i in range(k1) for j in range(k2)),'independent counter mismatch')
    check(n.sum()==N and ev.sum()==E and (ev<=n).all(),'grid totals')
    return n,ev

def write_csv(out,name,columns,rows):
    with (out/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(columns);w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--s2',type=Path,required=True);ap.add_argument('--a6',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--batch',choices=['12','34','all'],default='all');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    check([score_code(s) for s in ['','0','.09999999999999999','.1','.9','1']]==[10,0,0,1,9,9],'score endpoint tests')
    check([behavior_code(s) for s in ['','0','.000001','.1','.10000000000000001','.3','.30000000000000001','1']]==[4,0,1,1,2,2,3,3],'behavior endpoint tests')
    r={'status':'pass','scope':'post-validation supplementary development-only descriptive EDA; not model-selection or historical-holdout evidence','scope_limits':{'new_training':0,'new_predictions':0,'holdout_members_opened':0,'raw_tables_opened':0,'github_modified':False},'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},'input_library_ids':{'s2':'libfile_f78be45089bc81918ab848b095213369','a6':'libfile_9841fcabd48c81919e1667a0f615cbdf'},'evidence_commit':'7df168cba743a6a2c963a1bbfd9a2ef3ca098203','inputs':{},'selected_members':{},'checks':{},'bin_rules':{'score':{'source':SCORE,'labels':SCORE_BINS,'interval_rule':'decimal exact from frozen CSV strings; left-closed right-open except final [0.9,1]; missing separate'},'behavior':{'labels':BEH_BINS,'interval_rule':'decimal exact from frozen CSV strings; zero separate, positive left-open right-closed, missing separate'},'ratio':{'quantile_method':'numpy.quantile(method=linear), float64 parsed by Python float from original decimal text (round trip); no label in edges; consecutive unique edges; left-closed/right-open except last both closed; missing separate'}}}
    for key,path in [('s2',a.s2),('a6',a.a6)]:r['inputs'][key]={'filename':path.name,'bytes':path.stat().st_size,'sha256':sha_path(path)}
    with zipfile.ZipFile(a.s2) as s2, zipfile.ZipFile(a.a6) as a6:
        def read(z,key,member):
            b=z.read(member);r['selected_members'][key+':'+member]={'bytes':len(b),'sha256':sha_bytes(b)};return b
        fr=read(s2,'s2','original/configs/phase5_freeze.json');check(sha_bytes(fr)==FREEZE_SHA,'freeze hash')
        check(fr==read(a6,'a6',P+'configs/phase5_freeze.json'),'A6/S2 freeze equality');freeze=json.loads(fr);check(freeze['development_features_sha256']==MATRIX_SHA,'frozen development hash')
        for m,expected in [('outputs/feature_groups_abcd.json',freeze['feature_groups_sha256']),('outputs/phase1_split_manifest.json',freeze['split_manifest_sha256'])]:
            b=read(s2,'s2','original/'+m);check(sha_bytes(b)==expected and b==read(a6,'a6',P+m),'frozen '+m)
            if 'groups' in m: groups=json.loads(b)
            else: split=json.loads(b)
        check(split['dev_n']==N and split['dev_id_sha256']==ID_SHA,'manifest dev anchor')
        mrec=json.loads(read(s2,'s2','aggregates/matrix_receipt.json'));check(mrec['matrix']['sha256']==MATRIX_SHA and mrec['dev']=={'n':N,'events':E,'id_sha256':ID_SHA},'S2 matrix receipt anchor')
        matrix=read(s2,'s2','private/development.csv');check(sha_bytes(matrix)==MATRIX_SHA and len(matrix)==156812022,'matrix byte gate')
        members=read(s2,'s2','private/development_membership.csv');check(sha_bytes(members)==MEMBER_SHA,'development membership digest')
        mem=pd.read_csv(io.BytesIO(members));del members
        cols=next(csv.reader(io.StringIO(matrix.split(b'\n',1)[0].decode())))
        check(cols==[ID]+groups['D']+[Y] and len(cols)==124,'D header/122 fields')
        hs=[f'{src}__{win}_{kind}_share' for src,win,kind in HIST]
        den=[f'{src}__{win}_{kind}_known_count' for src,win,kind in HIST]
        use=[ID,Y,SCORE]+hs+den+[c for _,c,_ in COV]+['bureau__eligible_history_present','previous_application__eligible_history_present','employment_sentinel']+CAT+RATIOS
        d=pd.read_csv(io.BytesIO(matrix),usecols=use,dtype={c:str for c in [SCORE]+hs+CAT+RATIOS},keep_default_na=False,float_precision='round_trip');del matrix
        y=d[Y].to_numpy(dtype=np.int64); ids=d[ID].to_numpy(dtype=np.int64)
        check(len(d)==N and set(np.unique(y))=={0,1} and int(y.sum())==E,'anchor counts')
        check(np.all(ids[1:]>ids[:-1]) and id_hash(ids)==ID_SHA,'ID hash/order')
        check(np.array_equal(ids,mem[ID]) and np.array_equal(y,mem[Y]),'membership/labels match')
        for f in split['folds']:
            val=mem['fold'].eq(f['fold']).to_numpy();check(int(val.sum())==f['val_n'] and id_hash(ids[val])==f['val_id_sha256'] and int((~val).sum())==f['train_n'] and id_hash(ids[~val])==f['train_id_sha256'],'fold digest')
        r['checks']['development']={'rows':N,'events':E,'features':122,'id_sha256':ID_SHA,'membership_matches':True,'fold_hashes_passed':10}
        s=d[SCORE].map(score_code).to_numpy();check(int((s==10).sum())==538,'historical EXT_SOURCE_2 missing')
        a2={}
        for phase in ['phase2a','phase2b']:
            b=read(s2,'s2',f'original/outputs/{phase}_audit.json');check(b==read(a6,'a6',P+f'outputs/{phase}_audit.json'),phase+' audit bytes');a2[phase]=json.loads(b)
        q=a2['phase2a']['history'];q.update(a2['phase2b']['sources'])
        cov_hist=pd.read_csv(io.BytesIO(read(a6,'a6',P+'report/data/historical/snapshot_source_coverage.csv'))).set_index('source')
        if a.batch in ('12','all'):
            rows=[];status=[]
            for (src,win,kind),col,dc in zip(HIST,hs,den):
                b=d[col].map(behavior_code).to_numpy(); dn=d[dc].to_numpy();check(np.all((dn==0)==(b==4)) and (dn>=0).all(),col+' missing==zero denominator')
                n,ev=grid(s,b,y,len(SCORE_BINS),len(BEH_BINS));rows += [(src,win,sb,bb,int(n[i,j]),int(ev[i,j])) for i,sb in enumerate(SCORE_BINS) for j,bb in enumerate(BEH_BINS)]
                status.append({'source':src,'window':win,'column':col,'denominator_column':dc,'grid_rows':55,'n':int(n.sum()),'events':int(ev.sum()),'score_missing_n':int(n[-1,:].sum()),'behavior_missing_n':int(n[:,-1].sum()),'independent_counter':True})
            write_csv(a.out,'score_history_grid.csv',['source','window','score_bin','behavior_bin','n','events'],rows);r['checks']['score_history']=status
            fl=[]; margins=[]
            names=['bureau','previous_application','POS_CASH_balance','credit_card_balance','installments_payments','bureau_balance']
            for (name,c,zh),src in zip(COV,names):
                v=d[c].to_numpy();check(np.isfinite(v).all() and (v>=0).all() and (v==np.floor(v)).all(),'coverage count')
                f=(v>0).astype(np.int64);fl.append(f);an=q[src]; exp=an['eligible_coverage'] if 'eligible_coverage' in an else an['coverage'];count=an['eligible_record_rows'] if src=='installments_payments' else an['eligible_rows']
                check(int(f.sum())==exp==int(cov_hist.loc[zh,'covered_dev_applications']),'coverage margin '+src);check(int(v.sum())==count==int(cov_hist.loc[zh,'eligible_dev_rows']),'eligible record count '+src)
                if src in names[:2]:check(np.array_equal(f,d[src+'__eligible_history_present']),'frozen coverage flag')
                margins.append((name,int(f.sum()),int(y[f==1].sum()),int(exp),int(v.sum()),int(count)))
            bits=np.stack(fl,axis=1);code=bits @ np.array([32,16,8,4,2,1]);nn=np.bincount(code,minlength=64);ee=np.bincount(code[y==1],minlength=64);alt=Counter(map(tuple,bits.tolist()));alte=Counter(map(tuple,bits[y==1].tolist()))
            patterns=list(itertools.product([0,1],repeat=6));check(all(nn[i]==alt[k] and ee[i]==alte[k] for i,k in enumerate(patterns)),'independent coverage counter');check(nn.sum()==N and ee.sum()==E,'coverage total')
            check(all(sum(nn[i] for i,k in enumerate(patterns) if k[j])==margins[j][1] for j in range(6)),'grid marginal closure')
            write_csv(a.out,'source_coverage_patterns.csv',[c[0] for c in COV]+['n','events'],[(*k,int(nn[i]),int(ee[i])) for i,k in enumerate(patterns)])
            write_csv(a.out,'source_coverage_margins.csv',['source','n','events','historical_n','eligible_record_count','historical_eligible_record_count'],margins)
            r['checks']['coverage']={'n':N,'events':E,'grid_rows':64,'margins_all_match':True,'eligible_counts_all_match':True,'independent_counter':True,'definition':'frozen eligible_count/month_count/record_count > 0; not behavior nonmissing'}
        if a.batch in ('34','all'):
            rows=[];edges=[];checks=[]
            for c in RATIOS:
                v=d[c].map(lambda s: np.nan if s=='' else float(s)).to_numpy(dtype=np.float64);valid=~np.isnan(v);check(np.isfinite(v[valid]).all() and (v[valid]>=0).all(),'ratio valid')
                qq=np.quantile(v[valid],[0,.2,.4,.6,.8,1],method='linear');u=np.unique(qq);k=max(1,len(u)-1);b=np.full(N,k,dtype=np.int64)
                if len(u)==1:b[valid]=0
                else:b[valid]=np.minimum(np.searchsorted(u,v[valid],side='right')-1,k-1)
                names=[f'Q{i+1}' for i in range(k)]+['missing']
                for i in range(k):edges.append((c,names[i],repr(float(u[i])),repr(float(u[min(i+1,len(u)-1)])),'both' if i==k-1 else 'left'))
                edges.append((c,'missing','','','missing'))
                n,ev=grid(s,b,y,len(SCORE_BINS),k+1);rows += [(c,sb,rb,int(n[i,j]),int(ev[i,j])) for i,sb in enumerate(SCORE_BINS) for j,rb in enumerate(names)]
                checks.append({'ratio':c,'original_edges':[float(x) for x in qq],'actual_edges':[float(x) for x in u],'nonmissing':int(valid.sum()),'missing':int((~valid).sum()),'n':int(n.sum()),'events':int(ev.sum()),'grid_rows':len(SCORE_BINS)*(k+1),'independent_counter':True})
            write_csv(a.out,'score_burden_grid.csv',['ratio','score_bin','ratio_bin','n','events'],rows);write_csv(a.out,'ratio_bin_edges.csv',['ratio','ratio_bin','left','right','closed'],edges);r['checks']['burden']=checks
            rows=[];catchecks=[]
            for c in CAT:
                check(not d[c].isin(['XNA','Unknown']).any(),'unclean category')
                domain=sorted(set(d[c])- {''})
                if c=='REGION_RATING_CLIENT':check(set(domain)<=set('123'),'region domain');domain=['1','2','3']
                check('missing' not in domain,'missing label collision');m=d[c].replace('','missing');cnt=Counter(m);ec=Counter(m[y==1]);cats=domain+['missing']
                check(sum(cnt[x] for x in cats)==N and sum(ec[x] for x in cats)==E,'category closure')
                rows.extend((c,x,cnt[x],ec[x]) for x in cats);catchecks.append({'feature':c,'categories':len(cats),'n':N,'events':E,'domain':'frozen explicit 1/2/3' if c=='REGION_RATING_CLIENT' else 'observed frozen development cleaned categories + explicit missing; no external or holdout vocabulary'})
            write_csv(a.out,'category_profile.csv',['feature','category','n','events'],rows);r['checks']['category']=catchecks
            clean=[]
            def step(src,rule,unit,bef,removed,aft,desc):
                check(bef-removed==aft,'sequential audit arithmetic');clean.append((src,rule,unit,bef,removed,aft,'true',desc))
            def diagnostic(src,rule,unit,bef,flag,desc):clean.append((src,rule,unit,bef,flag,'','false',desc+'; independent diagnostic, not a row loss'))
            for src in ['bureau','previous_application']:
                h=q[src];step(src,'eligible_time_filter','development-linked record',h['dev_rows'],h['excluded_rows'],h['eligible_rows'],'original Phase2A aggregate eligibility step; bureau date conditions combined; previous decision date')
                for rule in ['invalid_origin_date','invalid_update_date','eligible_origin_day_zero','eligible_update_day_zero','eligible_either_day_zero','eligible_other_currency']:
                    if rule in h:diagnostic(src,rule,'development-linked record',h['eligible_rows'] if rule.startswith('eligible_') else h['dev_rows'],h[rule],'original audit count; retained eligible day zero/currency or overlapping invalid date')
                for field,count in h['negative_numeric_rows'].items():diagnostic(src,'negative_'+field,'field value on eligible record',h['eligible_rows'],count,'original negative-value audit; relevant numeric value unavailable under frozen rule, record not removed; currency-specific aggregation where applicable')
            for src in ['POS_CASH_balance','credit_card_balance','installments_payments','bureau_balance']:
                h=q[src]
                if src=='bureau_balance':
                    before=h['matched_dev_rows'];base=h['rows_after_eligible_bureau_link'];step(src,'eligible_bureau_link','development-linked record',before,before-base,base,'linked only to qualified bureau loan; whole-source unmatched excluded from this table')
                else:
                    before=h['dev_rows'];base=h['rows_after_owner_and_decision_checks'];step(src,'owner_and_matched_decision_filter','development-linked record',before,before-base,base,'combined filter; component diagnostic counts may overlap')
                    for rule in ['owner_conflict_rows','matched_invalid_decision_rows','unmatched_previous_rows']:diagnostic(src,rule,'development-linked record',before,h[rule],'original audit; unmatched previous retained if ownership and dates qualify')
                if src=='installments_payments':
                    x=h['invalid_due_or_payment_time_rows'];step(src,'eligible_due_payment_time','development-linked record',base,x,base-x,'requires finite due/payment dates <=0');base-=x
                    x=h['exact_duplicate_rows'];step(src,'exact_duplicate_rows','development-linked record',base,x,base-x,'collapse identical selected record fields');base-=x;check(base==h['eligible_record_rows'],'installment closure')
                    for rule in ['missing_payment_date_rows','missing_payment_amount_rows','day_zero_rows']:diagnostic(src,rule,'development-linked record',h['rows_after_owner_and_decision_checks'],h[rule],'pre-time-filter diagnostic; overlaps invalid-date count')
                    for rule in ['negative_payment_amount_rows','negative_prescribed_amount_rows','incomplete_schedule_key_rows','records_in_multi_payment_keys']:diagnostic(src,rule,'eligible record',base,h[rule],'frozen diagnostic; not deletion of whole record')
                    for rule in ['multi_payment_keys','inconsistent_prescribed_amount_keys']:diagnostic(src,rule,'versioned schedule key',h['versioned_schedule_keys'],h[rule],'schedule diagnostic; not a deletion')
                else:
                    x=h['zero_month_rows']+h['positive_month_rows'];step(src,'negative_month_filter','development-linked month record',base,x,base-x,'MONTHS_BALANCE<=-1; zero and positive months excluded');base-=x
                    x=h['exact_projected_duplicate_rows'];step(src,'exact_projected_duplicate_rows','development-linked month record',base,x,base-x,'same projected fields only');base-=x
                    x=h['conflicting_month_rows'];step(src,'conflicting_month_rows','development-linked month record',base,x,base-x,'discard conflicting loan-month keys');base-=x;check(base==h['eligible_rows'],'month closure')
                    diagnostic(src,'conflicting_month_keys','loan-month key','',h['conflicting_month_keys'],'count of excluded conflicting keys; row count given separately')
                    for rule in ['negative_dpd_rows','negative_balance_rows','nonpositive_limit_rows']:
                        if rule in h:diagnostic(src,rule,'field value on eligible month record',base,h[rule],'measured value excluded by relevant numerical rule, record retained')
            sent=int(d['employment_sentinel'].sum());check(set(d['employment_sentinel'].unique())<={0,1},'sentinel indicator');diagnostic('application','DAYS_EMPLOYED_365243','development application',N,sent,'frozen employment_sentinel=1: employed-days value set missing; keeps application and flag')
            write_csv(a.out,'cleaning_counts.csv',['source','rule','unit','before_n','removed_or_changed_n','after_n','exclusive','description'],clean);r['checks']['cleaning']={'rows':len(clean),'source':'frozen Phase2A/2B audit + frozen employment_sentinel only; no recleaning','sequential_arithmetic_passed':True,'diagnostic_after_n':'blank means no defensible sequential after count; false includes retained and overlapping flags','limitations':'no unrecorded raw cleaning audit reconstructed; no full-source unmatched counts or full-data ownership conflict totals'}
    r['outputs']={p.name:{'bytes':p.stat().st_size,'sha256':sha_path(p)} for p in sorted(a.out.glob('*.csv'))};r['script_sha256']=sha_path(Path(__file__));(a.out/'receipt.json').write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');print(json.dumps({'status':'pass','batch':a.batch,'rows':N,'events':E,'outputs':list(r['outputs'])},ensure_ascii=False))
if __name__=='__main__': main()
