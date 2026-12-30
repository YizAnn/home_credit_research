#!/usr/bin/env python3
"""Development-only Gaussian KDE from the byte-identical A6 feature matrix.
Usage: python extract_kde.py --s2 Route_A_A5_S2_evidence.zip --a6 Route_A_A6_course_project.zip --out output_dir
No holdout members, prediction files, raw credit tables or models are opened.
"""
import argparse, csv, hashlib, io, json, platform, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
import scipy

S2_HASH = "d8998b5ba44ee2af2ec664816b3456099c9b4e8fcc8d60511a604e945a85ffd6"
A6_HASH = "4f8b77fc9872e205c04cefef9beda2e30e0b63d6bdcbbad0cc83d73351d9542e"
DEV_HASH = "24dc85187805b8c0b7ad68e3f6f32f8df876339e638091d8fc294cedf4f081e1"
MEM_HASH = "5607b13963347604958b1a7f7b160c5a55aaeec49eb93222ba11d995b3104c32"
ROOT = "Route_A_A6_course_project/"
FEATURES = ["age_years", "EXT_SOURCE_2", "credit_income_ratio", "annuity_income_ratio"]
QUANTS = [.01,.05,.25,.50,.75,.95,.99]
Q_NAMES = ["q01","q05","q25","q50","q75","q95","q99"]
METAFIELDS = ["feature","target","n_total","n_valid","n_missing","n_excluded_nonpositive","n_excluded_nonfinite","bandwidth","transform","grid_min","grid_max","grid_points","density_integral"]+Q_NAMES

def hash_stream(f):
    h=hashlib.sha256()
    while True:
        b=f.read(1<<20)
        if not b: break
        h.update(b)
    return h.hexdigest()
def hash_file(p):
    with open(p,"rb") as f: return hash_stream(f)
def hash_member(z, name):
    with z.open(name) as f: return hash_stream(f)
def require(condition, message):
    if not condition: raise RuntimeError(message)

def valid_values(raw, log):
    missing = np.isnan(raw)
    nonfinite = (~missing) & (~np.isfinite(raw))
    nonpositive = np.isfinite(raw) & (raw<=0) if log else np.zeros(raw.shape,bool)
    good = ~(missing | nonfinite | nonpositive)
    values = raw[good]
    if log: values = np.log10(values)
    require(np.isfinite(values).all(), "Unexpected nonfinite transformed value")
    meta = dict(n_total=len(raw), n_valid=len(values), n_missing=int(missing.sum()),
                n_excluded_nonpositive=int(nonpositive.sum()), n_excluded_nonfinite=int(nonfinite.sum()))
    require(meta["n_total"]==sum(meta[k] for k in meta if k!="n_total"), "Count closure")
    return values, meta

def silverman(x):
    s = float(np.std(x,ddof=1)) if len(x)>1 else 0.0
    a,b = np.quantile(x,[.25,.75],method="linear")
    iqr=float(b-a)
    scale=min(s,iqr/1.349) if iqr>0 else s
    h=0.9*scale*len(x)**(-.2)
    return float(h),s,iqr

def gaussian(x, grid, h):
    # Exact empirical sum: identical values collected with their integer multiplicities.
    # No smoothing from histogram bins, no approximation to individual kernels.
    u,c=np.unique(x,return_counts=True)
    y=np.empty(len(grid), dtype=np.float64)
    for a in range(0,len(grid),16):
        d=(grid[a:a+16,None]-u[None,:])/h
        np.square(d,out=d); d *= -.5; np.exp(d,out=d)
        y[a:a+16] = d@c
    return y/(len(x)*h*np.sqrt(2*np.pi))

def analytic_mass(x, a, b, h):
    return float(np.mean(ndtr((b-x)/h)-ndtr((a-x)/h)))

def save_csv(path, columns, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=columns,lineterminator="\n")
        w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--s2",type=Path,required=True);p.add_argument("--a6",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    sh,ah=hash_file(args.s2),hash_file(args.a6)
    require(sh==S2_HASH and ah==A6_HASH,"Source archive hash mismatch")
    with zipfile.ZipFile(args.s2) as s,zipfile.ZipFile(args.a6) as a:
        require(s.read("original/configs/phase5_freeze.json")==a.read(ROOT+"configs/phase5_freeze.json"),"Freeze configs differ")
        cfg=json.loads(a.read(ROOT+"configs/phase5_freeze.json"))
        dh=hash_member(s,"private/development.csv")
        mh=hash_member(s,"private/development_membership.csv")
        require(dh==DEV_HASH==cfg["development_features_sha256"],"Development matrix hash mismatch")
        require(mh==MEM_HASH,"Development membership hash mismatch")
        with s.open("private/development.csv") as f:
            columns=next(csv.reader([f.readline().decode("utf-8")]))
        require(len(columns)==124 and len(set(columns))==124 and all(c in columns for c in FEATURES+["SK_ID_CURR","TARGET"]),"Frozen schema mismatch")
        with s.open("private/development.csv") as f:
            d=pd.read_csv(f,usecols=FEATURES+["SK_ID_CURR","TARGET"],float_precision="round_trip")
        with s.open("private/development_membership.csv") as f:
            m=pd.read_csv(f,usecols=["SK_ID_CURR","TARGET"])
        require(len(d)==246008 and int(d.TARGET.sum())==19860 and set(d.TARGET)=={0,1},"Frozen development counts mismatch")
        require(d.SK_ID_CURR.is_unique and d[["SK_ID_CURR","TARGET"]].equals(m[["SK_ID_CURR","TARGET"]]),"Membership or label order mismatch")
        hist_bytes=a.read(ROOT+"report/data/development/age_score_hist.csv")
        hist=pd.read_csv(io.BytesIO(hist_bytes),float_precision="round_trip")
        hist_hash=hashlib.sha256(hist_bytes).hexdigest()
        code_hash=hashlib.sha256(s.read("original/src/phase2a_features.py")).hexdigest()
    curves=[];metadata=[];checks=[];bandwidths=[]
    for feature in FEATURES:
        log=feature.endswith("_ratio")
        transform="log10" if log else "identity"
        groups={t:valid_values(d.loc[d.TARGET.eq(t),feature].to_numpy(dtype=np.float64),log) for t in (0,1)}
        full=np.concatenate([groups[t][0] for t in (0,1)])
        require(len(full)>0,feature+" has no valid data")
        h,sd,iqr=silverman(full)
        bandwidths.append(dict(feature=feature,n_pooled_valid=len(full),sample_sd=sd,iqr=iqr,bandwidth=h,transform=transform,degenerate=h==0))
        if feature=="age_years":
            require(np.all((full>=18)&(full<=100)),"Age outside frozen range")
            grid=np.linspace(18,100,821)
        elif feature=="EXT_SOURCE_2":
            require(np.all((full>=0)&(full<=1)),"Score outside frozen range")
            grid=np.linspace(0,1,501)
        elif h>0:
            grid=np.linspace(float(full.min()-3*h),float(full.max()+3*h),801)
        else:
            grid=np.array([float(full[0])])
        for t,(x,meta) in groups.items():
            require(len(x)>0,f"No valid group {feature}/{t}")
            q=np.quantile(x,QUANTS,method="linear")
            row=dict(feature=feature,target=t,**meta,bandwidth=h,transform=transform,
                     grid_min=float(grid[0]),grid_max=float(grid[-1]),grid_points=len(grid) if h>0 else 0,
                     density_integral="",**dict(zip(Q_NAMES,map(float,q))))
            check=dict(feature=feature,target=t,counts_close=True,degenerate=h==0)
            if feature in ("age_years","EXT_SOURCE_2"):
                hh=hist[(hist.feature==feature)&(hist.target==t)].sort_values("left")
                require(len(hh)>0 and hh.denominator.nunique()==1,"Missing A6 denominators")
                require(int(hh.denominator.iloc[0])==len(x)==int(hh.n.sum()),"A6 denominator mismatch")
                edges=np.r_[hh.left.to_numpy(),hh.right.iloc[-1]]
                check.update(a6_denominator=int(hh.denominator.iloc[0]),a6_hist_sum=int(hh.n.sum()),a6_denominator_match=True,
                             a6_bin_counts_match=bool(np.array_equal(np.histogram(x,bins=edges)[0],hh.n.to_numpy())))
            if h>0:
                dens=gaussian(x,grid,h)
                mass=analytic_mass(x,grid[0],grid[-1],h)
                if feature=="EXT_SOURCE_2":
                    dens+=gaussian(x,-grid,h)+gaussian(x,2-grid,h)
                    mass+=analytic_mass(x,-1,0,h)+analytic_mass(x,1,2,h)
                raw_integral=float(np.trapezoid(dens,grid))
                require(np.isfinite(dens).all() and (dens>=0).all() and raw_integral>0,"Invalid density")
                check.update(raw_grid_integral=raw_integral,analytic_grid_mass=mass,quadrature_abs_diff=abs(raw_integral-mass),
                             reflection=feature=="EXT_SOURCE_2",normalization=feature=="EXT_SOURCE_2")
                if feature=="EXT_SOURCE_2": dens/=raw_integral
                integral=float(np.trapezoid(dens,grid))
                if feature=="EXT_SOURCE_2": require(abs(integral-1)<1e-12,"Score normalization")
                row["density_integral"]=integral
                curves.extend(dict(feature=feature,target=t,x=float(g),density=float(v)) for g,v in zip(grid,dens))
                check["final_grid_integral"]=integral
            metadata.append(row);checks.append(check)
        print(f"{feature}: completed both label groups; grid={len(grid)}")
    save_csv(out/"kde_curves.csv",["feature","target","x","density"],curves)
    save_csv(out/"kde_metadata.csv",METAFIELDS,metadata)
    # Round-trip structural and numerical checks over delivered CSVs.
    cur=pd.read_csv(out/"kde_curves.csv",float_precision="round_trip"); met=pd.read_csv(out/"kde_metadata.csv",float_precision="round_trip")
    require(len(cur)==len(curves) and len(met)==8 and not cur.duplicated(["feature","target","x"]).any(),"Output structure")
    require(np.isfinite(cur[["x","density"]].to_numpy()).all() and (cur.density>=0).all(),"Output density")
    for feature in FEATURES:
        a0=cur[(cur.feature==feature)&(cur.target==0)];a1=cur[(cur.feature==feature)&(cur.target==1)]
        require(np.array_equal(a0.x.to_numpy(),a1.x.to_numpy()),"Shared grid")
        h0,h1=met.loc[met.feature.eq(feature),"bandwidth"].tolist()
        require(h0==h1,"Shared absolute bandwidth")
        for t in (0,1):
            a_t=cur[(cur.feature==feature)&(cur.target==t)]
            m_t=met[(met.feature==feature)&(met.target==t)].iloc[0]
            require(len(a_t)==m_t.grid_points,"Grid count")
            if len(a_t):
                require(np.all(np.diff(a_t.x)>0),"Grid order")
                require(abs(float(np.trapezoid(a_t.density,a_t.x))-m_t.density_integral)<1e-12,"CSV integral roundtrip")
    receipt=dict(status="PASS",scope="Post-validation development-only descriptive EDA; no model fitting, prediction or holdout read.",
                 source_archives={"S2":sh,"A6":ah},matrix_sha256=dh,matrix_columns_excluding_id_target=122,development_membership_sha256=mh,
                 id_label_order_match=True,development_rows=246008,positive_count=19860,negative_count=226148,
                 a6_age_score_hist_sha256=hist_hash,phase2a_source_sha256=code_hash,bandwidths=bandwidths,checks=checks,
                 curve_rows=len(cur),metadata_rows=len(met),csv_readback="PASS",fits=0,holdout_member_reads=0,
                 versions={"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__})
    (out/"receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("PASS:",len(cur),"density coordinates;",len(met),"metadata rows.")
if __name__=="__main__":main()
