"""Render EDA from audited development-only aggregates and supplied KDE coordinates."""
from pathlib import Path
import tempfile
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, LogNorm
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from matplotlib.backends.backend_pdf import PdfPages
from fontTools.ttLib import TTCollection
R=Path(__file__).resolve().parent; D=R/'data'; K=R/'kde_source'; O=R/'figures'; O.mkdir(exist_ok=True)
N=246008; E=19860; base=E/N
def font_setup():
    avail={f.name for f in fm.fontManager.ttflist}
    for z in ('SimSun','Songti SC','Source Han Serif SC','Noto Serif CJK SC'):
        if z in avail: return z
    ttc=Path('/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc')
    if ttc.exists():
        p=Path(tempfile.gettempdir())/'eda-noto-serif-cn-regular.otf'
        if not p.exists(): TTCollection(ttc).fonts[2].save(p)
        fm.fontManager.addfont(p); return fm.FontProperties(fname=p).get_name()
    raise RuntimeError('请安装宋体或思源宋体')
zh=font_setup(); avail={f.name for f in fm.fontManager.ttflist}
en='Times New Roman' if 'Times New Roman' in avail else 'Liberation Serif'
plt.rcParams.update({'font.family':[en,zh],'font.size':8.7,'axes.titlesize':9.4,'axes.labelsize':8.8,'xtick.labelsize':8.2,'ytick.labelsize':8.2,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.unicode_minus':False,'pdf.fonttype':3,'mathtext.fontset':'stix','figure.facecolor':'white','axes.facecolor':'white','axes.labelcolor':'#263b47','text.color':'#263b47','xtick.color':'#263b47','ytick.color':'#263b47'})
W=6.55; navy='#315d78'; red='#a14a38'; teal='#4d8177'; gold='#c28a4b'; pale='#c9d9dd'; gray='#82909a'; ink='#263b47'; light='#e5e8e8'; figs=[]
def save(f,name):
    f.savefig(O/(name+'.pdf')); f.savefig(O/(name+'.png'),dpi=220); figs.append(f)
def panel(a,s):a.set_title(s,loc='left',pad=7,fontweight='bold')
def clean(a,axis=None):
    a.tick_params(length=2.5,width=.65)
    if axis: a.set_axisbelow(True);a.grid(axis=axis,color='#e3e7e8',lw=.6)
def wilson(e,n):
    e=np.asarray(e,dtype=float);n=np.asarray(n,dtype=float); p=e/n; z=1.95996398454; den=1+z*z/n
    c=(p+z*z/(2*n))/den; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return c-h,c+h
def verify(d):
    assert (d.n>=0).all() and (d.events>=0).all() and (d.events<=d.n).all() and d.n.sum()==N and d.events.sum()==E

# KDE validation: only inspect supplied coordinates, metadata, receipt and A6 aggregate.
for line in (K/'SHA256SUMS.txt').read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    assert hashlib.sha256((K/name.lstrip('*')).read_bytes()).hexdigest()==digest
receipt=json.loads((K/'receipt.json').read_text())
assert receipt['status']=='PASS' and receipt['fits']==0 and receipt['holdout_member_reads']==0
assert receipt['development_rows']==N and receipt['positive_count']==E
assert hashlib.sha256((D/'age_score_hist.csv').read_bytes()).hexdigest()==receipt['a6_age_score_hist_sha256']
kde=pd.read_csv(K/'kde_curves.csv'); meta=pd.read_csv(K/'kde_metadata.csv')
h=pd.read_csv(D/'age_score_hist.csv')
assert len(kde)==5848 and len(meta)==8 and not kde.duplicated(['feature','target','x']).any()
assert np.isfinite(kde[['x','density']]).all().all() and kde.density.ge(0).all()
for key in meta.feature.unique():
    m=meta[meta.feature==key].set_index('target')
    assert len(m)==2 and m.bandwidth.nunique()==1
    assert (m.n_total==pd.Series({0:N-E,1:E})).all()
    assert (m.n_valid+m.n_missing+m.n_excluded_nonpositive+m.n_excluded_nonfinite==m.n_total).all()
    x0=None
    for y in (0,1):
        t=kde[(kde.feature==key)&(kde.target==y)].sort_values('x')
        x=t.x.to_numpy()
        assert len(x)==m.loc[y,'grid_points'] and np.all(np.diff(x)>0)
        assert np.isclose(x[0],m.loc[y,'grid_min']) and np.isclose(x[-1],m.loc[y,'grid_max'])
        area=np.trapezoid(t.density,x) if hasattr(np,'trapezoid') else np.trapz(t.density,x)
        assert np.isclose(area,m.loc[y,'density_integral'],atol=1e-10) and np.isclose(area,1,atol=1e-6)
        if x0 is not None: assert np.array_equal(x0,x)
        x0=x
        if key in ('age_years','EXT_SOURCE_2'):
            old=h[(h.feature==key)&(h.target==y)]
            assert old.n.sum()==m.loc[y,'n_valid']==old.denominator.iloc[0]
    if key=='EXT_SOURCE_2': assert np.allclose(m.density_integral,1,atol=1e-12)

def draw_kde(a,key):
    for y,color in [(0,navy),(1,red)]:
        t=kde[(kde.feature==key)&(kde.target==y)].sort_values('x')
        x=t.x.to_numpy(); density=t.density.to_numpy()
        a.fill_between(x,0,density,color=color,alpha=.12)
        a.plot(x,density,lw=1.65,c=color)
    a.set_ylim(bottom=0); clean(a,'y')
    
def density_legend(f,y=.995):
    f.legend(handles=[Line2D([0],[0],c=navy,lw=1.65,label='未发生还款困难'),Line2D([0],[0],c=red,lw=1.65,label='发生还款困难')],loc='upper center',bbox_to_anchor=(.5,y),ncol=2,frameon=False,fontsize=8.3,handlelength=1.8)

# Figure 1: score 1/3 missingness mosaic + historical coverage patterns and margins.
s=pd.read_csv(D/'score_missing.csv',dtype={'group':str});s.group=s.group.str.zfill(3);verify(s)
assert len(s)==8
s['g1']=s.group.str[0];s['g3']=s.group.str[2]
q=s.groupby(['g1','g3'])[['n','events']].sum()
p=pd.read_csv(D/'source_coverage_patterns.csv');verify(p);assert len(p)==64
cols=['bureau','bureau_monthly','previous_application','pos','credit_card','installments']
labels=['征信\n贷款','征信\n月度','历史\n申请','消费分期\n现金贷','信用卡','分期\n支付']
m=pd.read_csv(D/'source_coverage_margins.csv').set_index('source')
for c in cols:
    assert p.loc[p[c]==1,'n'].sum()==m.loc[c,'n']
f=plt.figure(figsize=(W,2.35));g=f.add_gridspec(1,2,left=.115,right=.99,top=.81,bottom=.055,width_ratios=[1.12,1.81],wspace=.16)
a=f.add_subplot(g[0]);a.set_xlim(0,1);a.set_ylim(0,1);a.axis('off')
cmap=LinearSegmentedColormap.from_list('mosaic',['#e4eeed','#9cbdbb','#447c83'])
x=0
for g1 in ['0','1']:
    w=q.loc[g1].n.sum()/N; y=0
    for g3 in ['1','0']:
        row=q.loc[(g1,g3)]; h=row.n/q.loc[g1].n.sum();rate=row.events/row.n; frac=row.n/N
        col=cmap(np.clip((rate-.07)/.032,0,1))
        lum=.2126*col[0]+.7152*col[1]+.0722*col[2]
        a.add_patch(Rectangle((x,y),w,h,fc=col,ec='white',lw=2))
        a.text(x+w/2,y+h/2,f'{frac:.1%} / {rate:.1%}',ha='center',va='center',fontsize=8.2,color='white' if lum<.59 else ink)
        if g1=='0': a.text(-.045,y+h/2,'评分3缺失' if g3=='1' else '评分3可用',ha='right',va='center',fontsize=7.8)
        y+=h
    a.text(x+w/2,1.045,'评分1可用' if g1=='0' else '评分1缺失',ha='center',va='bottom',fontsize=8.8)
    x+=w
a.text(-.24,1.17,'(a) 外部评分的联合缺失',transform=a.transAxes,fontsize=9.4,fontweight='bold')
b=f.add_subplot(g[1]);b.axis('off');b.set_xlim(-.5,8.7);b.set_ylim(6.7,-1.12)
for i,c in enumerate(cols):
    b.text(i,-.18,labels[i]+f'\n{m.loc[c,"n"]/N:.1%}',ha='center',va='bottom',fontsize=7.3,linespacing=1.05)
b.text(6.25,-.18,'申请占比',ha='left',va='bottom',fontsize=8.2)
p=p.sort_values('n',ascending=False).reset_index(drop=True); top=p.iloc[:6]
for i,row in top.iterrows():
    if i%2==0:b.add_patch(Rectangle((-.42,i-.08),8.98,.86,fc='#f4f6f6',ec='none',zorder=0))
    have=row[cols].to_numpy(dtype=int)==1
    b.scatter(np.arange(6),np.full(6,i+.36),s=22,facecolor='#e0e6e8',edgecolor='none')
    if have.sum()>1:b.plot([np.flatnonzero(have)[0],np.flatnonzero(have)[-1]],[i+.36]*2,c=navy,lw=.9)
    b.scatter(np.flatnonzero(have),np.full(have.sum(),i+.36),s=30,c=navy,edgecolor='none',zorder=4)
    share=row.n/N
    b.barh(i+.36,share*4.4,left=5.65,height=.38,color=navy)
    b.text(5.65+share*4.4+.08,i+.36,f'{share:.1%}',va='center',ha='left',fontsize=8.2)
b.text(2.5,6.35,'其余组合',ha='center',va='center',fontsize=8.2,color=gray)
b.text(5.7,6.35,f'{(N-top.n.sum())/N:.1%}',ha='left',va='center',fontsize=8.2,color=gray)
b.text(0,1.17,'(b) 六类历史资料的主要覆盖组合',transform=b.transAxes,fontsize=9.4,fontweight='bold')
save(f,'G01_availability')

# Figure 2: verified KDE curves and observed age/score-bin event rates.
h=pd.read_csv(D/'age_score_hist.csv');r=pd.read_csv(D/'age_score_risk.csv')
f,axes=plt.subplots(2,2,figsize=(W,2.95),sharex='col',gridspec_kw={'height_ratios':[1,1]})
f.subplots_adjust(left=.115,right=.97,bottom=.145,top=.82,wspace=.25,hspace=.13)
for j,(key,label,xlabel) in enumerate([('age_years','(a) 年龄','年龄（岁）'),('EXT_SOURCE_2','(b) 外部评分2','外部评分2')]):
    a=axes[0,j];b=axes[1,j]
    draw_kde(a,key);panel(a,label)
    t=r[(r.feature==key)&r.left.notna()&r.n.ge(200)].sort_values('left')
    x=(t.left+t.right)/2; y=t.rate
    b.errorbar(x,y,yerr=[y-t.lo95,t.hi95-y],fmt='o',ls='-',lw=1.15,ms=3.2,c=navy,elinewidth=.7,capsize=1.75)
    b.axhline(base,c=gray,lw=.85,ls='--');b.set_ylim(0,.26);b.set_yticks([0,.1,.2]);b.yaxis.set_major_formatter(PercentFormatter(1,0));clean(b,'y');b.set_xlabel(xlabel)
    if j==0:a.set_ylabel('核密度');b.set_ylabel('还款困难率')
    else: b.tick_params(labelleft=False)
    b.set_xlim(18,72) if j==0 else b.set_xlim(0,1)
f.legend(handles=[Line2D([0],[0],c=navy,lw=1.65,label='未发生还款困难'),Line2D([0],[0],c=red,lw=1.65,label='发生还款困难'),Line2D([0],[0],c=gray,ls='--',label='总体事件率')],loc='upper center',bbox_to_anchor=(.5,.99),ncol=3,frameon=False,fontsize=8.1,handlelength=1.6)
save(f,'G02_distributions')

# Figure 3: compare deviation from the same score-bin sample rate, in percentage points.
d=pd.read_csv(D/'score_burden_grid.csv')
bins=[f'[{i/10:.1f},{(i+1)/10:.1f})' for i in range(8)]
f=plt.figure(figsize=(W,3.52));g=f.add_gridspec(2,2,left=.125,right=.875,top=.83,bottom=.115,wspace=.14,hspace=.48,height_ratios=[1,1.16])
axs=[f.add_subplot(g[1,i]) for i in range(2)]
density_legend(f)
for i,(key,title,ticks) in enumerate([('credit_income_ratio','(a) 贷款金额 / 收入',[.05,.1,.5,1,5,10,50]),('annuity_income_ratio','(b) 贷款年金 / 收入',[.005,.01,.05,.1,.5,1])]):
    a=f.add_subplot(g[0,i]);draw_kde(a,key);panel(a,title)
    mm=meta[meta.feature==key].iloc[0]
    a.set_xlim(mm.grid_min,mm.grid_max)
    a.set_xticks(np.log10(ticks),[f'{x:g}' for x in ticks]);a.set_xlabel('比值（对数尺度）')
    if i==0:a.set_ylabel('对数比值核密度')

cm=LinearSegmentedColormap.from_list('signed',['#3e7893','#f5f5f2','#b05b45'])
norm=TwoSlopeNorm(vmin=-4,vcenter=0,vmax=4)
for i,(ratio,name) in enumerate([('credit_income_ratio','(a) 贷款金额 / 收入'),('annuity_income_ratio','(b) 贷款年金 / 收入')]):
    a=axs[i];z=d[d.ratio==ratio];verify(z)
    n=z.pivot(index='ratio_bin',columns='score_bin',values='n');e=z.pivot(index='ratio_bin',columns='score_bin',values='events')
    basecol=e.sum(axis=0)/n.sum(axis=0); n=n.loc[[f'Q{i}' for i in range(1,6)],bins]; e=e.loc[n.index,bins]
    dif=(e/n-basecol.loc[bins])*100; v=dif.to_numpy(); good=n.to_numpy()>=200
    im=a.imshow(np.ma.masked_where(~good,v),cmap=cm,norm=norm,aspect='auto',interpolation='none')
    for rr,cc in np.ndindex(v.shape):
        if good[rr,cc]:
            color=cm(norm(v[rr,cc]));lum=.2126*color[0]+.7152*color[1]+.0722*color[2]
            a.text(cc,rr,f'{0 if abs(v[rr,cc])<.05 else v[rr,cc]:+.1f}',ha='center',va='center',fontsize=7.9,color='white' if lum<.5 else ink)
        else:a.text(cc,rr,'—',ha='center',va='center',fontsize=8,color=gray)
    a.set_xticks(np.arange(8),[f'{(i+.5)/10:.2f}' for i in range(8)])
    a.set_yticks(np.arange(5),['最低20%','20–40%','40–60%','60–80%','最高20%'] if i==0 else ['']*5)
    a.tick_params(axis='both',which='both',length=0,pad=3)
    a.set_xticks(np.arange(-.5,8,1),minor=True);a.set_yticks(np.arange(-.5,5,1),minor=True);a.grid(which='minor',c='white',lw=.75)
    for sp in a.spines.values():sp.set_visible(False)
    a.set_xlabel('外部评分2（区间中点）')
cax=f.add_axes([.906,.122,.016,.35])
cb=f.colorbar(im,cax=cax,ticks=[-4,-2,0,2,4]);cb.ax.tick_params(labelsize=8,length=2);cb.outline.set_visible(False);cb.set_label('事件率差（百分点）',fontsize=8.1)
save(f,'G03_burden_within_score')

# Figure 4: two distributions chosen for high coverage + explicit coverage of all four.
w=pd.read_csv(D/'window_pairs.csv').set_index('source');z=pd.read_csv(D/'window_hist2d.csv')
f=plt.figure(figsize=(W,2.50));g=f.add_gridspec(1,3,left=.09,right=.98,top=.83,bottom=.36,width_ratios=[1,1,1.45],wspace=.38)
cm=LinearSegmentedColormap.from_list('joint',['#edf3f3','#a9c7ce','#628f9e','#2d526a'])
norm=LogNorm(vmin=1e-5,vmax=1)
for i,(key,name) in enumerate([('POS_CASH_balance','(a) 消费分期及现金贷款'),('installments_payments','(b) 分期支付')]):
    a=f.add_subplot(g[i]);t=z[z.source==key];q=w.loc[key]
    arr=t.pivot(index='y_left',columns='x_left',values='n').sort_index().sort_index(axis=1).to_numpy()/q.n_both
    assert np.isclose(arr.sum(),1)
    im=a.imshow(np.ma.masked_equal(arr,0),cmap=cm,norm=norm,origin='lower',extent=[0,1,0,1],aspect='equal',interpolation='none')
    a.plot([0,1],[0,1],lw=.6,c=gray,ls='--')
    a.set_xticks([0,.5,1]);a.set_yticks([0,.5,1]);a.set_xlabel('全历史比例');clean(a)
    if i==0:a.set_ylabel('近期比例')
    else:a.tick_params(labelleft=False)
    a.set_title(name,fontsize=8.9,loc='left',pad=7)
cax=f.add_axes([.09,.147,.40,.035]);cb=f.colorbar(im,cax=cax,orientation='horizontal',ticks=[1e-5,1e-3,.1,1]);cb.ax.set_xticklabels(['0.001%','0.1%','10%','100%']);cb.ax.tick_params(labelsize=7.6,length=2);cb.outline.set_visible(False)
b=f.add_subplot(g[2])
names=[('POS_CASH_balance','消费分期及现金贷款'),('credit_card_balance','信用卡'),('installments_payments','分期支付'),('bureau_balance','征信月度状态')]
for i,(key,name) in enumerate(names):
    q=w.loc[key];assert q.n_both+q.n_left_only+q.n_right_only+q.n_neither==N and q.n_right_only==0
    v=q.n_both/N; only=q.n_left_only/N
    b.barh(i,v,fc=teal,height=.5);b.barh(i,only,left=v,fc=pale,height=.5);b.barh(i,q.n_neither/N,left=v+only,fc=light,height=.5)
    b.text(0,i-.35,name,va='bottom',ha='left',fontsize=8.05)
    if v>=.19:b.text(v/2,i,f'{v:.1%}',ha='center',va='center',fontsize=7.6,color='white' if v>=.19 else ink)
    if only>.18:b.text(v+only/2,i,f'{only:.1%}',ha='center',va='center',fontsize=7.6)
b.set_ylim(3.52,-.72);b.set_xlim(0,1);b.set_xticks([0,.5,1]);b.xaxis.set_major_formatter(PercentFormatter(1,0));b.set_yticks([]);clean(b);b.spines['left'].set_visible(False);panel(b,'(c) 可计算比例的申请占比')
f.legend(handles=[Patch(fc=teal,label='两种比例均可计算'),Patch(fc=pale,label='仅全历史可计算'),Patch(fc=light,label='均不可计算')],loc='lower right',bbox_to_anchor=(.99,.018),ncol=1,frameon=False,fontsize=7.6,handlelength=1.3,handleheight=.7,labelspacing=.25)
cb.set_label('网格占比',fontsize=8)
save(f,'G04_history_windows')

# Figure 5: score-stratified observed risk; pointwise Wilson bands only for low/high extremes.
d=pd.read_csv(D/'score_history_grid.csv',dtype={'behavior_bin':str});d=d[d.source=='installments_payments']
bins=[f'[{i/10:.1f},{(i+1)/10:.1f})' if i<9 else '[0.9,1.0]' for i in range(10)]
groups=[('0','0%',navy),('(0,0.1]','(0,10%]',teal),('(0.1,0.3]','(10%,30%]',gold),('(0.3,1]','(30%,100%]',red),('missing','比例缺失',gray)]
f,axs=plt.subplots(1,2,figsize=(W,2.55),sharey=True)
f.subplots_adjust(left=.105,right=.98,top=.85,bottom=.32,wspace=.13)
for a,(window,title) in zip(axs,[('all','(a) 全部可用历史'),('due_last180d','(b) 近180天')]):
    u=d[d.window==window];verify(u);x=np.arange(10)/10+.05
    for bin,label,color in groups:
        q=u[u.behavior_bin==bin].set_index('score_bin').loc[bins];n=q.n.to_numpy();ev=q.events.to_numpy();valid=n>=200
        rate=np.divide(ev,n,out=np.full(10,np.nan),where=n>0);rate[~valid]=np.nan
        a.plot(x,rate,c=color,ls='--' if bin=='missing' else '-',marker='o',ms=3,lw=1.25,label=label)
        if bin in ('0','(0.3,1]'):
            lo=np.full(10,np.nan);hi=np.full(10,np.nan); lo[valid],hi[valid]=wilson(ev[valid],n[valid])
            a.fill_between(x,lo,hi,color=color,alpha=.13,linewidth=0)
    a.axhline(base,ls=':',lw=.85,c=gray);a.set_xticks(np.arange(0,1.01,.2));a.set_xlim(0,1);a.set_ylim(0,.40);a.yaxis.set_major_formatter(PercentFormatter(1,0));a.set_xlabel('外部评分2（区间中点）');clean(a,'y');panel(a,title)
axs[0].set_ylabel('还款困难率')
f.legend(handles=[Line2D([0],[0],c=color,ls='--' if bin=='missing' else '-',marker='o',ms=3,lw=1.3,label=label) for bin,label,color in groups],loc='lower center',bbox_to_anchor=(.53,.022),ncol=5,frameon=False,fontsize=8,handlelength=1.4,columnspacing=.7)
save(f,'G05_installment_risk')
with PdfPages(R/'第三章_KDE组图预览.pdf') as pdf:
    for f in figs:pdf.savefig(f);plt.close(f)
print('Rendered',len(figs),'figures')
