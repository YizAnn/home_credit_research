"""Redraw the figures from archived aggregate results; no sample-level data."""
from pathlib import Path
import argparse, os, tempfile
from fontTools.ttLib import TTCollection
from matplotlib import image as mpimg
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MultipleLocator
ROOT = Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description="Draw Chapter 6 figures with Times New Roman and SimSun.")
parser.add_argument("--song-font", type=Path, help="Optional path to SimSun font (simsun.ttc).")
parser.add_argument("--latin-font", type=Path, help="Optional path to Times New Roman font (times.ttf).")
parser.add_argument("--allow-fallback", action="store_true", help="Allow clearly identified serif substitute fonts.")
parser.add_argument("--out", type=Path, default=ROOT.parent/"figures")
args=parser.parse_args()
D, OUT = ROOT/"data", args.out
temp=tempfile.TemporaryDirectory(prefix="credit_fonts_")
def register(path, wanted=None):
    path=Path(path)
    if not path.is_file():
        raise SystemExit(f"Font file not found: {path}")
    if path.suffix.lower()==".ttc":
        # Extract the requested face, so matplotlib never substitutes a different CJK regional face.
        coll=TTCollection(path)
        for i,f in enumerate(coll.fonts):
            names={n.toUnicode() for n in f["name"].names if n.nameID in (1,4,16)}
            if wanted in names:
                ext=".otf" if f.sfntVersion=="OTTO" else ".ttf"
                dst=Path(temp.name)/(f"font_{i}"+ext)
                f.save(dst)
                path=dst
                break
        else:
            raise SystemExit(f"Requested face {wanted!r} is not present in {path}")
    fontManager.addfont(str(path))
    family=FontProperties(fname=str(path)).get_name()
    return family
def find_font(name, custom, win_file):
    if custom:
        return register(custom,name)
    if os.name=="nt":
        p=Path(os.environ.get("WINDIR",r"C:\Windows"))/"Fonts"/win_file
        if p.is_file():
            return register(p,name)
    return next((f.name for f in fontManager.ttflist if f.name.casefold()==name.casefold()),None)
song=find_font("SimSun",args.song_font,"simsun.ttc")
latin=find_font("Times New Roman",args.latin_font,"times.ttf")
exact=(song=="SimSun" and latin=="Times New Roman")
if not exact:
    if not args.allow_fallback:
        raise SystemExit("SimSun and Times New Roman required. Install the fonts or use --song-font and --latin-font. No figures were overwritten.")
    if not song:
        p=Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
        song=register(p,"Noto Serif CJK SC") if p.exists() else next(
             (f.name for f in fontManager.ttflist if f.name=="Noto Serif CJK SC"),None)
    if not latin:
        latin=next((f.name for f in fontManager.ttflist if f.name=="Liberation Serif"),None)
    if not song or not latin: raise SystemExit("Serif substitute fonts unavailable.")
if not exact and not args.allow_fallback:
    raise SystemExit("Requested font faces not verified; no figures were overwritten.")
print(f"Chinese: {song}; Latin: {latin}; exact={exact}")
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":[latin,song],"font.size":9.4,
    "axes.labelsize":9.3,"axes.titlesize":9.7,"legend.fontsize":9,
    "xtick.labelsize":8.8,"ytick.labelsize":8.8,
    "text.color":"#252525","axes.labelcolor":"#252525","axes.edgecolor":"#555555",
    "xtick.color":"#333333","ytick.color":"#333333","axes.linewidth":0.65,
    "xtick.major.size":2.7,"ytick.major.size":2.7,"axes.spines.top":False,
    "axes.spines.right":False,"axes.unicode_minus":False,
    "pdf.fonttype":42 if exact else 3,"savefig.facecolor":"white"})
ORDER=["LR02_D","RF_D","GB02_D"]
COL=dict(zip(ORDER,["#315C80","#A66E51","#286C61"]))
LAB=dict(zip(ORDER,["逻辑回归","随机森林","LightGBM"]))
MARK=dict(zip(ORDER,["o","s","^"]))
STY=dict(zip(ORDER,["--","-.","-"]))
def title(ax,s): ax.set_title(s,loc="left",pad=8)
def grid(ax,axis="both"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color="#dddddd",lw=.45)
def legend(fig,points=False):
    hs=[Line2D([],[],color=COL[k],marker=MARK[k] if points else None,
               ls=STY[k],lw=1.4,ms=4.2,label=LAB[k]) for k in ORDER]
    fig.legend(handles=hs,loc="upper center",bbox_to_anchor=(.5,.996),ncol=3,
               frameon=False,handlelength=2.2,columnspacing=2.2)
def save(fig,name):
    fig.savefig(OUT/(name+".pdf"),dpi=350)
    plt.close(fig)
def unit(ax):
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    ax.set_xticks([0,.25,.5,.75,1]); ax.set_yticks([0,.25,.5,.75,1])
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))

# Development CV: mean and fold standard deviation (not confidence intervals).
base=pd.read_csv(D/"baseline_auc.csv")
ab=pd.read_csv(D/"snapshot_ablation.csv").set_index("removed_source")
assert len(base)==12 and len(ab)==9
fig=plt.figure(figsize=(7.65,3.1))
ax=fig.add_axes([.171,.18,.291,.63])
bx=fig.add_axes([.655,.18,.325,.63])
y=np.arange(4)
for model,k,off in zip(["Logistic","随机森林","LightGBM"],ORDER,[-.17,0,.17]):
    q=base[base.model==model].set_index("group").loc[list("ABCD")]
    ax.errorbar(q.auc_mean,y+off,xerr=q.auc_sd,fmt=MARK[k],ms=4.3,
                color=COL[k],elinewidth=.9,capsize=2.0,zorder=3)
ax.set_yticks(y,["基础申请","加入外部评分","加入征信及历史申请","加入详细行为"])
ax.set_ylim(3.6,-.6);ax.set_xlim(.646,.786)
ax.set_xticks([.65,.69,.73,.77]);ax.set_xlabel("ROC-AUC")
ax.spines["left"].set_visible(False);ax.tick_params(axis="y",length=0,pad=4)
grid(ax,"x");title(ax,"(a) 逐步增加信用资料")
sel=["外部评分","征信主表","历史申请","分期支付","信用卡","POS现金贷款","征信月度","征信两表"]
labels=["外部评分","征信贷款","历史申请","分期支付","信用卡","消费分期及现金贷","征信月度","征信贷款及月度"]
q=ab.loc[sel];yy=np.arange(len(sel))
bx.errorbar(100*q.delta_auc_mean.iloc[:7],yy[:7],xerr=100*q.delta_auc_sd.iloc[:7],
             fmt="o",ms=4.1,color="#344B5D",capsize=2.2,lw=.9,zorder=3)
bx.errorbar(100*q.delta_auc_mean.iloc[-1],yy[-1],xerr=100*q.delta_auc_sd.iloc[-1],
             fmt="D",ms=4.3,color="#344B5D",capsize=2.2,lw=.9,zorder=3)
bx.axvline(0,color="#555555",lw=.85)
bx.axhline(6.5,color="#aaaaaa",ls=":",lw=.65)
bx.set_yticks(yy,labels);bx.set_ylim(7.6,-.6)
bx.set_xlim(-4.05,.55);bx.set_xticks([-4,-3,-2,-1,0])
bx.set_xlabel("AUC 变化（百分点）")
bx.spines["left"].set_visible(False);bx.tick_params(axis="y",length=0,pad=4)
grid(bx,"x");title(bx,"(b) 删除信用资料")
# Marker-only legend is appropriate for means.
fig.legend(handles=[Line2D([],[],color=COL[k],marker=MARK[k],ls="None",ms=4.5,label=LAB[k])
                    for k in ORDER],loc="upper center",bbox_to_anchor=(.30,.996),
           ncol=3,frameon=False,columnspacing=1.4,handlelength=1)
save(fig,"F11_credit_information")

# Archived empirical curves and paired bootstrap estimates.
roc=pd.read_csv(D/"roc_coordinates.csv");pr=pd.read_csv(D/"pr_coordinates.csv")
pairs=pd.read_csv(D/"paired_auc.csv").set_index("second")
assert len(pairs)==3 and (pairs.resamples==2000).all()
fig=plt.figure(figsize=(7.65,2.88))
a=fig.add_axes([.092,.205,.235,.62])
b=fig.add_axes([.411,.205,.235,.62])
c=fig.add_axes([.747,.205,.235,.62])
for ax,df,x,y,kind in [(a,roc,"fpr","tpr","auc"),(b,pr,"recall","precision","ap")]:
    unit(ax);grid(ax)
    if kind=="auc":
        ax.plot([0,1],[0,1],color="#999999",ls=":",lw=.9)
        ax.set_xlabel("假正率");ax.set_ylabel("真正率");title(ax,"(a) ROC 曲线")
    else:
        ax.axhline(.08072776937710356,color="#999999",ls=":",lw=.9)
        ax.set_xlabel("召回率");ax.set_ylabel("精确率");title(ax,"(b) PR 曲线")
    for k in ORDER:
        q=df[df.model==k];assert len(q)==201
        ax.plot(q[x],q[y],color=COL[k],ls=STY[k],lw=1.5 if k==ORDER[-1] else 1.15)
    # Fewer ticks when panels are narrow.
    ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1])
    ax.tick_params(axis="both",pad=2)
comparators=[("LR02_D","逻辑回归"),("RF_D","随机森林"),("GB01_D","300棵树配置")]
for i,(k,label) in enumerate(comparators):
    q=pairs.loc[k];y=2-i
    x=100*q.estimate;lo=100*q.lower95;hi=100*q.upper95
    c.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt="o",color="#344B5D",
               ms=4.4,lw=1.1,capsize=2.4,zorder=3)
    c.text(-.28,y+.24,label,ha="left",va="bottom",fontsize=8.4)
c.axvline(0,color="#777777",ls=":",lw=.8)
c.set_xlim(-.32,3.45);c.set_ylim(-.36,2.65)
c.set_xticks([0,1,2,3]);c.set_yticks([])
c.spines["left"].set_visible(False)
c.set_xlabel("AUC 差值（百分点）")
grid(c,"x");title(c,"(c) 配对差值")
legend(fig);save(fig,"F12_discrimination")

# Probability calibration: archived observed rates/Wilson limits.
cal=pd.read_csv(D/"historical_grouped_calibration.csv")
gain=pd.read_csv(D/"cumulative_gains.csv")
fig=plt.figure(figsize=(7.65,2.85))
ax=fig.add_axes([.095,.195,.365,.62]);bx=fig.add_axes([.60,.195,.375,.62])
ax.plot([0,.33],[0,.33],ls=":",lw=.9,color="#999999")
for k in ORDER:
    q=cal[cal.model==k].sort_values("bin");assert len(q)==10
    ax.errorbar(q.mean_pred,q.observed,
                yerr=np.array([q.observed-q.lo95,q.hi95-q.observed]),
                fmt=MARK[k],ms=4.0,color=COL[k],elinewidth=.8,capsize=2.0,zorder=3)
ax.set_xlim(0,.33);ax.set_ylim(0,.33);ax.set_xticks([0,.1,.2,.3]);ax.set_yticks([0,.1,.2,.3])
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.set_xlabel("组内平均预测概率");ax.set_ylabel("实际事件率");grid(ax)
title(ax,"(a) 概率校准")
unit(bx);grid(bx)
bx.plot([0,1],[0,1],color="#999999",ls=":",lw=.9)
bx.axvline(.1,color="#999999",ls="--",lw=.65)
for k in ORDER:
    q=gain[gain.model==k];assert len(q)==101
    bx.plot(q.sample_fraction,q.captured_event_fraction,color=COL[k],
            ls=STY[k],lw=1.5 if k==ORDER[-1] else 1.15)
    r=q.iloc[10]
    bx.plot(r.sample_fraction,r.captured_event_fraction,MARK[k],ms=4.3,color=COL[k],zorder=4)
bx.set_xlabel("按风险排序选取的申请比例");bx.set_ylabel("累计事件覆盖率")
title(bx,"(b) 风险筛查")
legend(fig,points=True);save(fig,"F13_calibration_gains")


# SHAP: retain the image of the original plotted points and color bar, 
# typeset all labels using the same font family and reconstruct the bars from verified aggregates.
shap=pd.read_csv(D/"shap_comparison.csv").set_index("feature")
features=["EXT_SOURCE_2","EXT_SOURCE_3","EXT_SOURCE_1","AMT_GOODS_PRICE",
          "previous_application__cnt_payment_mean","AMT_CREDIT","AMT_ANNUITY","DAYS_EMPLOYED"]
names=["外部评分2","外部评分3","外部评分1","商品价格",
       "历史贷款平均期数","贷款金额","年金金额","就业天数"]
vals=shap.loc[features,"mean_abs_shap_historical"].to_numpy()
W,H=591.2,248.4
fig=plt.figure(figsize=(W/72,H/72))
def rect(x0,y0,x1,y1):
    return [x0/W, (H-y1)/H, (x1-x0)/W, (y1-y0)/H]
ys=27.36+23.406*np.arange(8)
ax=fig.add_axes(rect(83.6,0,197.0,H))
ax.set_xlim(0,.43);ax.set_ylim(H,0)
ax.barh(ys,vals,height=10.2,color="#557B8C")
for y,v in zip(ys,vals):
    ax.text(v+.009,y,f"{v:.3f}",ha="left",va="center",fontsize=8.3)
ax.axis("off")
for y,label in zip(ys,names):
    fig.text(74.3/W,(H-y)/H,label,ha="right",va="center",fontsize=8.7)
fig.text(132.8/W,(H-238.8)/H,"平均绝对贡献",ha="center",va="center",fontsize=8.9)
# Exactly the old panel location and tick positions; no new SHAP values are calculated.
clip=(197.2,9.5,527.7,209.0)
mid=fig.add_axes(rect(*clip))
mid.imshow(mpimg.imread(D/"shap_plot_panel.png"),extent=(clip[0],clip[2],clip[3],clip[1]),aspect="auto",interpolation="nearest")
mid.set_xlim(clip[0],clip[2]);mid.set_ylim(clip[3],clip[1])
mid.set_xticks([232.63,286.665,340.7,394.735,448.77,502.805],["-1.0","-0.5","0.0","0.5","1.0","1.5"])
mid.set_yticks([])
mid.spines[:].set_visible(False);mid.tick_params(axis="x",length=2.6,pad=2.5,labelsize=8.7)
mid.set_xlabel("SHAP值（log-odds）",labelpad=3,fontsize=9.3)
cb=fig.add_axes(rect(539.6,41.7,547.65,191.8))
cb.imshow(mpimg.imread(D/"shap_colorbar.png"),aspect="auto",interpolation="nearest");cb.axis("off")
fig.text(554/W,(H-42.23)/H,"高",ha="left",va="center",fontsize=9)
fig.text(554/W,(H-191.27)/H,"低",ha="left",va="center",fontsize=9)
fig.text(571/W,(H-116.75)/H,"特征值的样本内秩",rotation=90,ha="center",va="center",fontsize=9)
save(fig,"F14_shap_importance")
print("Four figures saved; exact fonts:",exact)
