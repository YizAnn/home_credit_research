"""Relationship and aggregation of the credit records; no empirical data are modified."""
from pathlib import Path
import tempfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, FancyArrowPatch
from fontTools.ttLib import TTCollection

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
def font_setup():
    names={x.name for x in fm.fontManager.ttflist}
    for n in ('SimSun','STSong','Songti SC','Source Han Serif SC','Noto Serif CJK SC'):
        if n in names: return n
    p=Path('/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc')
    if p.exists():
        dest=Path(tempfile.gettempdir())/'hc-logic-song.otf'
        if not dest.exists(): TTCollection(p).fonts[2].save(dest)
        fm.fontManager.addfont(dest)
        return fm.FontProperties(fname=dest).get_name()
    raise RuntimeError('Install a Chinese Song-style font.')
zh=font_setup()
en='Times New Roman' if 'Times New Roman' in {x.name for x in fm.fontManager.ttflist} else 'Liberation Serif'
plt.rcParams.update({'font.family':[en,zh],'mathtext.fontset':'stix','pdf.fonttype':3,'axes.unicode_minus':False})
fig, ax = plt.subplots(figsize=(7.9, 3.30))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 100)
ax.set_ylim(0, 43.4)
ax.axis('off')
ink = '#26363e'
blue = '#385e79'
green = '#3d776b'
blue_fill = '#eaf0f5'
green_fill = '#e6f0ec'
sand_fill = '#faf6eb'
sand_edge = '#bcaa85'
gray_edge = '#a1b2bc'

def box(x, y, w, h, label, fill, edge, size=10.0):
    ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, facecolor=fill,
                 edgecolor=edge, linewidth=.8, zorder=3))
    ax.text(x,y,label,ha='center',va='center',color=ink,fontsize=size,
            linespacing=1.22,zorder=4)

def line(points, color=blue, dashed=False, arrow=True):
    kw = dict(color=color, linewidth=.95,
              linestyle='--' if dashed else '-', zorder=2)
    if len(points)>2 or not arrow:
        p = points[:-1] if arrow else points
        xs, ys = zip(*p)
        ax.plot(xs,ys,**kw)
    if arrow:
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',
                     mutation_scale=9,shrinkA=0,shrinkB=0,**kw))

def note(x,y,s,size=9.1):
    ax.text(x,y,s,ha='center',va='center',color=green,fontsize=size,zorder=5)

xa,xp,xb,xm,xh,xi = 8.8,24.7,40.3,55.9,73.4,91.1
# Input records. Each heading appears only once.
for x,w,label in [
    (xa,15.5,'当前申请\n（含外部评分）'),
    (xp,14.5,'历史申请'),
    (xb,14.5,'征信贷款'),
    (xm,14.5,'征信月度状态'),
    (xh,17.5,'消费分期及现金贷款\n与信用卡月度记录'),
    (xi,15.7,'分期支付')]:
    box(x,35.9,w,5.0,label,blue_fill,blue,9.6 if x==xh else 10.0)

# Previous applications are consulted only for matching historical loans.
line([(xp,38.4),(xp,41.0),(82.65,41.0),(82.65,31.7)],green,True)
note(52.9,42.0,'核查历史贷款的归属及申请日期')
# The bureau balance source obtains the applicant from the date-eligible bureau loan.
box(xa,26.9,15.5,6.0,'清理变量取值\n构造财务比率',sand_fill,sand_edge)
box(xp,26.9,14.5,6.0,'按决定日\n筛选历史申请',sand_fill,sand_edge)
box(xb,26.9,14.5,6.0,'按发生日及更新日\n筛选征信贷款',sand_fill,sand_edge,9.7)
box(xm,26.9,14.5,6.0,'通过征信贷款\n确定申请归属',sand_fill,sand_edge,9.9)
box(82.25,26.9,33.0,6.0,'核对各资料中的贷款归属\n整理可用的履约记录',sand_fill,sand_edge,10.1)
for x in [xa,xp,xb,xm]:
    line([(x,33.4),(x,29.9)])
for x in [xh,xi]:
    line([(x,33.4),(x,31.7),(82.25,31.7)],arrow=False)
line([(82.25,31.7),(82.25,29.9)])
line([(47.55,26.9),(48.65,26.9)],green,True)

# Statistics are computed within the data source before joining.
box(xa,15.3,15.5,7.0,'基础申请特征\n与外部评分',green_fill,green,10.3)
box(32.5,15.3,30.1,7.0,'分别汇总历史申请和征信贷款\n描述借款经历与债务状况',green_fill,green,9.9)
box(73.4,15.3,49.4,7.0,'按不同历史时段统计履约行为\n计算不良记录比例等信用特征',green_fill,green,10.3)
line([(xa,23.9),(xa,18.8)],green)
line([(xp,23.9),(xp,21.4),(32.5,21.4)],green,arrow=False)
line([(xb,23.9),(xb,21.4),(32.5,21.4)],green,arrow=False)
line([(32.5,21.4),(32.5,18.8)],green)
line([(xm,23.9),(xm,21.4),(73.4,21.4)],green,arrow=False)
line([(82.25,23.9),(82.25,21.4),(73.4,21.4)],green,arrow=False)
line([(73.4,21.4),(73.4,18.8)],green)
# Final groups. No counts and no repeated letter labels.
for x in [xa,32.5,73.4]:
    line([(x,11.8),(x,9.2)],green,arrow=False)
line([(xa,9.2),(73.4,9.2)],green,arrow=False)
line([(50,9.2),(50,7.3)],green)
box(50,4.05,97,6.4,'按当前申请合并为四组嵌套的预测变量\n'+r'$A\subset B\subset C\subset D$',
    green_fill,green,11.0)
fig.savefig(OUT/'F10_feature_logic.pdf')
fig.savefig(OUT/'F10_feature_logic.png',dpi=260)
print('Fonts:',zh,en)
