"""TSFlow: общий источник для редактируемого PPTX и векторного PDF.

Запуск: PYTHONPATH=/tmp/tsflow-slide-deps ../.venv/bin/python build_deck.py
Зависимости: python-pptx, reportlab, svglib, pymupdf, matplotlib, numpy, pandas.
Обучение не затрагивается: читаются только уже сохранённые результаты.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import math
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
from PIL import Image, ImageOps, ImageDraw
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.graphics import renderPDF
from svglib.svglib import svg2rlg
import fitz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = HERE / "assets"
PREVIEWS = HERE / "previews"
ASSETS.mkdir(exist_ok=True)
PREVIEWS.mkdir(exist_ok=True)
W, H = 960, 540
BG = "F5F2EB"
INK = "173139"
MUTED = "65777B"
TEAL = "087E83"
BLUE = "29699C"
ORANGE = "D96E4A"
GOLD = "E9B560"
LIGHT = "E4EDEA"
WHITE = "FFFFFF"
PALE = "EDE5D8"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
pdfmetrics.registerFont(TTFont("ArialDeck", FONT))
pdfmetrics.registerFont(TTFont("ArialDeckBold", BOLD))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "text.color": f"#{INK}", "axes.labelcolor": f"#{MUTED}",
                     "xtick.color": f"#{MUTED}", "ytick.color": f"#{MUTED}",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#CBD4D1", "axes.grid": False,
                     "mathtext.fontset": "cm", "svg.fonttype": "path", "savefig.transparent": True})

SOURCES = {
    "paper": "https://arxiv.org/abs/2410.03024",
    "paper_table": "https://arxiv.org/html/2410.03024v2#S4.T3",
    "code": "https://github.com/marcelkollovieh/TSFlow/tree/ff893176a41a1037f63efae674aab71480eee7d0",
    "fm": "https://arxiv.org/abs/2210.02747",
    "s4": "https://arxiv.org/abs/2111.00396",
}
SNAPSHOT = {"created": datetime.now(ZoneInfo("Europe/Moscow")).strftime("%d.%m.%Y %H:%M МСК"),
            "sources": SOURCES, "histories": {}, "completed_test": []}
for name in ["tsflow", "tsflow_rollout3"]:
    p = ROOT / "runs/comparison/electricity" / name / "history.json"
    SNAPSHOT["histories"][name] = json.loads(p.read_text()) if p.exists() else []
for p in (ROOT / "runs/comparison").glob("*/*/results.json"):
    SNAPSHOT["completed_test"].append({"dataset": p.parent.parent.name, "model": p.parent.name,
                                       "test": json.loads(p.read_text())["test"]})
common = min((len(v) for v in SNAPSHOT["histories"].values()), default=0)
while common and not all((ROOT / f"runs/comparison/electricity/{m}/validation/epoch_{common:03d}/trajectory.npz").exists()
                         for m in SNAPSHOT["histories"]):
    common -= 1
SNAPSHOT["illustration_epoch"] = common
(HERE / "snapshot.json").write_text(json.dumps(SNAPSHOT, ensure_ascii=False, indent=2))


def savefig(fig, name):
    for extension in ["svg", "png"]:
        fig.savefig(ASSETS / f"{name}.{extension}", transparent=True, bbox_inches="tight", pad_inches=.04, dpi=220)
    plt.close(fig)
    return name


def minimal(ax, ticks=True):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DCE3DF", lw=.6, alpha=.5)
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["left", "bottom"]].set_visible(False)


def chart_assets():
    from matplotlib.path import Path as PlotPath
    from matplotlib.patches import PathPatch
    fig,ax=plt.subplots(figsize=(6,.45))
    verts=[(0,1),(0,.5),(.04,.5),(.08,.5),(.42,.5),(.48,.5),(.5,0),(.52,.5),(.58,.5),(.92,.5),(.96,.5),(1,.5),(1,1)]
    codes=[PlotPath.MOVETO]+[PlotPath.CURVE4]*12
    ax.add_patch(PathPatch(PlotPath(verts,codes),fill=False,lw=1.5,color=f"#{INK}"))
    ax.set_xlim(-.01,1.01);ax.set_ylim(-.1,1.1);ax.axis('off')
    savefig(fig,'underbrace')
    rng = np.random.default_rng(42)
    h = np.arange(24)
    y = 1.2 + .6*np.sin((h-3)/4) + .12*np.cos(h*1.1)
    cov = np.exp(-abs(h[:, None]-h[None, :])/3)
    z = rng.multivariate_normal(np.ones(24), cov)
    # Учебные схемы ниже не выдаются за результат обученной сети.
    fig, ax = plt.subplots(figsize=(10, 4))
    for t in np.linspace(0, 1, 25):
        x = (1-t)*z + t*y + .25*np.sin(np.pi*t)*np.sin(h/3)
        ax.plot(h, x, color=plt.get_cmap("Blues")(.25+.7*t), lw=1.2+1.4*t)
    minimal(ax, False)
    savefig(fig, "cover_flow")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    past = np.arange(-60, 0)
    ax.plot(past, 1.2+.6*np.sin((past-3)/4)+.09*np.cos(past), color=f"#{INK}", lw=2)
    draws = np.array([y + rng.multivariate_normal(np.zeros(24), cov)*.35 for _ in range(24)])
    for draw in draws:
        ax.plot(h, draw, color=f"#{TEAL}", alpha=.18, lw=1)
    lo, med, hi = np.quantile(draws, [.1, .5, .9], axis=0)
    ax.fill_between(h, lo, hi, color=f"#{TEAL}", alpha=.1)
    ax.plot(h, med, color=f"#{TEAL}", lw=2.5)
    ax.axvline(-.5, color=f"#{ORANGE}", lw=1, linestyle="--")
    ax.hlines(1.95, 0, 23, color=f"#{ORANGE}", lw=1.5, linestyle="--")
    ax.text(1, 2.03, "доступная мощность C", color=f"#{ORANGE}", fontsize=10)
    ax.set_xlabel("наблюдаемое время ряда")
    minimal(ax)
    savefig(fig, "forecast_distribution")
    for name, curve, color in [("pair_z", z, MUTED), ("pair_x", .6*z+.4*y, BLUE), ("pair_y", y, TEAL)]:
        fig, ax = plt.subplots(figsize=(3.1, 1.8))
        ax.plot(h, curve, color=f"#{color}", lw=2.5)
        ax.set_ylim(min(z.min(), y.min())-.15, max(z.max(), y.max())+.15)
        minimal(ax, False)
        savefig(fig, name)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for idx, t in enumerate([0, .25, .5, .75, 1]):
        line = (1-t)*z + t*y + .25*np.sin(np.pi*t)*np.sin(h/3)
        ax.plot(h, line+idx*2.7, color=plt.get_cmap("Blues")(.3+.65*t), lw=2)
        ax.text(24, idx*2.7+1, f"t = {t:g}", color=f"#{INK}")
    ax.set_xlabel("h: позиция внутри прогнозируемого окна")
    ax.set_ylabel("t: этап генерации", labelpad=10)
    ax.set_yticks([])
    ax.set_xlim(0, 29)
    minimal(ax)
    savefig(fig, "two_times")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for a,b,col,label in [(np.array([-2.,-1]),np.array([2.,1]),TEAL,"t = 0.5"),
                         (np.array([0.,2]),np.array([0.,-1]),ORANGE,"t = 2/3")]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=f"#{col}", lw=2)
        ax.scatter(*a, s=60, color=f"#{col}", marker="o")
        ax.scatter(*b, s=70, color=f"#{col}", marker="s")
        velocity = (b-a)*.22
        ax.annotate("", xy=velocity, xytext=(0,0), arrowprops={"arrowstyle":"->", "color":f"#{col}","lw":3})
        ax.text(a[0]+.12,a[1]+.14,label,color=f"#{col}",fontsize=12)
    ax.scatter(0,0,s=70,color=f"#{INK}",zorder=8)
    ax.text(.12,-.3,"один и тот же x",fontsize=11)
    ax.set_xlim(-2.5,2.5);ax.set_ylim(-1.5,2.6)
    minimal(ax,False);savefig(fig,"crossing")
    d=np.linspace(0,6,48);dist=d[:,None]-d[None,:]
    kernels={"ISO":np.eye(48),"OU":np.exp(-abs(dist)),"SE":np.exp(-dist**2/2),
             "PE":np.exp(-2*np.sin(np.pi*dist/3)**2)}
    for name,k in kernels.items():
        fig,ax=plt.subplots(figsize=(3,1.9))
        for i,col in enumerate([TEAL,BLUE,ORANGE]):
            ax.plot(d,rng.multivariate_normal(np.zeros(48),k+np.eye(48)*1e-6),color=f"#{col}",lw=1.7,alpha=.85)
        ax.set_ylim(-3,3);minimal(ax,False);savefig(fig,f"prior_{name}")
    # SE GP conditioning: same covariance, past observations reduce uncertainty.
    x=np.arange(-24,24);K=np.exp(-(x[:,None]-x[None,:])**2/(2*5**2))
    history=np.sin(x[:24]/5)+.2*np.cos(x[:24]/2)
    A=K[:24,:24]+np.eye(24)*.04
    mu=K[24:,:24]@np.linalg.solve(A,history)
    posterior=K[24:,24:]-K[24:,:24]@np.linalg.solve(A,K[:24,24:])
    fig,ax=plt.subplots(figsize=(8,3))
    ax.plot(x[:24],history,color=f"#{INK}",lw=2.5)
    sd=np.sqrt(np.diag(posterior))
    ax.fill_between(x[24:],mu-1.28*sd,mu+1.28*sd,color=f"#{TEAL}",alpha=.16)
    ax.plot(x[24:],mu,color=f"#{TEAL}",lw=2)
    for i in range(4):
        ax.plot(x[24:],rng.multivariate_normal(mu,posterior+np.eye(24)*1e-6),color=f"#{TEAL}",alpha=.3)
    ax.axvline(-.5,linestyle="--",color=f"#{ORANGE}");minimal(ax)
    savefig(fig,"gp_conditional")
    # Dataset fragments are real observations, not synthetic model outputs.
    names=["electricity","exchange","kddcup","m4","solar","traffic","uber","wiki"]
    for ds in names:
        p=ROOT/f"runs/smoke/main/{ds}_conditional_ou_6432_base/forecasts.npz"
        a=np.load(p);v=a['history'][0]
        fig,ax=plt.subplots(figsize=(2.7,.7));ax.plot(v,color=f"#{TEAL}",lw=1.6);minimal(ax,False)
        savefig(fig,f"data_{ds}")
    # Published values, Table 3. Mean only; no local values are mixed in.
    means={"DeepAR":[.051,.013,.362,.045,.429,.103,.168,.215],
           "TSDiff":[.049,.011,.311,.036,.358,.098,.172,.221],
           "TSFlow OU":[.045,.008,.288,.028,.344,.082,.154,.207]}
    (ASSETS/'paper_results.json').write_text(json.dumps({'source':SOURCES['paper_table'],'metric':'CRPS','datasets':names,'means':means},indent=2))
    fig,axes=plt.subplots(2,4,figsize=(11,4.2))
    for j,(ds,ax) in enumerate(zip(names,axes.flat)):
        vals=[means[k][j] for k in means]
        bars=ax.bar(range(3),vals,color=[f"#{MUTED}",f"#{GOLD}",f"#{TEAL}"],width=.62)
        for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+max(vals)*.045,f"{v:.3f}",ha='center',fontsize=10)
        ax.set_xticks(range(3),['DeepAR','TSDiff','TSFlow'],fontsize=8)
        ax.set_ylim(0,max(vals)*1.3);ax.set_title(ds,fontsize=12,weight='bold');ax.set_yticks([])
        ax.spines[['left','right','top']].set_visible(False)
    fig.tight_layout(pad=1.5);savefig(fig,'paper_results')
    # Actual validation data are frozen at build time.
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.8))
    for method,col,label in [('tsflow',BLUE,'TSFlow'),('tsflow_rollout3',ORANGE,'TSFlow + 3 поправки')]:
        records=SNAPSHOT['histories'][method]
        xs=[r['epoch'] for r in records]
        axes[0].plot(xs,[r['val_CRPS9'] for r in records],color=f'#{col}',lw=2,label=label)
        if records:
            best=min(records,key=lambda r:r['val_CRPS9'])
            axes[0].scatter(best['epoch'],best['val_CRPS9'],marker='*',s=120,color=f'#{col}',zorder=4)
        axes[1].plot(xs,np.cumsum([r['train_seconds'] for r in records])/60,color=f'#{col}',lw=2,label=label)
    axes[0].set(xlabel='Эпоха',ylabel='CRPS9 на validation ↓')
    axes[1].set(xlabel='Эпоха',ylabel='Время train, минуты')
    axes[0].legend(frameon=False,fontsize=10)
    for ax in axes:minimal(ax)
    fig.tight_layout();savefig(fig,'training_curves')
    if SNAPSHOT['completed_test']:
        methods=['tsflow','tsflow_rollout3','seasonal','ets','deepar','dlinear','wavenet','patchtst']
        shown_names=[name for name in names if name!='wiki']
        labels=['TSFlow','TSFlow + 3','Seasonal','ETS','DeepAR','DLinear','WaveNet','PatchTST']
        frame=pd.DataFrame([{**row,**row['test']} for row in SNAPSHOT['completed_test']])
        table=frame.pivot(index='model',columns='dataset',values='CRPS9').reindex(index=methods,columns=shown_names)
        table.rename(index=dict(zip(methods,labels))).to_csv(HERE/'test_table.csv')
        fig,ax=plt.subplots(figsize=(11,4.4))
        cmap=plt.get_cmap('YlGn_r').copy();cmap.set_bad('#E4EDEA')
        ax.imshow(np.ma.masked_invalid(table.rank(axis=0,pct=True).to_numpy()),cmap=cmap,vmin=0,vmax=1,aspect='auto')
        ax.set_xticks(range(len(shown_names)),shown_names,fontsize=10);ax.set_yticks(range(len(methods)),labels,fontsize=10)
        for i in range(len(methods)):
            for j in range(len(shown_names)):
                value=table.iloc[i,j]
                ax.text(j,i,f'{value:.3f}' if np.isfinite(value) else '—',ha='center',va='center',fontsize=10,
                        weight='bold' if value==table.iloc[:,j].min() else 'normal')
        ax.spines[:].set_visible(False);fig.tight_layout();savefig(fig,'own_results')
    if common:
        arrays={m:np.load(ROOT/f'runs/comparison/electricity/{m}/validation/epoch_{common:03d}/trajectory.npz')
                for m in ['tsflow','tsflow_rollout3']}
        assert np.array_equal(arrays['tsflow']['target'],arrays['tsflow_rollout3']['target'])
        np.testing.assert_allclose(arrays['tsflow']['path'][0],arrays['tsflow_rollout3']['path'][0],rtol=1e-5,atol=1e-5)
        fig,axes=plt.subplots(1,2,figsize=(11,3.5),sharey=True)
        for ax,(method,a) in zip(axes,arrays.items()):
            paths=a['path'][:,0,int(a['context_length']):]
            for i,t in enumerate(np.linspace(0,1,len(paths))):ax.plot(paths[i],color=plt.get_cmap('Blues')(.2+.75*t),lw=.8 if i<len(paths)-1 else 2)
            ax.plot(a['target'][0],'k--',lw=2,label='Факт')
            ax.set(title='TSFlow' if method=='tsflow' else 'TSFlow + 3 поправки',xlabel='Шаг прогноза')
            minimal(ax)
        axes[0].legend(frameon=False);fig.tight_layout();savefig(fig,'real_flow')
    # Quantile loss curve.
    fig,ax=plt.subplots(figsize=(4.8,2.8))
    err=np.linspace(-2,2,100)
    for q,col in [(.1,BLUE),(.5,TEAL),(.9,ORANGE)]:
        ax.plot(err,np.maximum(q*err,(q-1)*err),color=f'#{col}',lw=2,label=f'q = {q}')
    ax.set(xlabel='Ошибка e = факт − квантиль',ylabel='Штраф');minimal(ax);ax.legend(frameon=False)
    savefig(fig,'pinball')
    # Mini-batch coupling schematic, same point sets.
    ys=np.array([.15,.35,.65,.85]);perm=[2,0,3,1]
    for name,order in [('random',perm),('ot',list(range(4)))]:
        fig,ax=plt.subplots(figsize=(3.8,2.2))
        for i,j in enumerate(order):ax.plot([0,1],[ys[i],ys[j]],color=f'#{TEAL}',lw=2,alpha=.7)
        ax.scatter(np.zeros(4),ys,s=65,color=f'#{BLUE}',zorder=3)
        ax.scatter(np.ones(4),ys,s=65,color=f'#{ORANGE}',zorder=3)
        ax.set_xlim(-.15,1.15);ax.set_ylim(0,1);minimal(ax,False);savefig(fig,f'coupling_{name}')


class Deck:
    def __init__(self, stem="TSFlow"):
        self.stem=stem
        self.prs=Presentation();self.prs.slide_width=Pt(W);self.prs.slide_height=Pt(H)
        self.pdf=canvas.Canvas(str(HERE/f'{self.stem}.pdf'),pagesize=(W,H))
        self.pdf.setTitle('TSFlow — прогнозирование через flow matching')
        self.pdf.setAuthor('Учебный проект TSFlow')
        self.notes=[];self.bounds=[];self.slide=None;self.dark=False

    def slide_new(self,title,section,notes='',dark=False,source=''):
        if self.slide is not None:self.pdf.showPage()
        self.slide=self.prs.slides.add_slide(self.prs.slide_layouts[6]);self.dark=dark
        color=INK if dark else BG
        self.slide.background.fill.solid();self.slide.background.fill.fore_color.rgb=RGBColor.from_string(color)
        self.pdf.setFillColor(HexColor('#'+color));self.pdf.rect(0,0,W,H,fill=1,stroke=0)
        num=len(self.prs.slides)
        if ' / ' in section and section.split(' / ')[0].isdigit():
            section=f'{num-1:02d} / '+section.split(' / ',1)[1]
        self.text(section.upper(),40,24,780,20,size=10,bold=True,color=GOLD if dark else TEAL)
        self.text(title,40,58,880,82,size=31,bold=True,color=BG if dark else INK)
        self.line(40,505,920,505,color='446068' if dark else 'D1D8D2',width=.6)
        self.text('TSFLOW / '+(source or 'учебный проект'),40,514,850,14,size=8,color='B5C9CB' if dark else MUTED)
        self.text(f'{num:02d}',894,512,30,18,size=10,color=GOLD if dark else TEAL)
        self.slide.notes_slide.notes_text_frame.text=notes
        self.notes.append((num,title,notes))
        return self

    def text(self,text,x,y,w,h,size=18,bold=False,color=None):
        text=text.replace('xₜ','x(t)').replace('σₜ','σ(t)').replace('∼','~')
        color=color or (BG if self.dark else INK)
        font='ArialDeckBold' if bold else 'ArialDeck'
        lines=[]
        for raw in text.split('\n'):
            current=''
            for word in raw.split(' '):
                candidate=(current+' '+word).strip()
                if current and pdfmetrics.stringWidth(candidate,font,size)>w:
                    lines.append(current);current=word
                else:current=candidate
            lines.append(current)
        needed=len(lines)*size*1.18
        if needed>h+3:self.bounds.append({'slide':len(self.prs.slides),'text':text[:70],'needed':round(needed,1),'height':h})
        tf=self.slide.shapes.add_textbox(Pt(x),Pt(y),Pt(w),Pt(max(h,needed))).text_frame
        tf.clear();tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.word_wrap=False
        for i,line in enumerate(lines):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line
            p.font.name='Arial';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(color)
            p.line_spacing=Pt(size*1.18);p.space_after=Pt(0);p.space_before=Pt(0)
            self.pdf.setFont(font,size);self.pdf.setFillColor(HexColor('#'+color))
            self.pdf.drawString(x,H-y-size*.9-i*size*1.18,line)

    def rect(self,x,y,w,h,fill=WHITE,line=None,radius=8):
        sh=self.slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,Pt(x),Pt(y),Pt(w),Pt(h))
        if radius:sh.adjustments[0]=min(.15,radius/min(w,h))
        sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(fill)
        if line:sh.line.color.rgb=RGBColor.from_string(line);sh.line.width=Pt(.8)
        else:sh.line.fill.background()
        self.pdf.setFillColor(HexColor('#'+fill));self.pdf.setStrokeColor(HexColor('#'+(line or fill)))
        self.pdf.roundRect(x,H-y-h,w,h,radius,fill=1,stroke=bool(line))

    def line(self,x1,y1,x2,y2,color=TEAL,width=1.7):
        sh=self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Pt(x1),Pt(y1),Pt(x2),Pt(y2))
        sh.line.color.rgb=RGBColor.from_string(color);sh.line.width=Pt(width)
        self.pdf.setStrokeColor(HexColor('#'+color));self.pdf.setLineWidth(width)
        self.pdf.line(x1,H-y1,x2,H-y2)

    def arrow(self,x1,y1,x2,y2,color=TEAL):
        self.line(x1,y1,x2,y2,color,2)
        angle=math.atan2(y2-y1,x2-x1)
        for turn in [-.48,.48]:
            self.line(x2,y2,x2-9*math.cos(angle+turn),y2-9*math.sin(angle+turn),color,2)

    def image(self,name,x,y,w,h):
        svg=ASSETS/f'{name}.svg';png=ASSETS/f'{name}.png'
        with Image.open(png) as im:iw,ih=im.size
        scale=min(w/iw,h/ih);ww,hh=iw*scale,ih*scale;xx=x+(w-ww)/2;yy=y+(h-hh)/2
        self.slide.shapes.add_picture(str(png),Pt(xx),Pt(yy),width=Pt(ww),height=Pt(hh))
        drawing=svg2rlg(str(svg));ratio=min(ww/drawing.width,hh/drawing.height)
        drawing.scale(ratio,ratio)
        renderPDF.draw(drawing,self.pdf,xx,H-yy-hh)

    def equation(self,expr,x,y,w,h,color=None):
        color=color or (BG if self.dark else INK)
        key='eq_'+str(len(list(ASSETS.glob('eq_*.svg')))).zfill(3)
        for ext in ['svg','png']:
            mathtext.math_to_image('$'+expr+'$',str(ASSETS/f'{key}.{ext}'),
                                   prop=FontProperties(size=36),dpi=250,format=ext,color='#'+color)
        self.image(key,x,y,w,h)

    def chip(self,text,x,y,w,color=TEAL):
        self.rect(x,y,w,28,fill=color,radius=5)
        self.text(text,x+10,y+6,w-20,20,size=11,bold=True,color=WHITE)

    def card(self,title,subtitle,x,y,w,h=106,accent=TEAL):
        self.rect(x,y,w,h,fill=WHITE)
        self.rect(x,y,4,h,fill=accent,radius=0)
        self.text(title,x+18,y+14,w-32,32,size=21,bold=True)
        self.text(subtitle,x+18,y+51,w-32,h-56,size=15,color=MUTED)

    def save(self):
        self.pdf.save();self.prs.save(HERE/f'{self.stem}.pptx')
        (HERE/('speaker_notes.md' if self.stem=='TSFlow' else 'appendix_notes.md')).write_text('\n\n'.join(f'## {n:02d}. {title or "TSFlow"}\n\n{note}' for n,title,note in self.notes))
        (HERE/f'{self.stem}_layout_check.json').write_text(json.dumps(self.bounds,ensure_ascii=False,indent=2))


def slides(d, selected):
    done=len(SNAPSHOT["completed_test"])
    if 1 in selected:
        d.slide_new('', 'ICLR 2025 / разбор статьи и эксперимент',
            'Статья Kollovieh и соавторов: '+SOURCES['paper']+'. Flow matching и S4 существовали до TSFlow. '
            'Здесь разбираются GP priors, условный прогноз и собственный эксперимент с поправками. '
            'Начальное распределение GP переносится в распределение возможных будущих траекторий при данной истории. '
            'Для переноса обучаем поле скоростей. Кривые на обложке — схема, не результаты обучения.', dark=True, source='[1] Kollovieh et al., ICLR 2025')
        d.text('TSFlow',40,92,650,95,size=76,bold=True,color=BG)
        d.text('Прогнозирование\nчерез поле скоростей',43,189,720,95,size=33,color=BG)
        d.rect(408,270,512,203,fill=BG)
        d.image('cover_flow',420,276,487,190)
        d.chip('GAUSSIAN PROCESS → FLOW',43,321,312,TEAL)
        d.text('Flow Matching with Gaussian Process Priors\nfor Probabilistic Time Series Forecasting',43,378,350,50,size=14,color='C5D6D5')
        d.text('Marcel Kollovieh · Marten Lienen · David Lüdke\nLeo Schwinn · Stephan Günnemann',43,444,350,38,size=11,color='A9C0C2')

    if 2 in selected:
        d.slide_new('Из одного распределения — в другое', '01 / идея',
            'При фиксированной истории c начинаем с распределения случайных траекторий. '
            'Обучаем поле скоростей: каждая траектория движется по нему, а всё начальное распределение '
            'преобразуется в распределение сценариев будущего. В TSFlow старт задаёт гауссовский процесс. '
            'Сценарии нужны, например, чтобы оценить вероятность превышения доступной мощности '
            'и выбрать запас. Это распределение возможных продолжений, а не один правильный ответ.',
            source='[1] TSFlow · [3] Flow Matching')
        d.equation(r'z\sim p_0(\cdot\mid c)',55,226,270,62,color=INK)
        d.equation(r'\frac{dx}{dt}=v_\theta(x,t,c)',345,164,270,68,color=TEAL)
        d.arrow(350,255,610,255,color=TEAL)
        d.equation(r'y\sim p_\theta(\cdot\mid c)',635,226,270,62,color=INK)
        d.image('underbrace',70,299,240,20)
        d.image('underbrace',650,299,240,20)
        d.text('начальные траектории',65,334,285,30,size=21,color=MUTED)
        d.text('сценарии будущего',660,334,260,30,size=21,color=TEAL)
        d.rect(40,405,880,73,fill=LIGHT)
        d.equation(r'c',62,426,25,26,color=TEAL)
        d.text('— наблюдаемая история',93,426,330,28,size=18)
        d.text('Учим поле скоростей, которое переносит распределение.',440,420,460,48,size=18,bold=True,color=TEAL)

    if 3 in selected:
        d.slide_new('Как получить разные продолжения одной истории?', '02 / идея flow matching',
            'Нужно научиться получать выборки из условного распределения целого будущего окна. '
            'Flow matching обучает поле скоростей, которое переносит начальное распределение в распределение данных. '
            'Случайность задаётся начальной траекторией z. При фиксированной истории и весах разные z дают разные '
            'продолжения. Одна генерация — один сценарий, а не всё распределение. '
            'В TSFlow начальные траектории берутся из гауссовского процесса. '
            'На следующем слайде разделяются время ряда и время этого преобразования.',source='[1] TSFlow · [3] Flow Matching')
        d.card('Случайная заготовка','z из гауссовского процесса',40,162,265,112)
        d.card('Поле скоростей','Малые шаги с учётом истории',347,162,270,112)
        d.card('Возможное будущее','Один сценарий длины H',660,162,260,112)
        d.arrow(310,218,338,218);d.arrow(622,218,651,218)
        d.equation(r'z\sim p_0(\cdot\mid c)\quad\longrightarrow\quad y\sim p_\theta(\cdot\mid c)',85,314,790,72)
        d.text('Flow matching учит, куда двигать текущую траекторию.',65,416,830,36,size=24,bold=True,color=TEAL)
        d.text('Повторяем с разными заготовками — получаем набор сценариев.',65,466,830,28,size=18,color=MUTED)

    if 4 in selected:
        d.slide_new('Два времени в одной задаче', '03 / обозначения',
            'h — позиция в ряду: час или день. t от 0 до 1 — искусственное время превращения заготовки в сценарий. '
            'При H=24 сеть выдаёт 24 компоненты скорости для будущего, а не разности соседних часов. '
            'На рисунке показаны этапы синтетической схемы преобразования; вертикальное смещение служит только для разнесения линий.')
        d.image('two_times',35,153,505,310)
        d.rect(570,152,350,310,fill=WHITE)
        d.text('h — время ряда',590,175,310,32,size=22,bold=True)
        d.equation(r'h=1,\ldots,H',610,218,270,42)
        d.text('t — время генерации',590,288,310,32,size=22,bold=True,color=TEAL)
        d.equation(r'\frac{d x_h(t)}{dt}=v_{\theta,h}(x(t),t,c)',588,340,310,62)
        d.text('Все H координат меняются вместе.',590,423,310,27,size=15,color=MUTED)

    if 5 in selected:
        d.slide_new('Учебная пара: заготовка → настоящий ряд', '04 / flow matching',
            'Упрощённая запись для будущего без малого шума. При обучении известны y и z. '
            'Мы случайно выбираем t и строим смесь. Таргет y−z — производная смеси по времени генерации. '
            'Это не y[h+1]−y[h]. В настоящем коде обрабатывается конкатенация истории и будущего; подробность в резервном слайде.')
        for x,name,title,col in [(40,'pair_z','z: заготовка',MUTED),(350,'pair_x','xₜ: смесь',BLUE),(660,'pair_y','y: данные',TEAL)]:
            d.rect(x,153,260,218,fill=WHITE)
            d.text(title,x+18,170,230,30,size=21,bold=True,color=col)
            d.image(name,x+12,214,236,132)
        d.arrow(310,270,340,270);d.arrow(620,270,650,270)
        d.equation(r'x_t=(1-t)z+ty\qquad\frac{d x_t}{dt}=y-z',110,400,740,58)
        d.text('t — время генерации; все точки будущего меняются вместе.',100,470,800,24,size=16,color=MUTED)

    if 6 in selected:
        d.slide_new('Зачем сети передавать t', '05 / поле скоростей',
            'Для фиксированной пары таргет постоянен, но пары меняются. Одно и то же положение x может возникнуть '
            'в разных парах и в разное t. На 2D-схеме два прямых пути пересекаются; их скорости различны. '
            'Регрессия учит условное среднее скоростей всех подходящих пар, поэтому оптимальное поле зависит от x, t и c. '
            'Сеть не получает z и y по отдельности.')
        d.image('crossing',40,151,470,311)
        d.text('На входе',552,165,330,31,size=22,bold=True)
        d.equation(r'(x_t,\ t,\ c)',590,217,270,48)
        d.text('Усредняем скорости\nсовместимых пар',552,293,340,65,size=23,bold=True,color=TEAL)
        d.equation(r'v^{*}(x,t,c)=\mathbb{E}[y-z\mid x_t=x,t,c]',520,385,400,66)

    if 7 in selected:
        d.slide_new('Обычное обучение: один случайный t', '06 / один батч',
            'Из train выбираются история c и настоящее продолжение y. Условный GP даёт z; t выбирается независимо '
            'равномерно на [0,1]. После формирования смеси сеть один раз предсказывает скорость. MSE сравнивается '
            'с вычислимым таргетом, затем backward и AdamW. Обычный flow matching не требует интегрировать ODE '
            'на каждом тренировочном примере. Это качественно отличается от многократной генерации при инференсе.')
        boxes=[('Данные','c, y',40),('Заготовка','z ∼ GP(· | c)',270),('Смешивание','t ∼ U[0, 1]',500),('Сеть','vθ(xₜ, t, c)',730)]
        for title,sub,x in boxes:d.card(title,sub,x,170,190,126)
        for x in [240,470,700]:d.arrow(x,233,x+20,233)
        d.equation(r'\mathcal{L}_{\mathrm{FM}}=\mathbb{E}_{c,y,z,t}\left[\|v_\theta(x_t,t,c)-(y-z)\|_2^2\right]',62,339,836,73)
        d.text('MSE → backward → обновление весов',260,444,600,29,size=22,bold=True,color=TEAL)

    if 8 in selected:
        d.slide_new('Генерация: снова вычислить скорость', '07 / инференс',
            'На инференсе настоящее будущее неизвестно. Берём z из условного GP и решаем ODE методом Эйлера. '
            'После каждого малого сдвига сеть видит новый x и новый t, поэтому направление меняется. '
            'Все шаги используют одни веса. В нашем эксперименте 32 шага и 100 сценариев; модель выбирается по validation. '
            'Иллюстрация слева схематическая, реальные траектории будут ниже.')
        d.equation(r'x_{k+1}=x_k+\Delta t\,v_\theta(x_k,t_k,c),\qquad\Delta t=\frac{1}{N}',70,145,820,65)
        d.image('cover_flow',40,245,575,205)
        d.text('32',663,247,205,80,size=64,bold=True,color=TEAL)
        d.text('шага Эйлера',665,324,235,30,size=21)
        d.text('Новый z → новый сценарий\nТе же веса сети',665,388,235,70,size=17,color=MUTED)

    if 9 in selected:
        d.slide_new('Заготовка тоже имеет временную структуру', '08 / вклад TSFlow',
            'Основная идея TSFlow — начинать с информированного GP prior вместо независимого шума. '
            'GP позволяет задавать корреляции между позициями. Здесь показаны четыре семейства ядер с условными '
            'параметрами и единичной дисперсией. r обозначает расстояние между временными позициями. '
            'SE даёт гладкие траектории, OU — коррелированные, PE — периодические. Это авторские иллюстрации семейств, '
            'а не численные результаты TSFlow. Источник метода: '+SOURCES['paper'],source='[1] §3 · схемы GP-ядер')
        titles=[('ISO','независимость',r'k(h,h\prime)=\delta_{hh\prime}'),
                ('OU','корреляция',r'k(r)=e^{-|r|/\ell}'),('SE','гладкость',r'k(r)=e^{-r^2/(2\ell^2)}'),
                ('PE','периодичность',r'k(r)=e^{-2\sin^2(\pi r/p)/\ell^2}')]
        for i,(name,meaning,eq) in enumerate(titles):
            x=40+i*225;d.rect(x,154,205,307,fill=WHITE)
            d.text(name,x+17,170,175,35,size=27,bold=True,color=TEAL)
            d.text(meaning,x+17,213,175,27,size=15,color=MUTED)
            d.image('prior_'+name,x+8,254,189,120)
            d.equation(eq,x+9,395,187,45)

    if 10 in selected:
        d.slide_new('История задаёт распределение старта', '09 / условный GP',
            'Стандартная GP-регрессия. p — наблюдаемое прошлое, f — будущее. Матрицы ковариаций связывают позиции. '
            'История определяет среднее и ковариацию будущей заготовки, затем сеть преобразует её в прогноз. '
            'На рисунке синтетический пример SE GP, не прогноз обученного TSFlow. В запущенном сравнении используется OU. '
            'В вычислении обратной матрицы на практике нужен устойчивый solve и диагональная регуляризация.',dark=True,source='[1] §3.2 · стандартное условное Gaussian-распределение')
        d.equation(r'z_f\mid c\sim\mathcal{N}(\mu_{f\mid p},\Sigma_{f\mid p})',130,148,700,52)
        d.equation(r'\mu_{f\mid p}=\mu_f+K_{fp}K_{pp}^{-1}(c-\mu_p)',70,223,820,44)
        d.equation(r'\Sigma_{f\mid p}=K_{ff}-K_{fp}K_{pp}^{-1}K_{pf}',70,284,820,44)
        d.rect(175,350,610,137,fill=BG)
        d.image('gp_conditional',188,355,584,126)

    if 11 in selected:
        d.slide_new('В статье — два способа условливания', '10 / варианты модели',
            'Conditional TSFlow получает историю в условиях сети и начинает с условного GP prior. Unconditional '
            'модель сначала учится генерировать целые окна; для прогноза история включается через conditional prior '
            'sampling и guidance. В коде безусловной ветки используется OT-сопоставление мини-батчей. '
            'Новый эксперимент сравнивает только две conditional OU-модели. Это отделяет эффект поправок '
            'от изменений самого режима. Flow matching не изобретён авторами TSFlow; см. Lipman et al. [3].',source='[1] §3 · [2] авторский код')
        for x,title,col in [(40,'Conditional',TEAL),(500,'Unconditional',BLUE)]:
            d.rect(x,155,420,293,fill=WHITE);d.text(title,x+22,174,370,38,size=27,bold=True,color=col)
        d.card('История → GP prior','z уже обусловлен прошлым',62,231,376,83)
        d.arrow(250,322,250,342)
        d.text('vθ(xₜ, t, c)',153,361,240,40,size=29,bold=True,color=TEAL)
        d.card('Генерация целых окон','Обучение без истории как условия',522,231,376,83,BLUE)
        d.arrow(710,322,710,342,BLUE)
        d.text('Prior sampling + guidance',532,361,350,36,size=22,bold=True,color=BLUE)
        d.chip('НАШЕ СРАВНЕНИЕ: CONDITIONAL OU',40,463,420,TEAL)

    if 12 in selected:
        d.slide_new('Сеть выдаёт скорость в каждой позиции', '11 / архитектура',
            'Схема взята из реально используемого авторского BackboneModel. Вход — B × (L+H) × 1. '
            'Linear 1→64 и ReLU, затем три S4 residual-блока. В каждом есть embedding t, LayerNorm, '
            'двунаправленная S4 с d_state=128, условные признаки, tanh·sigmoid gating, residual и skip-проекции. '
            'Skip-выходы суммируются; Linear 64→64→1 даёт поле скоростей. Для нового сравнения L=240, лаги отключены. '
            'Двунаправленность читает текущую заготовку будущего, не истинное test-будущее.',source='[2] tsflow/arch/backbones.py')
        d.chip('t → sin/cos embedding → MLP',304,143,356,BLUE)
        for x in [365,500,635]:d.arrow(x,176,x,211,BLUE)
        specs=[(40,117,'xₜ','L + H'),(190,105,'Linear','1 → 64'),(330,105,'S4','64'),(465,105,'S4','64'),(600,105,'S4','64'),(760,160,'Linear','64 → 64 → 1')]
        for x,w,title,sub in specs:
            d.rect(x,220,w,100,fill=WHITE);d.text(title,x+14,238,w-20,34,size=23,bold=True)
            d.text(sub,x+14,282,w-20,26,size=15,color=MUTED)
        for a,b in [(157,184),(295,324),(435,459),(570,594),(705,754)]:d.arrow(a,270,b,270)
        for x in [382,517,652]:d.line(x,322,x,350,color=ORANGE)
        d.line(382,350,840,350,color=ORANGE);d.arrow(840,350,840,323,ORANGE)
        d.text('сумма skip-выходов',467,365,360,29,size=17,color=ORANGE)
        d.text('3 блока · 64 канала · состояние S4: 128',40,425,700,34,size=25,bold=True,color=TEAL)
        d.text('Условие c: история, GP-среднее и маска наблюдений',40,469,800,24,size=16,color=MUTED)

    if 13 in selected:
        d.slide_new('Три шага своей сети → четыре слагаемых loss', '07 / моя поправка',
            'В моём варианте после обычной обучающей смеси выполняются три шага текущей сети. '
            'После каждого шага строится новая обучающая пара; градиенты через перемещение отсоединены. '
            'Настоящее будущее y известно на train. От текущего x_t до него осталось смещение y−x_t '
            'и время генерации 1−t. Отношение задаёт скорость прямого пути, который приходит в y ровно к t=1. '
            'Это выбранный дополнительный таргет, а не утверждение, что он равен истинному полю во всех точках. '
            'На исходной линейной смеси y−x_t=(1−t)(y−z), поэтому отношение совпадает с обычным таргетом y−z. '
            'После шагов сети траектория может отклониться от этой прямой. Без деления y−x_t — смещение, '
            'не скорость: за остаток времени при такой постоянной скорости до y не дойти. '
            'Шаг Эйлера использует эту скорость с множителем dt. До t=1 таргет не вычисляем; '
            'в реализации t0≤.5 и сумма трёх шагов равна .4, поэтому t≤.9. '
            'Обычная потеря считается на отдельной смеси с t из [0,1]; старт rollout имеет своё t0 из [0,.5]. '
            'Вместе усредняются четыре loss. Вычислительная стоимость выше.')
        for j,x in enumerate([45,280,515,750]):
            d.rect(x,153,165,86,fill=WHITE)
            d.equation(r'x^{('+str(j)+r')}',x+37,169,90,47)
            if j<3:
                d.arrow(x+173,196,x+223,196,color=ORANGE)
                d.text('шаг '+str(j+1),x+174,158,58,22,size=12,color=ORANGE)
            if j:
                d.arrow(x+82,245,x+82,267,color=MUTED)
            else:
                d.text('FM: отдельная смесь',x,249,175,20,size=12,color=MUTED)
            label=r'\mathcal{L}_{\mathrm{FM}}' if j==0 else r'\mathcal{L}_{'+str(j)+'}'
            d.equation(label,x+35,275,95,37,color=TEAL)
        d.text('После каждого шага — новый таргет; градиенты через шаги отсоединены.',45,324,875,27,size=17,color=MUTED)
        d.equation(r'u_j=\frac{y-x^{(j)}}{1-t_j}',55,376,275,66,color=TEAL)
        d.text('остаток пути / остаток времени',45,451,325,24,size=15,color=MUTED)
        d.rect(385,363,535,119,fill=LIGHT)
        d.equation(r'\mathcal{L}=\frac{\mathcal{L}_{\mathrm{FM}}+\mathcal{L}_1+\mathcal{L}_2+\mathcal{L}_3}{4}',405,377,495,61)
        d.equation(r'\mathcal{L}_j=\|v_\theta(x^{(j)},t_j,c)-u_j\|_2^2',415,445,475,25,color=TEAL)

    if 14 in selected:
        d.slide_new('Параметры нашего эксперимента', '08 / настройки запуска',
            'Параметры взяты из configs/comparison. Фиксированная предыстория L=240, горизонт H=24,30 или48 '
            'в зависимости от датасета; общее окно TSFlow имеет L+H точек. Батч — 16 окон, '
            '64 батча на эпоху, то есть 1024 выборки окон на эпоху; это не полный проход по датасету. '
            'До50 эпох, минимум10, patience8, min_delta1e-4. AdamW с lr1e-3 и weight_decay0, '
            'clip norm .5, EMA .9999. Валидация каждую эпоху: до128 фиксированных окон и16 сценариев. '
            'Итоговый test: все допустимые окна,100 сценариев,32 шага Эйлера, eval batch2. '
            'Один seed6432. Эти параметры относятся к учебному эксперименту, а не бюджету авторов статьи. '
            'Бейзлайны используют тот же лимит истории; у WaveNet эффективная история128, уDeepAR239+lag1.',
            source='configs/comparison · Conditional TSFlow OU')
        d.rect(40,143,610,64,fill=TEAL)
        d.text('История: L = 240 точек',61,162,560,31,size=24,bold=True,color=WHITE)
        d.rect(660,143,260,64,fill=BLUE)
        d.text('H = 24 / 30 / 48',680,162,225,31,size=22,bold=True,color=WHITE)
        entries=[('16','окон в батче'),('64','батча на эпоху'),('≤ 50','эпох обучения'),
                 ('0.001','learning rate · AdamW'),('32','шага Эйлера'),('100','сценариев на test-окно')]
        for i,(value,label) in enumerate(entries):
            x=40+(i%3)*300;y=225+(i//3)*117
            d.rect(x,y,280,102,fill=WHITE)
            d.text(value,x+17,y+10,245,49,size=37,bold=True,color=TEAL if i<3 else BLUE)
            d.text(label,x+17,y+66,250,25,size=16,color=MUTED)
        d.text('Early stopping: минимум 10 эпох · patience 8   |   EMA 0.9999 · clip 0.5',45,464,880,25,size=16,color=MUTED)

    if 15 in selected:
        d.slide_new('Восемь датасетов, три горизонта', '14 / данные',
            'Числа test-окон взяты из data_audit нового эксперимента. Ряды слишком короткие для общего '
            'контекста исключаются одинаково у всех методов. Спарклайны — сохранённые реальные фрагменты '
            'истории, а не прогнозы модели. Одинаковые 240 точек соответствуют разной календарной длительности '
            'у hourly и daily данных. Exchange использует рабочие дни. Внутри каждого датасета обе версии '
            'TSFlow получают одинаковые окна и один seed.')
        audits=json.loads((ROOT/'results/comparison/data_audit.json').read_text())
        for i,(name,label,freq) in enumerate([('electricity','Electricity','часы'),('exchange','Exchange','раб. дни'),('kddcup','KDDCup','часы'),('m4','M4 Hourly','часы'),('solar','Solar','часы'),('traffic','Traffic','часы'),('uber','UberTLC','часы'),('wiki','Wiki2000','дни')]):
            x=40+(i%4)*225;y=148+(i//4)*174
            d.rect(x,y,205,157,fill=WHITE)
            d.text(label,x+14,y+13,180,30,size=21,bold=True)
            d.image('data_'+name,x+12,y+50,181,48)
            info=audits[name]
            d.text(f"H = {info['horizon']} · {freq}",x+14,y+105,180,23,size=14,color=TEAL)
            d.text(f"{info['test_windows']:,}".replace(',',' ')+' test-окон',x+14,y+130,180,20,size=12,color=MUTED)

    if 16 in selected:
        d.slide_new('Бейзлайны: сезонность и линейная динамика', '15 / статистические методы',
            'Seasonal naive повторяет последнюю сезонную форму. AutoARIMA подбирает авторегрессионную модель '
            'с разностями и скользящим средним. AutoETS подбирает компоненты экспоненциального сглаживания. '
            'Формулы иллюстрируют простые частные случаи; автоматические модели могут быть сложнее. '
            'Все три метода получают не более 240 прошлых значений перед test-окном. Реализации — '
            'GluonTS и StatsForecast; они не являются точными конфигами бейзлайнов авторов статьи.')
        for x,title,sub in [(40,'Seasonal naive','Повторить сезон'),(340,'AutoARIMA','Лаги + разности + ошибки'),(640,'AutoETS','Уровень, тренд, сезонность')]:
            d.rect(x,163,280,289,fill=WHITE);d.text(title,x+20,185,245,35,size=24,bold=True,color=TEAL)
            d.text(sub,x+20,233,245,55,size=17,color=MUTED)
        d.equation(r'\hat y_h=y_{h-m}',65,322,230,57)
        d.equation(r'\phi(B)(1-B)^d y_h=\theta(B)\varepsilon_h',355,322,250,57)
        d.equation(r'\ell_h=\alpha y_h+(1-\alpha)\ell_{h-1}',655,322,250,57)
        d.text('Общее ограничение истории: ≤ 240 наблюдений',100,469,800,26,size=20,bold=True)

    if 17 in selected:
        d.slide_new('Бейзлайны: пять нейросетевых архитектур', '16 / нейросети',
            'Указаны настройки библиотечных моделей нашего нового эксперимента, а не универсальные определения '
            'этих архитектур. DeepAR — два LSTM hidden=40, Student-t; DLinear — MA25 и линейные ветки; '
            'TFT — LSTM, variable selection, gating и attention 4 heads с hidden32; WaveNet — gated causal '
            'dilated convolutions, residual24, skip32, d=7, receptive field128; PatchTST — patch16, stride8, '
            'два encoder-блока, hidden32, heads4. DeepAR context239+lag1=240, остальные имеют context240, '
            'кроме WaveNet с RF128. Бюджет доступа к истории общий, архитектуры не обязаны использовать все точки.')
        specs=[('DeepAR','2 × LSTM, hidden 40\nВыход: Student-t'),('DLinear','MA(25) + линейные ветки\nТренд и остаток'),
               ('TFT','LSTM + attention, 4 головы\nВыход: 9 квантилей'),('WaveNet','Каузальные свёртки\nДилатации; RF = 128'),
               ('PatchTST','Патч 16 → 2 encoder-блока\nd_model = 32, 4 головы'),('История ≤ 240','DeepAR: 239 + lag 1\nWaveNet использует 128')]
        for i,(title,sub) in enumerate(specs):
            d.card(title,sub,40+(i%3)*300,155+(i//3)*164,280,144,BLUE if i<5 else ORANGE)

    if 18 in selected:
        d.slide_new('Как устроено наше обучение', '17 / параметры запуска',
            'Новый профиль comparison — не smoke и не полный авторский бюджет. До 50 эпох, по 64 батча из 16 '
            'примеров. AdamW lr=1e-3, weight_decay=0, clip norm0.5, EMA beta0.9999. Minimum10 epochs и patience8 '
            'validation-checks. TSFlow выбирается по CRPS9 на до128 окнах с 16 сценариями, библиотечные бейзлайны '
            'по своему val loss. На test100 сценариев; интегратор32Eulersteps. В статье budget400/1000epochs '
            'и128batches64, поэтому наши числа нельзя называть точной репликацией табл.3. Все config/checkpoints сохраняются.')
        for x,y,value,label in [(40,160,'50','эпох максимум'),(275,160,'64','батча на эпоху'),(40,307,'16','примеров в батче'),(275,307,'32','шага генерации')]:
            d.rect(x,y,215,129,fill=WHITE);d.text(value,x+18,y+12,180,65,size=52,bold=True,color=TEAL)
            d.text(label,x+18,y+87,185,27,size=16,color=MUTED)
        d.text('AdamW',550,171,340,38,size=29,bold=True)
        d.equation(r'\eta=10^{-3}\quad\lambda_{\mathrm{wd}}=0',540,224,360,47)
        d.text('Clip norm: 0.5\nEMA: 0.9999',550,294,340,65,size=23)
        d.text('Ранняя остановка\nминимум 10 эпох · patience 8',550,390,350,62,size=18,color=MUTED)

    if 19 in selected:
        d.slide_new('Оцениваем распределение, а не одну линию', '18 / метрика',
            'CRPS9 — средняя нормированная quantile loss по квантилям .1,.2,...,.9. В формуле сумма по i '
            'проходит по наблюдаемым точкам всех test-окон. Нормировочный знаменатель — сумма абсолютных '
            'наблюдаемых значений, не среднее нормированных ошибок отдельных картинок. Это реализация '
            'mean_wQuantileLoss GluonTS, приближение CRPS. Дополнительно сохраняются ND и NRMSE. '
            'График pinball показывает асимметричный штраф: разным квантилям отвечают разные направления ошибок.')
        d.equation(r'\mathrm{CRPS}_9=\frac{1}{9}\sum_{q\in\{0.1,\ldots,0.9\}}\frac{2\sum_i\rho_q(y_i-\hat y_i^{(q)})}{\sum_i|y_i|}',50,145,860,74)
        d.equation(r'\rho_q(e)=\max(qe,(q-1)e)',55,261,405,56)
        d.text('100',75,343,280,75,size=60,bold=True,color=TEAL)
        d.text('сценариев на test-окно',75,421,370,33,size=20)
        d.image('pinball',495,249,420,222)

    if 20 in selected:
        d.slide_new('Опубликованное сравнение на восьми датасетах', '19 / результаты статьи',
            'Источник: '+SOURCES['paper_table']+'. Показаны средние из таблицы3 для трёх выбранных моделей '
            'на всех восьми датасетах. Чем ниже, тем лучше. Показаны не все бейзлайны статьи, поэтому по этому '
            'слайду нельзя делать вывод о глобальном первом месте среди всех методов. Это не наши числа. '
            'Разброс по seed опущен на графике для читаемости, он есть в оригинальной таблице. '
            'TSFlowOU конкурентоспособен, но важен подбор prior и ограничения конкретного набора данных.',source='[1] таблица 3 · средние CRPS · опубликованные числа')
        d.image('paper_results',40,143,880,308)
        d.text('DeepAR',90,468,210,24,size=17,bold=True,color=MUTED)
        d.text('TSDiff',370,468,210,24,size=17,bold=True,color='A9782F')
        d.text('TSFlow Conditional OU',620,468,300,24,size=17,bold=True,color=TEAL)

    if 21 in selected:
        d.slide_new('Наши первые кривые обучения', '20 / текущий эксперимент',
            'Это реальные логи нового сравнения на Electricity, зафиксированные на момент сборки. '
            'Слева CRPS9 на общей validation-выборке, справа накопленное время именно train-части эпох. '
            'Validation, построение картинок и final test в это время не входят. Кривые пока не являются '
            'результатом сравнения на test. Также нельзя по одному seed и одному датасету заключать, что '
            'поправки устойчиво улучшают прогноз. Snapshot: '+SNAPSHOT['created']+'.')
        d.chip('ELECTRICITY · VALIDATION',40,141,314,BLUE)
        d.image('training_curves',40,191,880,260)
        d.text('Звёздочками отмечены лучшие validation-эпохи. Test оценивается отдельно.',50,465,865,26,size=17,color=MUTED)

    if 22 in selected:
        d.slide_new('Один пример: как меняется сценарий', '21 / реальные validation-траектории',
            f'Две обученные модели на одной validation-ситуации Electricity: ряд ID0, первое окно, эпоха {common}. '
            'Синие оттенки обозначают t от0до1. Пунктир — настоящий future target, использованный только для '
            'отображения. Одинаковы история, target и начальная GP-заготовка; это проверяется при сборке. '
            'Масштаб y общий. Это один случайный сценарий, а не медиана распределения, поэтому близость одной '
            'линии к факту не заменяет общую CRPS9. Остальные три панели в исходных артефактах могут относиться к другим рядам.')
        d.chip(f'РЯД ID 0 · H = 24 · ЭПОХА {common}',40,141,380,BLUE)
        if common:d.image('real_flow',40,187,880,255)
        d.text('Одинаковые история, окно и начальная заготовка',50,460,650,29,size=18,color=MUTED)
        for i in range(18):
            rgb=matplotlib.colors.to_hex(plt.get_cmap('Blues')(.2+.75*i/17)).lstrip('#').upper()
            d.rect(720+i*10,462,10,12,fill=rgb,radius=0)
        d.text('t = 0',716,479,90,16,size=10,color=MUTED);d.text('t = 1',871,479,50,16,size=10,color=MUTED)

        done=sum(row['dataset']!='wiki' and row['model'] not in ['arima','tft'] for row in SNAPSHOT['completed_test'])
    if 23 in selected:
        d.slide_new('Итоговый test: отдельный этап', '22 / проверка гипотезы',
            'Финальные результаты появляются только после выбора лучшей validation-эпохи. Test не влияет '
            'на обучение. По каждому датасету строится агрегированное сравнение с восемью бейзлайнами и '
            'два прогноза на одном test-окне. На слайде CRPS9 для семи датасетов; Wiki, TFT и AutoARIMA исключены из показа. На момент этой версии готовы '
            f'{done}/56 показанных задач. Старые smoke-результаты не подставляются. Пересборка презентации заново '
            'считывает snapshot результатов. Основной вопрос — улучшает ли rollout качество при учёте дополнительного времени.')
        if done:
            d.image('own_results',40,143,880,288)
            d.text(f'CRPS9 ↓: ошибка девяти квантилей · готово {done} / 56',50,449,865,30,size=18,color=MUTED)
            d.text(SNAPSHOT['created'],50,480,500,18,size=11,color=MUTED)
        else:
            d.equation(r'\Delta\mathrm{CRPS}_9=\mathrm{CRPS}_9^{\mathrm{rollout}}-\mathrm{CRPS}_9^{\mathrm{base}}',65,145,830,55)
            for x,title,sub in [(40,'Лучшие веса','Выбор только по validation'),(340,'Весь test','100 сценариев на окно'),(640,'Сравнение','8 бейзлайнов + 2 TSFlow')]:
                d.card(title,sub,x,244,280,120)
            d.arrow(323,302,334,302);d.arrow(623,302,634,302)
            d.rect(40,398,880,80,fill=LIGHT)
            d.text(f'Готово {done} / 56',62,417,270,45,size=30,bold=True,color=TEAL)
            d.text('Срез на '+SNAPSHOT['created']+'\nОбучение и итоговая оценка продолжаются',365,416,530,48,size=17,color=MUTED)

    if 24 in selected:
        d.slide_new('Apple GPU и CPU: где идут вычисления', 'резерв / техническая реализация',
            'Основная сеть размещена на MPS. Комплексные операции S4 и FFT оставлены на CPU, поскольку '
            'полный MPS-путь на текущей версии PyTorch давал нечисловые градиенты. Копии CPU↔MPS сохраняют '
            'autograd. Проверены выходы, градиенты, Euler sampling против CPU; 11 тестов прошли. '
            'TorchDyn не принимает параметры на разных устройствах, поэтому фиксированный Euler записан явно. '
            'У WaveNet градиенты Conv1d делаются contiguous перед backward. Авторский checkout не изменён. '
            'Два job-процесса работают одновременно, checkpoints, RNG и EMA сохраняются. Архитектурных изменений '
            'ради GPU не вводилось.',dark=True,source='mps_support.py · train.py · comparison.py')
        d.rect(55,167,370,222,fill='24444B');d.rect(535,167,370,222,fill='24444B')
        d.text('MPS / GPU',78,192,320,44,size=30,bold=True,color=BG)
        d.text('Linear · LayerNorm\nGating · residual\nВещественные проекции',78,258,320,100,size=20,color='C6D9D9')
        d.text('CPU',558,192,320,44,size=30,bold=True,color=GOLD)
        d.text('Комплексное ядро S4\nFFT-свёртка\nГрадиенты через переносы',558,258,320,100,size=20,color='C6D9D9')
        d.arrow(436,265,524,265,GOLD);d.arrow(524,310,436,310,GOLD)
        d.text('2 параллельных запуска · 11 тестов · сохранение чекпойнтов',58,434,850,35,size=23,color=BG)

    if 25 in selected:
        d.slide_new('Точная форма тензоров и малого шума', 'резерв / от формулы к коду',
            'В основной части показана упрощённая запись для future. В реализации сеть работает на полном '
            'векторе history+future. x1=(c,y), x0=(c,z), поэтому правильное поле на части history равно нулю '
            'в модели с постоянным малым шумом. Полный interpolant добавляет sigma_t epsilon. Производная '
            'содержит sigma_dot epsilon; при постоянном sigma она исчезает. В нашем conditional-коде sigma=0.001, '
            'тогда как в тексте статьи указан sigma_min=0.0001. В коде AdamW при weight_decay=0, в статье Adam. '
            'Эти различия документируются и не выдаются за точную идентичность публикации.',source='[2] _base.py, tsflow_cond.py · model.py')
        d.equation(r'x_1=(c,y),\quad x_0=(c,z),\quad x_t\in\mathbb{R}^{B\times(L+H)\times1}',70,147,820,58)
        d.equation(r'x_t=(1-t)x_0+tx_1+\sigma_t\varepsilon',70,240,820,55)
        d.equation(r'u_t=x_1-x_0+\dot\sigma_t\varepsilon',70,330,820,55)
        d.text('Наш conditional-код: σₜ = 0.001 → производная шума равна нулю',65,447,840,31,size=20,color=TEAL)

    if 26 in selected:
        d.slide_new('OT выбирает пары внутри мини-батча', 'резерв / связь с optimal transport',
            'Слева случайное сопоставление двух наборов точек, справа сопоставление с меньшей суммарной '
            'квадратичной длиной. Это синтетическая схема, не сравнение результатов. В авторском коде OT '
            'используется в unconditional training. Наш conditional-эксперимент использует random matching; '
            'единственная экспериментальная переменная между двумя версиями — дополнительные rollout losses. '
            'Оптимальный транспорт и flow matching являются предшествующими идеями, а не изобретением TSFlow.',source='[1] §2.3 · [2] tsflow_ps.py')
        d.text('Случайные пары',105,157,340,36,size=25,bold=True,color=BLUE)
        d.text('Короткие соответствия',530,157,380,36,size=25,bold=True,color=TEAL)
        d.image('coupling_random',60,211,390,183);d.image('coupling_ot',510,211,390,183)
        d.equation(r'\pi^*=\arg\min_\pi\sum_i\|z_i-y_{\pi(i)}\|_2^2',150,423,660,54)

    if 27 in selected:
        d.slide_new('Источники и воспроизводимость', 'резерв / ссылки',
            'Основные источники: '+json.dumps(SOURCES,ensure_ascii=False)+'. Все собственные графики строятся '
            'из кода генерации иллюстраций либо из сохранённых npz/json. Snapshot результатов находится рядом '
            'с презентацией, заметки также экспортированы в Markdown. Иллюстрации в теоретической части '
            'синтетические и не выдаются за экспериментальные результаты. Полный код сборки позволяет обновить '
            'слайды после завершения обучения.')
        entries=[('[1] TSFlow · Kollovieh et al. · ICLR 2025',SOURCES['paper']),
                 ('[2] Авторская реализация · commit ff893176', 'github.com/marcelkollovieh/TSFlow'),
                 ('[3] Flow Matching for Generative Modeling',SOURCES['fm']),
                 ('[4] S4 · Gu, Goel, Ré',SOURCES['s4'])]
        for i,(title,url) in enumerate(entries):
            y=146+i*76;d.text(title,50,y,850,30,size=22,bold=True,color=TEAL)
            d.text(url,50,y+32,850,25,size=15,color=MUTED)
            href=url if url.startswith('https://') else 'https://'+url
            d.slide.shapes[-1].text_frame.paragraphs[0].runs[0].hyperlink.address=href
            d.pdf.linkURL(href,(50,H-y-57,900,H-y-32),relative=0,thickness=0)
        d.text('Слайды, формулы и графики воспроизводятся скриптом build_deck.py',50,469,870,27,size=16)
    if 28 in selected:
        d.slide_new('Что получилось', '11 / выводы',
            'Flow matching позволяет обучать генератор сценариев через регрессию скорости. '
            'Вклад TSFlow — структурированное начальное распределение на основе GP. '
            'В моём эксперименте поправки помогают не на всех датасетах; универсального улучшения нет. '
            'Часть бейзлайнов ещё обучается, сравнение предварительное. Один seed и ограниченный бюджет '
            'не позволяют заявлять статистически устойчивое преимущество. Следующий шаг — завершить '
            'бейзлайны и сравнить методы при одинаковом времени вычислений.')
        d.card('Flow matching','Учим скорость → генерируем сценарии',40,154,880,88)
        d.card('Вклад TSFlow','Начальная траектория уже имеет временную структуру',40,258,880,88,BLUE)
        d.card('Поправки при обучении','Помогают не на всех датасетах; сравнение ещё продолжается',40,362,880,88,ORANGE)
        d.text('Один seed · ограниченный бюджет · выводы предварительные',55,472,850,24,size=16,color=MUTED)


if __name__=='__main__':
    for path in ASSETS.glob('eq_*.*'):
        path.unlink()
    chart_assets()
    main_slides={1,2,5,7,8,9,12,13,14,22,23,28}
    deck=Deck();slides(deck,main_slides);deck.save()
    appendix=Deck("TSFlow_appendix");slides(appendix,set(range(1,28))-main_slides);appendix.save()
    doc=fitz.open(HERE/'TSFlow.pdf')
    thumbs=[]
    for i,page in enumerate(doc):
        pix=page.get_pixmap(matrix=fitz.Matrix(1.4,1.4))
        path=PREVIEWS/f'{i+1:02d}.png';pix.save(path)
        im=Image.open(path).convert('RGB');im.thumbnail((384,216));thumbs.append(im)
    for start in range(0,len(thumbs),12):
        panel=Image.new('RGB',(4*400,3*246),'#d9dfda');draw=ImageDraw.Draw(panel)
        for j,im in enumerate(thumbs[start:start+12]):
            x=(j%4)*400+8;y=(j//4)*246+8;panel.paste(im,(x,y));draw.text((x,y+220),f'{start+j+1:02d}',fill='#173139')
        panel.save(PREVIEWS/f'contact_{start//12+1}.png')
    print(f'{len(doc)} slides; bounds warnings: {len(deck.bounds)}')
