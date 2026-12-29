"""Static validation charts. Uses Windows YaHei fonts and Pillow."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import pandas as pd
import numpy as np
import json,functools
here=Path(__file__).resolve().parent
root=Path('C:/Windows/Fonts')
@functools.lru_cache(None)
def font(size,b):
    return ImageFont.truetype(str(root/('msyhbd.ttc' if b else 'msyh.ttc')),size)
ink='#102f3c'; muted='#466470';green='#00796e';accent='#bf501c';shade='#eff5f6';dim='#d4e3e6'
def new(w,h):
    global im,draw
    im=Image.new('RGB',(w,h),'white')
    draw=ImageDraw.Draw(im)
def txt(x,y,t,sz=22,col=ink,b=False,a='lm'):
    draw.text((x,y),str(t),font=font(sz,b),fill=col,anchor=a)
def line(ps,col=dim,width=2):
    draw.line(ps,fill=col,width=width,joint='curve')
def matrix(df,path):
    new(1360,870)
    txt(54,59,'学习率和叶子数怎样影响验证误差？',39,ink,True)
    txt(54,123,'每格展示 24 组配置中最低的验证集 MAE（分钟），数值越小越好。下方为对应的最佳轮数。',24,muted)
    best=df.sort_values(['validation_mae','best_round','candidate']).drop_duplicates(['learning_rate','num_leaves'])
    ls=sorted(df.num_leaves.unique());rs=sorted(df.learning_rate.unique())
    low=best.validation_mae.min()
    high=best.validation_mae.max()
    txt(55,194,'学习率',24,muted,True)
    for j,l in enumerate(ls):
        txt(325+j*280,194,f'{l} 个叶子',24,ink,True,'mm')
    for i,r in enumerate(rs):
        y=277+i*105
        txt(57,y,f'{r:g}',27,ink,True)
        for j,l in enumerate(ls):
            x=325+j*280
            g=best[(best.learning_rate==r)&(best.num_leaves==l)].iloc[0]
            t=(high-g.validation_mae)/max(.0001,high-low)
            color=tuple(int(a*(1-t)+b*t) for a,b in zip((242,246,248),(131,209,193)))
            win=g.validation_mae==low
            draw.rounded_rectangle((x-134,y-48,x+134,y+48),radius=12,fill=green if win else color)
            txt(x,y-16,f'{g.validation_mae:.3f}',30,'white' if win else ink,True,'mm')
            txt(x,y+21,f'第 {int(g.best_round):,} 轮',21,'white' if win else muted,False,'mm')
    line([(54,772),(1306,772)])
    txt(54,808,'深绿色标出 480 组中的最低值。每格还比较了 4 种最小叶子样本数、2 种特征比例和 3 种 L2 系数。',22,muted)
    txt(54,842,'验证集共 7,258 次连接。每组最多训练 2,000 轮，连续 100 轮未改善则停止。',22,muted)
    im.save(path)
def curves(cs,path):
    new(1360,798)
    txt(54,54,'同一验证集上的两条训练曲线',39,ink,True)
    txt(54,116,'每轮新增一棵树。圆点标出各自最低的验证误差，曲线延伸到早停或训练上限。',24,muted)
    cols=[accent,green]
    for i,(title,v) in enumerate(cs):
        x=55+i*646
        v=np.array(v)
        line([(x,186),(x+55,186)],cols[i],6)
        txt(x+70,185,title,24,cols[i],True)
        txt(x+70,229,f'第 {v.argmin()+1} 轮最低，MAE 为 {v.min():.4f} 分钟',22,ink)
    for k,(x0,x1,cut,start) in enumerate([(120,617,False,1),(779,1270,True,50)]):
        txt(x0,306,['全部轮次','低误差区域放大'][k],24,ink,True)
        y0,y1=363,693
        ma=max(len(v) for _,v in cs)
        mx=int(np.ceil(ma/100)*100)
        low=np.floor(min(min(l) for _,l in cs)*4)/4
        hi=low+1.5 if cut else np.ceil(max(max(v) for _,v in cs)/5)*5
        if not cut:low=5*np.floor(low/5)
        def xx(t):return x0+(x1-x0)*(t-start)/(mx-start)
        def yy(t):return y1-(y1-y0)*(t-low)/(hi-low)
        for sy in np.linspace(low,hi,7 if cut else 4):
            y=yy(sy);line([(x0,y),(x1,y)])
            txt(x0-12,y,f'{sy:.2f}' if cut else f'{sy:g}',19,muted,False,'rm')
        for tick in [start]+[int(n) for n in np.linspace(0,mx,5)[1:]]:
            txt(xx(tick),y1+28,str(tick),19,muted,False,'mm')
        for i,(_,vals) in enumerate(cs):
            pts=[]
            for j,v in enumerate(vals,start=1):
                if j>=start and low<=v<=hi:pts.append((xx(j),yy(v)))
                else:
                    if len(pts)>1:line(pts,cols[i],3)
                    pts=[]
            if len(pts)>1:line(pts,cols[i],3)
            x=xx(np.argmin(vals)+1);y=yy(min(vals))
            draw.ellipse((x-8,y-8,x+8,y+8),fill=cols[i],outline='white',width=2)
        txt((x0+x1)/2,760,'训练轮数',20,muted,False,'mm')
    txt(54,341,'MAE（分钟）',17,muted)
    im.save(path)
if __name__=='__main__':
    df=pd.read_csv(here/'validation_search.csv')
    assert len(df)==480
    matrix(df,here/'validation_grid.png')
    def curve(candidate):
        return json.loads((here/'trials'/f'{candidate:03d}.json').read_text())['curve']
    curves([('原参数重新选轮数',curve(201)),('本轮验证最优参数',curve(int(df.iloc[0].candidate)))],here/'validation_curves.png')

