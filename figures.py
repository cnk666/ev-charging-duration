"""Draw empirical charts from diagnostics.py and compare.py outputs."""
import pandas as pd, numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import functools,os
d=Path(__file__).resolve().parent
plots=d/'figures';plots.mkdir(exist_ok=True)
fpath=Path(os.environ.get('REPORT_FONT','C:/Windows/Fonts/msyh.ttc'))
dark='#103541';teal='#007D75';orange='#C15721';gray='#476574';line='#CEDDDF';pale='#C7DEE1'
def canvas(h):
 global im,g
 im=Image.new('RGB',(1560,h),'white');g=ImageDraw.Draw(im)
@functools.lru_cache(None)
def font(size,bold):
 p=fpath.with_name('msyhbd.ttc') if bold else fpath
 return ImageFont.truetype(str(p if p.exists() else fpath),size)
def txt(x,y,s,size=32,color=dark,a='mm',b=False):
 g.text((x,y),str(s),font=font(size,b),fill=color,anchor=a)
def ln(x,y,r,s,c=line,w=3):
 g.line((x,y,r,s),fill=c,width=w)
def bar(x,y,r,s,c):
 if r>x and s>y:g.rectangle((x,y,r,s),fill=c)
def dot(x,y,col,r=9):
 g.ellipse((x-r,y-r,x+r,y+r),fill=col)
def save(name): im.save(plots/(name+'.png'))
def load(k):return pd.read_csv(d/(k+'.csv'))
canvas(316)
v=load('monthly').n.tolist()[1:]
ln(10,246,1550,246)
for i,n in enumerate(v):
 x=70+i*129
 h=int(n*0.0235)
 bar(x-39,245-h,x+39,245,teal if i==10 else '#6AA5A3')
 txt(x,216-h,f'{n:,}',31,dark,b=i==10)
 txt(x,282,['10月','11月','12月','1月','2月','3月','4月','5月','6月','7月','8月','9月'][i],30,gray)
save('month')
canvas(660)
v=load('frequency')
txt(120,36,'连接次数',34,dark,b=True)
for left,h,col,key in [(285,'会员账号数',teal,'user'),(941,'充电桩数',orange,'pile')]:
 txt(left,36,h,34,dark,'lm',True)
 for i,n in enumerate(v[key]):
  y=111+63*i
  if key=='user':txt(215,y,['1','2–4','5–9','10–19','20–49','50–99','100–199','200–499','≥500'][i],31,gray,'rm')
  ln(left,y,left+483,y,'#E6EEEF',5)
  bar(left,y-15,left+n*.68,y+15,col)
  txt(left+553,y,str(n),32,dark,'rm',True)
ln(8,74,1530,74);save('counts')
canvas(355)
q=load('quantiles')
for t in range(0,401,100):
 x=175+3.25*t;ln(x,45,x,281);txt(x,316,t,30,gray)
for i,c in enumerate([teal,orange]):
 y=99+135*i
 vv=q.iloc[i,1:].values
 a,b,m,u,v=175+vv*3.25
 txt(4,y,['慢充','快充'][i],35,c,'lm',True)
 ln(a,y,v,y,c,5);ln(a,y-15,a,y+15,c,4);ln(v,y-15,v,y+15,c,4)
 bar(b,y-30,u,y+30,c);ln(m,y-30,m,y+30,'white',7)
 txt(m,y-61,f'{vv[2]:.1f}',33,c,b=True)
 txt(v+18,y,f'{vv[4]:.1f}',30,c,'lm')
save('quant')
canvas(447)
slots=load('slots')
for t in [0,60,120,180,240]:
 y=365-1.265*t
 ln(105,y,1520,y);txt(78,y,str(t),29,gray,'rm')
for k,c in [('0',teal),('1',orange)]:
 points=[]
 for i,v in enumerate(slots[k]):
  x=188+i*248;y=365-1.265*v
  points.append((x,y))
  if k=='0':txt(x,411,['0–4时','4–8时','8–12时','12–16时','16–20时','20–24时'][i],32,gray)
 g.line(points,fill=c,width=7)
 for (x,y),v in zip(points,slots[k]):
  dot(x,y,c,11);txt(x,y-36,f'{v:.1f}',32,c,b=True)
save('slot')
canvas(419)
score=load('LightGBM_811_C/scores').query("model=='C'").set_index('group')
for i,k in enumerate(['within15','within30','within60']):
 y=72+133*i
 txt(4,y,['15 分钟内','30 分钟内','60 分钟内'][i],37,dark,'lm',True)
 for j,(h,col) in enumerate([('fast',orange),('slow',teal)]):
  a=y+j*50-25
  bar(257,a-15,1368,a+15,'#EBF1F2');v=score.loc[h,k]
  bar(257,a-15,257+1111*v,a+15,col)
  txt(1550,a,f'{v:.2%}',34,col,'rm',True)
save('hit')
canvas(429)
for j,(key,name,col) in enumerate([('fast','快充',orange),('slow','慢充',teal)]):
 v=score.loc[key,'within30']
 y=130+j*166
 txt(10,y,name,43,col,'lm',True);bar(174,y-36,1324,y+36,'#EBF1F2');bar(174,y-36,174+1150*v,y+36,col)
 txt(1550,y,f'{v:.2%}',48,col,'rm',True)
for t in [0,25,50,75,100]:
 x=174+t*11.5;txt(x,392,str(t)+'%',31,gray)
 for y in [130,296]:ln(x,y-35,x,y+35,'white',3)
save('summary')
