"""Draw empirical drop-one associations after ablate.py. Uses Windows Microsoft YaHei."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import functools,pandas as pd, numpy as np
o=Path(__file__).resolve().parent
a=pd.read_csv(o/'逐列消融.csv')
t=pd.read_csv(o/'test_all.csv')
v=pd.read_csv(o/'validation_all.csv')
cols=['#007469','#B75521','#12333F','#4C6673','#D6E3E5']
green,orange,dark,gray,dim=cols
im=Image.new('RGB',(1720,2310),'white')
g=ImageDraw.Draw(im)
@functools.lru_cache(None)
def face(s,b):
 return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',s)
def txt(x,y,v,s=25,c=dark,b=False,anchor='lm'):
 g.text((x,y),str(v),anchor=anchor,font=face(s,b),fill=c)
def line(x,y,x2,y2,c=dim,w=2):
 g.line((int(x),int(y),int(x2),int(y2)),fill=c,width=w)
def pt(x,y,r,col):
 g.ellipse((x-r,y-r,x+r,y+r),fill=col)
txt(45,55,'逐项删除 44 个特征后，预测误差如何变化？',45,dark,True)
txt(47,119,'每次移除一列，固定 542 轮重新训练。横轴为删减模型 MAE 减完整模型 MAE，正值表示移除后误差上升。',27,gray)
line(48,182,118,182,green,4);pt(83,182,7,green)
txt(135,182,'测试集变化及单项 95% 区间',25,green,True)
x=535;y=182
g.polygon([(x-8,y),(x,y-8),(x+8,y),(x,y+8)],fill=orange)
txt(555,182,'验证集变化',25,orange,True)
txt(810,182,'误差单位为分钟，按测试集变化排序',24,gray)
def cx(z):return 793+z*384
top=311;step=42
g.rectangle((34,223,1686,275),fill=dark)
for x,label in [(47,'移除的特征'),(365,'分裂次数'),(466,'增益占比'),(942,'删除后误差变化'),(1385,'测试集'),(1493,'验证集'),(1616,'区间含零')]:
 txt(x,249,label,23,'white',True,'lm' if x==47 else 'mm')
for i in range(len(a)):
 y=top+step*(i+1)
 if i%2==0:g.rectangle((35,y-20,1685,y+20),fill='#F2F6F6')
 if a.iloc[i]['key']=='weekend':g.rectangle((35,y-20,1685,y+20),fill='#FFF1D9')
for tick in [-.5,0,.5,1.0,1.25]:
 x=cx(tick)
 line(x,334,x,top+44*step+21,gray if tick==0 else dim,3 if tick==0 else 2)
 txt(x,top,f'{tick:g}',23,gray,False,'mm')
for i,r in a.iterrows():
 y=top+step*(i+1)
 positive=r.单项下限>0
 txt(46,y,r['变量或组别'],23,green if positive else dark,positive)
 txt(395,y,int(r.主模型分裂次数),24,dark,False,'rm')
 txt(533,y,f'{r.训练增益占比百分数:.2f}%',23,gray,False,'rm')
 z=cx(r.MAE变化)
 line(cx(r.单项下限),y-3,cx(r.单项上限),y-3,green,4);pt(z,y-3,7,green)
 x=cx(r.验证_MAE变化);yy=y+7
 g.polygon([(x-7,yy),(x,yy-7),(x+7,yy),(x,yy+7)],fill=orange)
 for xx,n,col in [(1385,r.MAE变化,green),(1493,r.验证_MAE变化,orange)]:
  txt(xx,y,f'{n:+.3f}' if n!=0 else '0.000',23,col,False,'mm')
 txt(1616,y,'否' if positive else '是',23,green if positive else gray,positive,'mm')
line(35,2194,1685,2194)
txt(45,2226,'分裂次数和增益占比来自最终模型。两期分别重训，测试区间按 1,117 台设备配对重抽 3,000 次，未校正多重比较。',24,gray)
txt(45,2271,'淡黄色标出删除后所有预测完全一致的特征。单列增益受其他列替代影响，区间包含零不能据此判定变量无用。',24,gray)
im.save(o/'逐列消融结果.png')
