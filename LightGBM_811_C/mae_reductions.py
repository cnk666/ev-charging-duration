import numpy as np,pandas as pd
from pathlib import Path
P=Path(__file__).resolve().parent
q=pd.read_csv(P/'test_predictions.csv')
check=pd.read_csv(P/'intervals.csv').query('group=="all"').set_index('baseline')
alt=['type','site','scene','pileMedian','personal','hierarchy','ridge','single','rf']
names=['快慢充中位数','快慢充与场所中位数','快慢充、场所与时段','单桩历史中位数','个人历史优先规则','会员与桩分层规则','岭回归','单棵回归树','随机森林']
err=q[alt+['C']].sub(q.y,axis=0).abs()
by=err.assign(n=1).groupby(q.ChargerID).sum().to_numpy()
assert q.row.nunique()==len(q)==7280 and len(by)==1117
rng=np.random.default_rng(20261215)
res=np.concatenate([by[rng.integers(len(by),size=(100,len(by)))].sum(axis=1) for _ in range(30)])
maes=res[:,:-1]/res[:,[-1]]
g=maes[:,:-1]-maes[:,[-1]]
p=100*g/maes[:,:-1]
v=err.mean().to_numpy()
a=v[:-1]-v[-1]
lo,hi=np.quantile(g,[.025,.975],axis=0)
np.testing.assert_allclose(np.c_[a,lo,hi],check.loc[alt,['mae_gain_vs_C','low','high']].values,rtol=0,atol=1e-7)
pl,ph=np.quantile(p,[.025,.975],axis=0)
o=pd.DataFrame(dict(对照方法=names,对照MAE分钟=v[:-1],主模型MAE分钟=v[-1],绝对降幅分钟=a,绝对降幅下限分钟=lo,绝对降幅上限分钟=hi,相对降幅百分比=100*a/v[:-1],相对降幅下限百分比=pl,相对降幅上限百分比=ph))
o.to_csv(P/'第7页_MAE降幅与95置信区间.csv',index=False,encoding='utf-8-sig',float_format='%.7f')
print(o.round(2).to_string(index=False))
