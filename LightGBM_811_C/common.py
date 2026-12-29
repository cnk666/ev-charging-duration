"""Chronological 8:1:1. Run compare.py with the locked 542-round configuration. All paths relative to this file."""
from pathlib import Path
import sys,hashlib,json
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
lib=P.parent/'tmp/ev_model_lib'
if lib.exists():sys.path.insert(0,str(lib))
import lightgbm as lgb
seed=20261215
def save(df,name):
    df.to_csv(P/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.9f')
raw=P.parent/'复现/data/ChargingRecords.csv'
assert hashlib.md5(raw.read_bytes()).hexdigest()=='09522f5d04d44a18548ac82c2b993663'
d=pd.read_csv(raw).drop_duplicates().copy()
d['row']=d.index+2
for k in ('Start','End'):
    d[k]=pd.to_datetime(d[k+'Day']+' '+d[k+'Time'],format='%Y-%m-%d %H:%M:%S')
d=d[d.End>d.Start].sort_values(['Start','row']).copy()
assert len(d)==72796
d['y']=(d.End-d.Start).dt.total_seconds()/60
T,L,C,U,F='ChargerType','Location','ChargerID','UserID','ChargerCompany'
t1,t2=d.Start.iloc[int(len(d)*.8)],d.Start.iloc[int(len(d)*.9)]
d['known']=(d[U]>0).astype(int)
d['minute']=d.Start.dt.hour*60+d.Start.dt.minute
d['h240']=d.minute//240
d['sin']=np.sin(2*np.pi*d.minute/1440)
d['cos']=np.cos(2*np.pi*d.minute/1440)
d['weekday']=d.Start.dt.dayofweek
d['weekend']=(d.weekday>=5).astype(int)
d['loc']=pd.Categorical(d[L],categories=sorted(d.loc[d.End<t1,L].unique())).codes.astype(int)
# Dataset assignment uses START only. Labels become available strictly after END.
d['partition']=np.select([d.Start<t1,d.Start<t2],['train','validation'],default='test')
tr_all=d[d.partition=='train'].copy()
va_all=d[d.partition=='validation'].copy()
te=d[d.partition=='test'].copy()
tr=tr_all[tr_all.End<t1].copy()
va=va_all[va_all.End<t2].copy()
later=tr_all[(tr_all.End>=t1)&(tr_all.End<t2)].copy()
pending=va_all[va_all.End>=t2].copy()
assert len(tr_all)+len(va_all)+len(te)==len(d)
assert (len(tr),len(va),len(later),len(pending),len(te))==(58205,7258,31,22,7280)
assert tr.End.max()<va.Start.min() and va.End.max()<te.Start.min()
defs={'usr':[U,T],'usrLoc':[U,T,L],'usrPile':[U,C],'usrTime':[U,T,'h240'],
      'pile':[C],'pileTime':[C,'h240'],'pileDay':[C,'weekend']}
stats=['size','median','mean','last','std']
features=[T,'loc','minute','sin','cos','weekday','weekend','known',F]+[k+'_'+s for k in defs for s in stats]
assert len(features)==44
def make(batch,hist):
    assert hist.empty or hist.End.max()<batch.Start.min()
    assert batch.index.intersection(hist.index).empty
    hist=hist.sort_values(['End','row'])
    result=batch.copy()
    for label,keys in defs.items():
        g=hist  # ID 0 is a shared cohort. Positive IDs are individual accounts.
        z=g.groupby(keys).y.agg(stats).add_prefix(label+'_')
        result=result.join(z,on=keys)
    assert result.index.equals(batch.index)
    return result.sort_values('row')
def prepare():
    # Each training month's historic statistics use only earlier completed sessions.
    a=pd.concat([make(x,tr[tr.End<m]) for m,x in tr.groupby(tr.Start.dt.to_period('M').dt.to_timestamp())]).sort_values('row')
    b=make(va,tr)
    return a,b
def params(lr,leaves,minimum,frac,l2):
    return dict(objective='regression_l1',metric='l1',learning_rate=lr,num_leaves=leaves,
                min_data_in_leaf=minimum,feature_fraction=frac,lambda_l2=l2,num_threads=5,
                verbosity=-1,seed=seed,deterministic=True,force_col_wise=True)
old=params(.06,20,60,1.,0.)
def dataset(df,cols=features,reference=None):
    return lgb.Dataset(df[cols],label=df.y,categorical_feature=['loc'],reference=reference)
