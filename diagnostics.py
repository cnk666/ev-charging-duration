from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'LightGBM_811_C'))
from common import *
def export(x,name):
 x.to_csv(root/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.8f')
def details(a):
 return [len(a),a.y.mean(),a.y.median(),a.y.max()]
r=pd.read_csv(raw)
for k in ('Start','End'):r[k]=pd.to_datetime(r[k+'Day']+' '+r[k+'Time'],format='%Y-%m-%d %H:%M:%S')
mins=(r.End-r.Start).dt.total_seconds()/60
print('audit',r.shape,r.isna().sum().sum(),r.duplicated(subset=list(r.columns[:13])).sum(),(abs(r.Duration-mins)>1).sum(),(r.Duration<=0).sum(),(d.y>1440).sum(),d.Start.min(),d.End.max(),details(d))
print('split',[details(x) for x in [tr_all,va_all,te,tr,va]])
print('IDs', d[C].nunique(),d.loc[d[U]>0,U].nunique(),sum(d[U]==0),pd.crosstab(d[F],d[T]))
print('history',te[C].isin(d.loc[d.End<t2,C]).sum(),te[te[U]>0][U].isin(d.loc[d.End<t2,U]).sum(),(te[U]>0).sum())
month=d.groupby(d.Start.dt.to_period('M')).size().rename('n').reset_index()
export(month,'monthly')
bins=[0,1,4,9,19,49,99,199,499,1e8]
def freq(xx,key):
 n=xx.groupby(key).size()
 print(key,n.median(),n.max(),(n<10).mean())
 return pd.cut(n,bins,labels=False).value_counts().sort_index()
freqs=pd.DataFrame({'user':freq(d[d[U]>0],U),'pile':freq(d,C)}).fillna(0).astype(int)
export(freqs,'frequency')
print(freqs,month.n.to_list())
quant=tr.groupby(T).y.quantile([.1,.25,.5,.75,.9]).unstack()
export(quant.reset_index(),'quantiles')
print(quant)
slow=tr[tr[T]==0]
places=slow.groupby(L).y.agg(['size','median']).sort_values('size',ascending=False).reset_index()
export(places,'places')
slots=tr.groupby(['h240',T]).y.median().unstack()
export(slots.reset_index(),'slots')
members=slow[slow[U]>0].groupby(U).y.agg(['size','median']).query('size>=5')
mh=pd.cut(members['median'],[-1,60,120,180,240,300,np.inf],right=False,labels=False).value_counts().sort_index()
export(mh.rename('n').reset_index(drop=True).to_frame(),'habits')
print(places.head(),slots,mh.to_list())
q=pd.read_csv(P/'test_predictions.csv',parse_dates=['Start'])
assert len(q)==q.row.nunique()==7280
np.testing.assert_array_equal(q.row,te.sort_values('row').row)
np.testing.assert_allclose(q.y,te.sort_values('row').y,atol=1e-8,rtol=0)
ref=d[d.End<t2].groupby(T).y.median()
print('type',ref)
np.testing.assert_allclose(q.type,q[T].map(ref),rtol=0,atol=1e-8)
e=q.C-q.y
q['err']=e
diag=[]
for label,u in [('all',q),('fast',q[q[T]==1]),('slow',q[q[T]==0]),('first',q[q.Start<'2022-09-24']),('lastweek',q[q.Start>='2022-09-24']),('seen',q[q[C].isin(d.loc[d.End<t2,C])]),('new',q[~q[C].isin(d.loc[d.End<t2,C])]),('trim24',q[q.y<=1440])]:
 z=u.err
 if not len(z):continue
 g=pd.DataFrame(dict(err=abs(z),hit=(abs(z)<=30+1e-8).astype(int),n=1,base=abs(u.type-u.y))).groupby(u[C]).sum().values
 rng=np.random.default_rng(seed)
 sim=np.vstack([g[rng.integers(len(g),size=(100,len(g)))].sum(1) for _ in range(30)])
 ci=np.quantile(np.column_stack([sim[:,0],sim[:,1],sim[:,3]-sim[:,0]])/sim[:,[2]],[.025,.975],axis=0)
 diag.append([label,len(u),len(g),abs(z).mean(),*ci[:,0],(abs(z)<=30+1e-8).mean(),*ci[:,1],(z< -30-1e-8).sum(),(z>30+1e-8).sum(),z.median(),z.mean(),abs(u.type-u.y).mean(),u.y.max(),(abs(z)<=60+1e-8).sum(),*ci[:,2]])
diag=pd.DataFrame(diag,columns='group n devices mae lo hi hit30 hitlo hithi early late median_bias mean_bias baseline max_duration hit60 gainlo gainhi'.split())
export(diag,'diagnostics')
print(diag.round(4).to_string(index=False))
print('negative predictions',sum(q.C<0))
s=pd.read_csv(P/'scores.csv')
for row in s[s.group=='all'].itertuples():
 assert abs(abs(q[row.model]-q.y).mean()-row.mae)<1e-7
w=pd.read_csv(root/'LightGBM_811_C_480'/'validation_search.csv')
assert len(w)==480 and w.best_round.iloc[0]==1364
print('PASS')

