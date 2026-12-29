from common import *
cfg=json.loads((P/'selected.json').read_text(encoding='utf8'))
h,n=cfg['params'],cfg['rounds']
assert cfg['features']==features and n==542 and len(features)==44
assert cfg['t1']==str(t1) and cfg['t2']==str(t2)
a,b=prepare()
valmodel=lgb.train(h,dataset(a),n)
valscore=(b.y-valmodel.predict(b[features],num_threads=5)).abs().mean()
assert abs(valscore-cfg['validation_mae'])<1e-4
print('Validation',valscore,flush=True)
extra=pd.concat([make(g,tr[tr.End<at]) for at,g in later.groupby(later.Start.dt.to_period('M').dt.to_timestamp())])
fit=pd.concat([a,b,extra]).sort_values('row')
hist=d[d.End<t2].copy()
test=make(te,hist)
assert len(fit)==65494 and set(fit.index)==set(hist.index) and len(test)==7280
assert fit.End.max()<test.Start.min() and not fit.index.intersection(test.index).size
assert (test[U].eq(0)==test.known.eq(0)).all()
assert test.loc[test[U].eq(0),'usr_size'].eq(len(hist[hist[U]==0])).all()
model=lgb.train(h,dataset(fit),n)
pred=pd.DataFrame({'y':test.y,'C':model.predict(test[features],num_threads=5)})
assert model.num_feature()==44
path=P/'lightgbm_C.txt'
if path.exists():
    locked=lgb.Booster(model_str=path.read_text(encoding='utf8'))
    np.testing.assert_allclose(locked.predict(test[features],num_threads=5),pred.C,rtol=0,atol=1e-8)
else:
    path.write_text(model.model_to_string(),encoding='utf8')
save(pd.DataFrame({'feature':features,'gain':model.feature_importance('gain'),'splits':model.feature_importance()}),'importance')
pred['type']=test[T].map(hist.groupby(T).y.median())
for name,keys in [('site',[T,L]),('scene',[T,L,'h240'])]:
    z=test[keys].join(hist.groupby(keys).y.agg(['size','median']),on=keys)
    pred[name]=z['median'].where(z['size']>=50,pred.type)
pred['personal']=test.usr_median.where(test[U].gt(0)&test.usr_size.ge(5),pred.scene)
def group(keys,back):
 z=test[keys].join(hist.groupby(keys).y.agg(['size','median']),on=keys)
 return z['median'].where(z['size']>=50,back)
z=group([T,L,'h240','known',F],pred.scene)
for k,mincount in [('pile',10),('pileTime',5),('usr',5),('usrLoc',3),('usrPile',3)]:
 mask=test[k+'_size']>=mincount
 if k.startswith('usr'): mask=mask & test[U].gt(0)
 z=test[k+'_median'].where(mask,z)
pred['hierarchy']=z
pred['pileMedian']=test.pile_median.where(test.pile_size>=10,pred.type)
def score(yhat):
 return float(np.mean(abs(b.y.values-yhat)))
def linear(a,b):
 def mat(x):
  z=x[features].drop(columns='loc')
  return pd.concat([z,pd.get_dummies(x['loc'],prefix='loc',dtype=float),z.isna().astype(float).add_prefix('missing_')],axis=1)
 x=mat(a); y=mat(b).reindex(columns=x.columns,fill_value=0)
 med=x.median()
 x=x.fillna(med); y=y.fillna(med)
 mean,sd=x.mean(),x.std().replace(0,1)
 X=((x-mean)/sd).to_numpy(); Y=((y-mean)/sd).to_numpy()
 return lambda alpha: np.maximum(0,Y@np.linalg.solve(X.T@X+alpha*np.eye(X.shape[1]),X.T@(a.y.values-a.y.mean()))+a.y.mean())
valcurve={}
val=linear(a,b)
valcurve['ridge']={k:score(val(k)) for k in [1,100,1000,10000]}
al=min(valcurve['ridge'],key=valcurve['ridge'].get)
pred['ridge']=linear(fit,test)(al)
for kind in ['single','rf']:
 def other(x,y,leaves):
  par={**h,'num_leaves':leaves,'learning_rate':1.0,'min_data_in_leaf':50}
  if kind=='rf':par.update(boosting_type='rf',bagging_fraction=.8,bagging_freq=1,feature_fraction=.7)
  return lgb.train(par,dataset(x),120 if kind=='rf' else 1).predict(y[features],num_threads=5)
 valcurve[kind]={k:score(other(a,b,k)) for k in [32,128,512]}
 k=min(valcurve[kind],key=valcurve[kind].get)
 pred[kind]=other(fit,test,k)
print('validation:',valcurve,flush=True)
for key,cols in [('basic',features[:9]),('device',features[:9]+features[29:]),('user',features[:29])]:
 m=lgb.train(h,dataset(fit,cols),n)
 pred[key]=m.predict(test[cols],num_threads=5)
def metric(y,p):
    e=(y-p).abs()
    return dict(n=len(y),mae=e.mean(),medae=e.median(),p90=e.quantile(.9),within15=(e<=15+1e-8).mean(),
        within30=(e<=30+1e-8).mean(),within60=(e<=60+1e-8).mean(),early30=(y-p>30+1e-8).mean(),
        hit30=(e<=30+1e-8).sum())
def ci(g,gain):
    agg=gain.groupby(g[C]).agg(['sum','size']).to_numpy()
    rng=np.random.default_rng(seed)
    sims=[]
    for _ in range(30):
        s=agg[rng.integers(0,len(agg),(100,len(agg)))].sum(axis=1)
        sims.extend(s[:,0]/s[:,1])
    return np.quantile(sims,[.025,.975])
scores=[];intervals=[]
for group,mask in [('all',test.y.gt(0)),('fast',test[T].eq(1)),('slow',test[T].eq(0)),('ID0',test[U].eq(0)),('member_slow',test[T].eq(0)&test[U].gt(0))]:
    g=test.loc[mask]
    for key in pred.columns[1:]:
        v=pred.loc[mask,key]
        scores.append(dict(group=group,model=key,**metric(g.y,v)))
        if key=='C': continue
        gain=(g.y-v).abs()-(g.y-pred.loc[mask,'C']).abs()
        lo,hi=ci(g,gain)
        intervals.append(dict(group=group,baseline=key,devices=g[C].nunique(),mae_gain_vs_C=gain.mean(),low=lo,high=hi))
s=pd.DataFrame(scores); iv=pd.DataFrame(intervals)
save(s,'scores');save(iv,'intervals')
save(test[['row',C,T,'Start','known']].join(pred),'test_predictions')
save(pd.DataFrame({'row':b.row,'y':b.y,'C':valmodel.predict(b[features],num_threads=5)}),'validation_predictions')
subset=test[(test[T]==0)&(test[L]=='apartment')&(test[U]>0)&(test.usr_size>=5)].sort_values('Start').copy()
subset['estimate']=pred.C
subset['err']=(subset.estimate-subset.y).abs()
subset['expected']=subset.Start+pd.to_timedelta(subset.estimate,unit='m')
for rounds in [1,10,542]:
    subset['r'+str(rounds)]=model.predict(subset[features],num_iteration=rounds,num_threads=5)
show=['row','Start','End','expected','estimate','err','usrPile_size','usrPile_median','r1','r10','r542']
save(subset[show],'apartment_cases')
print(subset.loc[(subset.row==8075)|((subset.err<=5)&(subset.usrPile_size>=5)),show].head(6).to_string(index=False))
print(s[(s.group=='all')|s.model.eq('C')].round(5).to_string(index=False))
print(iv[iv.group.eq('all')].round(5).to_string(index=False))
(P/'evaluation.json').write_text(json.dumps(dict(validation_mae=valscore,validation=valcurve,scores=s[s.group=='all'].set_index('model').to_dict('index'),hits=s[s.model=='C'].set_index('group')[['within15','within30','within60']].round(6).T.to_dict('list')),indent=2),encoding='utf8')
