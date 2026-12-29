"""Fixed 542-round ablations. Sibling directory LightGBM_811_C and its data are required."""
from pathlib import Path
import os,sys,json,concurrent.futures as cf,time
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'LightGBM_811_C'))
from common import *
cfg=json.loads((P/'selected.json').read_text(encoding='utf8'))
assert cfg['features']==features and cfg['rounds']==542 and cfg['params']['feature_fraction']==1.
par={**cfg['params'],'num_threads':1}
m=lgb.Booster(model_str=(P/'lightgbm_C.txt').read_text(encoding='utf8'))
assert m.feature_name()==features and m.num_trees()==542
imp=pd.DataFrame({'splits':m.feature_importance(),'gain':m.feature_importance('gain')},index=features)
imp['share']=100*imp.gain/imp.gain.sum()
print(imp.sort_values('splits').head(),flush=True)
lbl=dict(zip(features[:9],['快慢充类型','场所类别','当天分钟数','日内正弦','日内余弦','星期几','是否周末','可识别会员标记','设备公司类型']))
histlabels=dict(zip(defs,['用户同类型','用户同类型同场所','用户同桩','用户同类型同时段','同桩','同桩同时段','同桩同周末标记']))
for k in defs:
 for stat,word in zip(stats,['次数','中位数','均值','最近一次','标准差']):
    lbl[k+'_'+stat]=histlabels[k]+'·'+word
groups={histlabels[k]+'历史':[f for f in features if f.startswith(k+'_')] for k in defs}
groups.update({'用户历史全部':features[9:29],'设备历史全部':features[29:],'全部历史':features[9:],
'日内正余弦':['sin','cos'],'日内三列':['minute','sin','cos'],'星期及周末两列':['weekday','weekend'],
'星期及周末两列和同桩周末历史':['weekday','weekend']+features[39:],
'日内三列及两组分时历史':['minute','sin','cos']+features[24:29]+features[34:39],
'全部五列直接时间特征':features[2:7]})
drops={'完整模型':[],**{f:[f] for f in features},**groups}
names=list(drops)
a,b=prepare()
extra=pd.concat([make(g,tr[tr.End<at]) for at,g in later.groupby(later.Start.dt.to_period('M').dt.to_timestamp())])
fit=pd.concat([a,b,extra]).sort_values('row')
test=make(te,d[d.End<t2])
assert (len(a),len(b),len(fit),len(test))==(58205,7258,65494,7280)
assert fit.End.max()<test.Start.min()
assert all((z.weekend==(z.weekday>=5)).all() for z in [a,b,fit,test])
def run(split,training,q):
    orig=pd.read_csv(P/(split+'_predictions.csv'))
    assert np.array_equal(orig.row,q.row)
    y=q.y.values
    started=time.monotonic()
    def job(n):
        cols=[v for v in features if v not in drops[n]]
        data=lgb.Dataset(training[cols],label=training.y,categorical_feature=['loc'] if 'loc' in cols else [])
        model=lgb.train(par,data,542)
        assert model.num_trees()==542 and model.feature_name()==cols
        pred=model.predict(q[cols],num_threads=1)
        if n=='完整模型':
            np.testing.assert_allclose(pred,orig.C,rtol=0,atol=1.e-8)
            print(split,abs(y-pred).mean(), 'full prediction match',flush=True)
        return pred
    savefile=out/(split+'_raw.npz')
    if savefile.exists() and '--cache' in sys.argv:
        store=np.load(savefile,allow_pickle=False)
        assert list(store['names'])==names and np.array_equal(q.row,store['rows'])
        pred=store['pred']
    else:
        with cf.ThreadPoolExecutor(max_workers=int(os.getenv('ABL_JOBS','10'))) as pool:
            jobs={pool.submit(job,n):n for n in names}
            pp={}
            for f in cf.as_completed(jobs):
                pp[jobs[f]]=f.result()
                if len(pp)%10==0: print(split,len(pp),int(time.monotonic()-started),flush=True)
        pred=np.column_stack([pp[n] for n in names])
        np.savez_compressed(savefile,names=names,rows=q.row.values,pred=pred)
    np.testing.assert_allclose(pred[:,0],orig.C,rtol=0,atol=1e-8)
    if split=='test':
        for n,col in [('用户历史全部','device'),('设备历史全部','user'),('全部历史','basic')]:
            np.testing.assert_allclose(pred[:,names.index(n)],orig[col],rtol=0,atol=1.e-8)
    err=abs(pred-y[:,None])
    diff=err[:,1:]-err[:,[0]]
    mu=diff.mean(0)
    agg=pd.DataFrame(np.column_stack([diff,np.ones(len(y))])).groupby(q[C].values).sum().to_numpy()
    rng=np.random.default_rng(seed)
    samples=[]
    for j in range(30):
        idx=rng.integers(len(agg),size=(100,len(agg)))
        weights=np.bincount((idx+np.arange(100)[:,None]*len(agg)).ravel(),minlength=100*len(agg)).reshape(100,len(agg))
        totals=weights@agg
        samples.append(totals[:,:-1]/totals[:,[-1]])
    sim=np.vstack(samples)
    lo,hi=np.quantile(sim,[.025,.975],axis=0)
    # Simultaneous approximate 95% bands from maximum absolute, centered, bootstrap-standardized deviation.
    se=sim.std(axis=0,ddof=1)
    nonzero=se>1e-12
    q95=np.quantile((abs(sim[:,nonzero]-mu[nonzero])/se[nonzero]).max(axis=1),.95)
    print(split,'devices',len(agg),'multiplier',q95,flush=True)
    rec=[]
    for j,n in enumerate(names[1:]):
        x=pred[:,j+1]
        rec.append([n,lbl.get(n,n),len(drops[n]),len(q),len(agg),err[:,0].mean(),err[:,j+1].mean(),mu[j],lo[j],hi[j],mu[j]-q95*se[j],mu[j]+q95*se[j],np.sum(abs(x-pred[:,0])>1.e-9),','.join(drops[n])])
    r=pd.DataFrame(rec,columns=['key','变量或组别','移除列数','记录数','桩数','完整MAE','移除后MAE','MAE变化','单项下限','单项上限','同时下限','同时上限','预测变化记录数','移除的列'])
    r.to_csv(out/(split+'_all.csv'),index=False,encoding='utf-8-sig',float_format='%.9f')
    return r.set_index('key')
t=run('test',fit,test)
v=run('validation',a,b)
o=t.join(v[['完整MAE','移除后MAE','MAE变化','单项下限','单项上限']].add_prefix('验证_')).join(imp.rename(columns={'splits':'主模型分裂次数','gain':'训练增益','share':'训练增益占比百分数'}))
for k,vv in [('逐列消融',o.iloc[:44]),('成组消融',o.iloc[44:])]:
    vv.sort_values('MAE变化',ascending=False).to_csv(out/(k+'.csv'),encoding='utf-8-sig',float_format='%.7f')
print('DONE')
