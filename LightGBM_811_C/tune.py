"""Optional new search only. Does not replace the locked model or selected.json."""
from common import *
from itertools import product
print('Time cutoffs',t1,t2,len(tr),len(va),len(te),flush=True)
a,b=prepare()
trials=[old]+[params(*p) for p in product([.035,.075],[12,24,48],[30,100],[.78,1.],[0.,3.])]
rows=[]
for j,h in enumerate(trials):
    ds=dataset(a)
    history={}
    fit=lgb.train(h,ds,800,valid_sets=[dataset(b,reference=ds)],valid_names=['validation'],
                  callbacks=[lgb.early_stopping(65,verbose=False),lgb.record_evaluation(history)])
    losses=history['validation']['l1']
    rows.append(dict(candidate=j,**h,rounds=fit.best_iteration,validation_mae=min(losses)))
    if not j:
        fixed=lgb.train(old,dataset(a),150)
        rows.append(dict(candidate=-1,**old,rounds=150,validation_mae=(b.y-fixed.predict(b[features],num_threads=5)).abs().mean()))
    if j%5==0:print('completed',j+1,'best validation MAE',min(r['validation_mae'] for r in rows),flush=True)
results=pd.DataFrame(rows).sort_values(['validation_mae','rounds','candidate'])
save(results,'optional_search')
best=min(rows,key=lambda v:(v['validation_mae'],v['rounds'],v['candidate']))
cfg=dict(params={k:best[k] for k in old},rounds=best['rounds'],candidate=best['candidate'],
         validation_mae=best['validation_mae'],t1=str(t1),t2=str(t2),features=features)
(P/'optional_parameters.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
print(results.head(3).to_string(index=False))
