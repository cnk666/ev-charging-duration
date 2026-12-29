"""Run from this directory. Uses the frozen split and features in ../LightGBM_811_C."""
import os,sys,time,itertools,json,threading,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'LightGBM_811_C'))
import common as c
from common import pd,np,lgb
keys=['learning_rate','num_leaves','min_data_in_leaf','feature_fraction','lambda_l2']
grid=list(itertools.product([.02,.05,.075,.10,.15],[48,64,96,128],[50,100,200,300],[.8,1.],[0.,3.,10.]))
assert len(set(grid))==480
cache=out/'trials'
def trial(i):
    name=cache/f'{i:03d}.json'
    par=c.params(*grid[i])
    par['num_threads']=1
    if name.exists():
        trial=json.loads(name.read_text())
        assert trial['params']==par and trial['version']==version
        return trial['row']
    t=time.monotonic()
    ds=c.dataset(a)
    h={}
    bst=lgb.train(par,ds,2000,valid_sets=[c.dataset(b,reference=ds)],valid_names=['val'],
        callbacks=[lgb.early_stopping(100,verbose=False),lgb.record_evaluation(h)],keep_training_booster=True)
    v=h['val']['l1']
    best=int(np.argmin(v))+1
    assert bst.best_iteration==best and (len(v)==2000 or len(v)==best+100)
    row=dict(candidate=i,**dict(zip(keys,grid[i])),best_round=best,rounds_run=len(v),validation_mae=min(v),seconds=round(time.monotonic()-t,3))
    tmp=name.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(params=par,version=version,row=row,curve=v)),encoding='utf8')
    tmp.replace(name)
    return row
def run():
    global a,b,version
    t=time.monotonic()
    cache.mkdir(exist_ok=True)
    version=hashlib.sha256(Path(c.__file__).read_bytes()+Path(__file__).read_bytes()+lgb.__version__.encode()).hexdigest()
    a,b=c.prepare()
    assert len(a)==58205 and len(b)==7258 and len(c.features)==44
    assert (b.loc[b[c.U].eq(0),'usr_size']==c.tr[c.U].eq(0).sum()).all()
    print('Train, validation, features:',len(a),len(b),len(c.features),'LightGBM',lgb.__version__,flush=True)
    order=list(np.random.default_rng(c.seed).permutation(480).astype(int).tolist())
    ref=grid.index((.075,48,100,1.,0.))
    order.remove(ref);order.insert(0,ref)
    rows=[]
    with ThreadPoolExecutor(max_workers=int(os.getenv("GRID_JOBS","12"))) as pool:
        for f in as_completed([pool.submit(trial,i) for i in order]):
            rows.append(f.result())
            if len(rows)%20==0 or len(rows)<5:
                print(len(rows),'elapsed',round(time.monotonic()-t,1),'best',min(r['validation_mae'] for r in rows),flush=True)
    df=pd.DataFrame(rows).sort_values(['validation_mae','best_round','candidate'])
    assert df.candidate.nunique()==480
    df.to_csv(out/'validation_search.csv',index=False,encoding='utf-8-sig')
    selected=json.loads((cache/f'{int(df.iloc[0].candidate):03d}.json').read_text())
    selected.pop('curve')
    selected.update(features=c.features,train_end=str(c.t1),test_start=str(c.t2),lightgbm=lgb.__version__)
    (out/'selected.json').write_text(json.dumps(selected,indent=2))
    print(df.head(5).to_string(index=False))
if __name__=='__main__':run()
