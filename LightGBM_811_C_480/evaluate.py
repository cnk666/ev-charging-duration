"""Run after search.py. Only refit the validation-selected configuration on the combined period."""
from search import c, pd, np, lgb, grid, keys, cache, out, json
def save(df,filename):
    df.to_csv(out/filename,index=False,encoding='utf-8-sig',float_format='%.10f')
def get(i):
    return json.loads((cache/f'{int(i):03d}.json').read_text())
def measure(y,z):
    e=np.abs(z-y)
    return [e.mean(),np.median(e),np.quantile(e,.90),np.mean(e<=30+1e-8),int(sum(e<=30+1e-8))]
def intervals(absolute,group):
    # Same paired resamples for both models, retain session-weighting.
    by=absolute.groupby(group).sum().to_numpy()
    rng=np.random.default_rng(c.seed)
    r=np.vstack([by[rng.integers(0,len(by),size=(100,len(by)))].sum(axis=1) for _ in range(30)])
    delta=r[:,0]-r[:,1]
    stat=np.column_stack((delta/r[:,2],100*delta/r[:,0],(r[:,4]-r[:,3])/r[:,2]*100))
    return np.quantile(stat,[.025,.975],axis=0).T.flatten().tolist()
def run():
    opt=json.loads((out/'selected.json').read_text())
    table=pd.read_csv(out/'validation_search.csv')
    assert len(table)==table.candidate.nunique()==480
    for i in range(len(grid)):
        item=get(i)
        assert item['version']==opt['version']
        assert grid[i]==tuple(item['params'][k] for k in keys)
        assert min(item['curve'])==item['row']['validation_mae']
    assert opt['row']['candidate']==table.iloc[0].candidate and opt['features']==c.features
    assert table.validation_mae.is_monotonic_increasing
    old=json.loads((c.P/'selected.json').read_text(encoding='utf8'))
    ref=grid.index(tuple(old['params'][k] for k in keys))
    assert abs(get(ref)['curve'][old['rounds']-1]-old['validation_mae'])<1.e-5
    print('Original configuration with new early stopping:',get(ref)['row'])
    print('Selected',opt['row'])
    save(pd.DataFrame(dict(round=range(1,2001),original_parameters=pd.Series(get(ref)['curve']).reindex(range(2000)),selected_parameters=pd.Series(get(opt['row']['candidate'])['curve']).reindex(range(2000)))), 'validation_curves.csv')
    records=[]
    for k in keys:
        m=table.groupby([x for x in keys if x!=k]).validation_mae
        for val,block in table.groupby(k):
            records.append(dict(parameter=k,value=val,configs=len(block),matched_wins=int((block.validation_mae==m.transform('min').loc[block.index]).sum()),min_mae=block.validation_mae.min(),median_mae=block.validation_mae.median(),median_best_round=block.best_round.median(),reached_limit=(block.rounds_run==2000).sum(),best_at_limit=(block.best_round==2000).sum()))
    save(pd.DataFrame(records),'parameter_summary.csv')
    a,b=c.prepare()
    n=int(opt['row']['best_round'])
    par={**opt['params'],'num_threads':5}
    valmodel=lgb.train(par,c.dataset(a),n)
    val_pred=valmodel.predict(b[c.features],num_threads=5)
    val_actual=np.abs(val_pred-b.y.to_numpy()).mean()
    assert abs(val_actual-opt['row']['validation_mae'])<1e-5
    vp=pd.read_csv(c.P/'validation_predictions.csv')
    assert np.array_equal(vp.row,b.row)
    vp['selected']=val_pred
    save(vp,'validation_predictions.csv')
    extra=pd.concat([c.make(g,c.tr[c.tr.End<at]) for at,g in c.later.groupby(c.later.Start.dt.to_period('M').dt.to_timestamp())])
    fit=pd.concat([a,b,extra]).sort_values('row')
    hist=c.d[c.d.End<c.t2].copy()
    test=c.make(c.te,hist)
    assert len(fit)==65494 and set(fit.index)==set(hist.index) and len(test)==7280
    assert fit.End.max()<test.Start.min() and not fit.index.intersection(test.index).size
    model=lgb.train(par,c.dataset(fit),n)
    assert model.current_iteration()==n
    (out/'refit_model.txt').write_bytes(model.model_to_string().encode('utf8'))
    frame=pd.read_csv(c.P/'test_predictions.csv')
    assert np.array_equal(frame.row,test.row) and np.array_equal(frame.ChargerID,test.ChargerID)
    np.testing.assert_allclose(frame.y,test.y,rtol=0,atol=1e-8)
    original=lgb.Booster(model_str=(c.P/'lightgbm_C.txt').read_text(encoding='utf8'))
    fr=frame[['row','ChargerID','ChargerType','Start','known','y','type','rf']].copy()
    fr.y=test.y.values
    fr['original']=original.predict(test[c.features],num_threads=5)
    np.testing.assert_allclose(frame.C,fr.original,rtol=0,atol=1e-8)
    fr['selected']=model.predict(test[c.features],num_threads=5)
    save(fr,'test_comparison.csv')
    rows=[];stats=[]
    for label,x in [('all',fr),('fast',fr[fr.ChargerType==1]),('slow',fr[fr.ChargerType==0]),('slow_member',fr[(fr.known==1)&(fr.ChargerType==0)]),('slow_ID0',fr[(fr.known==0)&(fr.ChargerType==0)])]:
        for k in ['original','selected','type','rf']:
            rows.append([label,k,len(x),*measure(x.y,x[k])])
        for k in (['original','type','rf'] if label=='all' else ['original']):
            before=abs(x[k]-x.y);after=abs(x.selected-x.y)
            z=pd.DataFrame(dict(before=before,after=after,n=1,hit_before=(before<=30+1e-8).astype(int),hit_after=(after<=30+1e-8).astype(int)))
            stats.append([label,k,x.ChargerID.nunique(),before.mean()-after.mean(),100*(1-after.mean()/before.mean()),100*(z.hit_after.mean()-z.hit_before.mean()),*intervals(z,x.ChargerID)])
    m=pd.DataFrame(rows,columns=['group','model','n','MAE','MedAE','P90','within30','hits30'])
    ci=pd.DataFrame(stats,columns=['group','compared_to','devices','MAE_reduction_minutes','MAE_reduction_pct','hit_gain_pp','min_lo','min_hi','pct_lo','pct_hi','pp_lo','pp_hi'])
    save(m,'scores.csv');save(ci,'paired_intervals.csv')
    print('Validation MAE from refit:',val_actual)
    print(m.round(5).to_string(index=False));print(ci.round(5).to_string(index=False))
if __name__=='__main__':run()
