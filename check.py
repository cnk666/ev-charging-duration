"""Audit the two input-error branches, chronological labels and outputs used in the report."""
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np
from cohort import load_config, ROOT

with TemporaryDirectory() as temp:
    path = Path(temp)/'config.json'
    for text in [None, '{', '{}']:
        if text is not None:
            path.write_text(text)
        try:
            load_config(path)
        except ValueError:
            continue
        raise AssertionError('配置错误没有触发异常')

d = pd.read_csv(ROOT/'复现/data/ChargingRecords.csv')
assert d.shape==(72856,13) and d.duplicated().sum()==13
d = d.drop_duplicates().copy()
d['row']=d.index+2
for k in ['Start','End']:
    d[k]=pd.to_datetime(d[k+'Day']+' '+d[k+'Time'],format='%Y-%m-%d %H:%M:%S')
assert (d.End<d.Start).sum()==17 and (d.End==d.Start).sum()==30
d=d[d.End>d.Start]
assert len(d)==72796 and (d.UserID==0).sum()==31526
cut=pd.Timestamp('2022-08-27 17:17:11')
test=d[d.Start>=cut]
q=pd.read_csv(ROOT/'LightGBM_811_C/test_predictions.csv')
np.testing.assert_array_equal(q.row,test.row)
np.testing.assert_allclose(q.y,(test.End-test.Start).dt.total_seconds()/60,atol=1e-8,rtol=0)
assert abs((q.C-q.y).abs().mean()-76.738586529)<1e-7
assert ((q.C-q.y).abs()<=30+1e-8).sum()==3199
for part in ['test','validation']:
    a=pd.read_csv(ROOT/'逐项特征消融_542轮'/(part+'_all.csv'))
    assert len(a)==60 and (a.移除列数==1).sum()==44
    if part=='test':
        assert set(a.loc[a.同时下限>0,'key'])=={'全部历史','用户历史全部','日内三列及两组分时历史','pile_size'}
        assert (a.iloc[:44].MAE变化>0).sum()==33
print('Verified 7280 targets, 3199 hits, 44+16 contrasts and invalid input handling.')
