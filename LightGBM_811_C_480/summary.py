"""Summarize locked validation and test results for classroom discussion."""
from evaluate import get,save
from search import out,pd,np,c,keys,json
g=pd.read_csv(out/'validation_search.csv')
val=pd.read_csv(out/'validation_predictions.csv')
test=pd.read_csv(out/'scores.csv')
it=pd.read_csv(out/'paired_intervals.csv')
par=pd.read_csv(out/'parameter_summary.csv')
orig=json.loads((c.P/'selected.json').read_text(encoding='utf8'))
previous=orig['validation_mae']
assert abs((val.y-val.C).abs().mean()-previous)<1e-6
assert len(g)==480
assert set(g.candidate)==set(range(480))
ma800=[]
for i in g.candidate:
    v=get(i)['curve']
    ma800.append(min(v[:800]))
g['mae_800']=ma800
g['gain_extra']=g.mae_800-g.validation_mae
g['rank']=np.arange(len(g))+1
g['final_status']=np.where(g.rounds_run==2000,'到达轮数上限','验证早停')
g['compared_to_542']=previous-g.validation_mae
nms=dict(rank='排名',candidate='配置编号',learning_rate='学习率',num_leaves='最大叶子数',min_data_in_leaf='最小叶子样本数',feature_fraction='特征比例',lambda_l2='L2系数',best_round='最佳轮数',rounds_run='实际训练轮数',final_status='停止条件',validation_mae='验证MAE（分钟）',compared_to_542='相对原542轮验证MAE减少（分钟）',mae_800='前800轮内最佳验证MAE',gain_extra='放宽至2000轮的验证收益（分钟）')
save(g[list(nms)].rename(columns=nms),'480组验证结果.csv')
summary=g.groupby('learning_rate').agg(configs=('candidate','size'),beyond800=('best_round',lambda q:(q>800).sum()),median_round=('best_round','median'),mean_gain=('gain_extra','mean'),max_gain=('gain_extra','max'),min_mae=('validation_mae','min'),median_mae=('validation_mae','median'))
print(summary.to_string());print(par.to_string(index=False))
print('best at 800',g.loc[g.mae_800.idxmin()].to_dict())
print('close',sum(g.validation_mae-g.validation_mae.min()<=.1))
table=g.iloc[0]; old=g[g.candidate==201].iloc[0]; ci=it.iloc[0]; scores=test[test.group=='all'].set_index('model')
assert ci.compared_to=='original'
def rd(x):
    return f'{x:.4f}'
def showrow(d):
    return f"| {int(d.candidate)} | {d.learning_rate:g} | {int(d.num_leaves)} | {int(d.min_data_in_leaf)} | {d.feature_fraction:g} | {d.lambda_l2:g} | {int(d.best_round)} | {d.validation_mae:.4f} |"
def interval(a,b):
    return f'[{a:.3f}, {b:.3f}]'
diff=ci.MAE_reduction_minutes
mark='减少' if diff>=0 else '增加'
lines=['# 充电连接时长预测的第二轮参数搜索','',
f'验证集选中第 {int(table.candidate)} 号配置，最佳轮数为 {int(table.best_round)}。与课上展示的 542 轮模型相比，验证 MAE 减少了 {(previous-table.validation_mae)*60:.1f} 秒。重新拟合后，测试 MAE {mark}了 {abs(diff)*60:.1f} 秒。','',
'## 选择过程','',
'保留 44 个特征，编号 0 使用同组匿名历史。按接入时间顺序划分数据，训练历史按月初冻结，验证与测试历史按各自起点冻结。训练和验证分别使用 58,205 和 7,258 条可计分记录。验证集从 2022 年 7 月 30 日 19:31:17 开始，测试集从 2022 年 8 月 27 日 17:17:11 开始。','',
'搜索 5 个学习率、4 个最大叶子数、4 个最小叶子样本数、2 个特征比例和 3 个 L2 系数的全部组合。每组最多训练 2,000 轮，连续 100 轮验证 MAE 未改善则停止。先按最低验证 MAE 排名，平局时依次优先较少轮数和较小编号。','',
f'沿用原超参数，仅重选轮数时，在第 {int(old.best_round)} 轮得到 {old.validation_mae:.4f} 分钟，原 542 轮为 {previous:.4f} 分钟。共 {sum(g.best_round>800)} 组在 800 轮后才达到自己的最佳验证表现。相同早停规则下，限制在前 800 轮时的全网格最低 MAE 为 {g.mae_800.min():.4f} 分钟，放宽到 2,000 轮后为 {table.validation_mae:.4f} 分钟。','',
'## 验证集前五名','',
'| 编号 | 学习率 | 叶子上限 | 最小叶子样本数 | 特征比例 | L2 | 最佳轮数 | 验证 MAE（分钟） |','|---|---:|---:|---:|---:|---:|---:|---:|',
*[showrow(d) for _,d in g.head().iterrows()],'','![验证误差分布](validation_grid.png)','','![训练曲线](validation_curves.png)','','## 测试集复核','',
'锁定第一名后，在测试开始前已经结束的 65,494 条记录上重新拟合。仅将这一个候选模型用于测试。下表中每一行都在相同的连接记录上比较。','',
'| 分组 | 连接数 | 原 MAE | 新 MAE | 原半小时内占比 | 新半小时内占比 |','|---|---:|---:|---:|---:|---:|']
for k,label in [('all','全部'),('fast','快充'),('slow','慢充'),('slow_member','可识别会员慢充'),('slow_ID0','匿名慢充')]:
    pair=test[test.group==k].set_index('model')
    o=pair.loc['original'];n=pair.loc['selected']
    lines.append(f'| {label} | {int(o.n):,} | {o.MAE:.3f} | {n.MAE:.3f} | {o.within30:.2%} | {n.within30:.2%} |')
lines+=['',f'按原 MAE 减去新 MAE 计算改善量，正值表示新配置更好。整体差值为 {diff:.3f} 分钟，按 1,117 台设备配对重抽 3,000 次得到的 95% 百分位区间为 {interval(ci.min_lo,ci.min_hi)} 分钟。相对降幅为 {ci.MAE_reduction_pct:.3f}%，95% 区间为 {interval(ci.pct_lo,ci.pct_hi)}%。','',
'同一台桩的所有测试记录一起抽取，每次重算按连接次数加权的 MAE。区间只反映固定模型下测试设备抽样的波动。验证集经过多轮参数搜索，测试月份在本研究早期也曾用于探索。要判断新配置在未来月份是否更好，还需要独立时间段数据。','',
'## 复现','',
'保留本目录和相邻的 LightGBM_811_C、复现文件夹。使用原项目依赖，依次运行 search.py、evaluate.py、charts.py 和 summary.py。绘图使用 Pillow 和微软雅黑。缓存保留每组各轮验证 MAE。搜索阶段默认最多并行 12 组，每组单线程，最终复核使用原 5 线程设置。随机种子为 20261215。']
(out/'实验结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
