# 充电连接时长预测 · 课堂主模型

## 使用方法

将实验包解压，保留 LightGBM_811_C 和 复现 两个同级目录。在依赖已安装的 Python 环境中进入 LightGBM_811_C 后执行 `python compare.py`。Python 3.12 和 requirements.txt 中的依赖版本已验证。脚本使用相对路径，可优先使用项目 tmp/ev_model_lib 中的依赖。原始数据文件由 common.py 校验 MD5。

主模型文件为 lightgbm_C.txt，输入列名和顺序见 selected.json。compare.py 从原始数据重建 44 项特征、重新拟合，核对保存模型对全部 7,280 条测试连接的预测，输出基线、其他学习算法、分组与消融实验。tune.py 可选，仅用于开展新的参数搜索，写入 optional_search.csv 和 optional_parameters.json，不改动课堂模型。

## 模型与时间规则

每行是一笔连接。使用完整日期时间之差计算分钟，去除全行重复和非正时长。72,796 条记录按接入时间划分，两个分界为 2022 年 7 月 30 日 19:31:17 和 8 月 27 日 17:17:11。初训、验证计分、最终拟合、最终测试分别为 58,205、7,258、65,494、7,280 条。训练期使用当月开始前已结束的历史，验证和测试按各自起点冻结历史。进入拟合的标签必须已于对应时点前可知。

基础 9 项包括快慢充、场所、分钟、日内正弦与余弦、星期、周末、会员标记、设备公司。另有四组用户历史和三组设备历史，各计算连接数、时长中位数、均值、最近时长和样本标准差。正编号使用账号历史，编号 0 使用其他同编号记录形成的群体历史。用户分组为同类型、同类型同场所、同桩、同类型同四小时时段。设备分组为同桩、同桩同时段、同桩且周末标记相同。无匹配则保留缺失，只有一笔时没有样本标准差。编号本身不作为数值输入。0 是共享标记，不能把群体次数解释为一个人的使用次数。

固定使用先前通过验证确定的训练配置，未对群体编码重新调参。目标为 L1，542 轮，学习率 0.075，最多 48 叶，每叶至少 100 条，验证 MAE 77.2556 分钟。该测试期曾用于探索比较，结果属于回顾性分析，不能视为全新独立盲测。推荐用未查看的新月份复验。

## 结果

主模型在全部测试连接上的 MAE 为 76.74 分钟，MedAE 为 38.87 分钟，误差不超过 30 分钟的有 3,199 条，占 43.94%。快充 MAE 12.67 分钟，慢充 MAE 97.30 分钟。相对快慢充中位数基线，平均少错 16.82 分钟。按测试设备配对自助抽样 3,000 次，95% 区间为 13.94 至 19.87 分钟，未覆盖模型重训、模型选择及跨设备会员相关性的全部波动。

- scores.csv 和 intervals.csv 分别给出各组指标及对照方法 MAE 减去主模型 MAE 的区间，比例以小数存储。
- test_predictions.csv 的 C 列为主模型预测，row 对应原始 CSV 含表头行号。validation_predictions.csv 记录验证结果。apartment_cases.csv 的第 8075 号原始行用于第 6 页的演示。
- 对照名称中 type、site、scene 为按设备类型、再按场所、再按四小时时段取中位数。后两项不足 50 条回退类型。pileMedian 在单桩满 10 条时用单桩中位数，否则用类型。personal 要求正编号同类型满 5 条，否则回退场景。hierarchy 使用正编号与设备的分层匹配。ridge、single、rf 依次为岭回归、单棵回归树和随机森林。
- basic、device、user 分别为保留接入特征、再加设备历史、再加用户历史。user 包含正编号个人和共享编号群体历史。
- evaluation.json 汇总对照参数验证结果及课堂图表数据，importance.csv 为模型内部的特征分裂统计。membership.csv 和 boundary_audit.csv 记录时间归组。

## 数据来源

Baek, K., Lee, E. & Kim, J. A dataset for multi-faceted analysis of electric vehicle charging transactions. Scientific Data 11, 262 (2024). https://doi.org/10.1038/s41597-024-02942-9

Lee, E., Baek, K. & Kim, J. (2023). Figshare v1. https://doi.org/10.6084/m9.figshare.22495141.v1 。ChargingRecords.csv 沿用原始文件，按 CC BY 4.0 许可使用，清洗、特征与预测为衍生分析。https://creativecommons.org/licenses/by/4.0/
