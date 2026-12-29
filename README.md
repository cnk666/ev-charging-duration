# 车辆接入时能预测充电桩占用多久？

2026 秋《基于 Python 的问题解析》期末项目。以接入至断开之间的分钟数为目标，比较中位数规则、岭回归、回归树、随机森林和 LightGBM。保留原研究 44 列输入、542 轮主模型和 0 号群体历史。测试期曾用于前期探索，结果用于回顾性分析。

## 主要结果

按接入时间划分的 7,280 笔测试记录中，类型中位数、随机森林和 LightGBM 的平均绝对误差分别为 93.56、78.96 和 76.74 分钟。主模型有 3,199 笔绝对误差不超过半小时。快充的半小时内命中率为 91.24%，慢充为 28.76%。

[模型比较](LightGBM_811_C/scores.csv) · [44 项逐列消融](逐项特征消融_542轮/逐列消融.csv) · [16 项成组消融](逐项特征消融_542轮/成组消融.csv) · [480 组验证结果](LightGBM_811_C_480/480组验证结果.csv)

## 本地复现

首次运行需联网获取公开 CSV。仓库不包含具名提交件，report.py 默认生成不含个人信息的报告。

已验证 Windows x64、Python 3.12.14。需要 LightGBM 支持的 OpenMP 环境。依赖锁定在 requirements.txt，包括 NumPy 2.3.5、pandas 3.0.1、LightGBM 4.6.0、SciPy 1.15.3、Pillow 13.0.0 和 ReportLab 4.4.9。解压后在本目录运行，不使用 Python 的 -O 参数。

    python -m pip install -r requirements.txt
    python run.py
    python report.py

前两步负责实验，最后一步在 Windows 上用微软雅黑和 Consolas 生成 output/pdf 下的 13 页中文报告。脚本可传入 --repo 并在其后填写已发布的完整 GitHub 仓库网址。正文和数字说明针对当前版本，变更实验后需同步核对。脚本会覆盖本项目内同名统计输出及 PDF。

run.py 依次校验原表、训练原模型和算法对照、按桩配对抽样、从 480 份逐轮验证日志重新排名、拟合入选配置、生成诊断、重训 0 号 A 与 fill20、按保存的消融预测重新计算全部区间。check.py 独立核对标签、测试行号、消融结论和配置异常。最后一行应为 PASS。

- python run.py --retrain-ablation 会从头训练验证与测试两套各 61 个模型。默认并行 3 组，可通过 ABL_JOBS 调节。
- python run.py --full 会在新的 LightGBM_811_C_480_fresh 目录重新搜索 480 组，之后可断点续跑。默认 GRID_JOBS 为 4。可与 --retrain-ablation 同用。
- python LightGBM_811/tune.py 单独重跑早期 0 号历史留空的首轮搜索。参数来源见 LightGBM_811/validation_search.csv。不要用这个版本替换 LightGBM_811_C。
- 480 组日志核对两个 Python 源文件的原始字节。请保留 .gitattributes 以免 Git 自动修改换行符。若原始文件缺少，复现/download.py 会按固定版本下载。

## 数据来源

Lee E, Baek K, Kim J (2023). [Figshare v1](https://doi.org/10.6084/m9.figshare.22495141.v1)。Baek K, Lee E, Kim J (2024). [A dataset for multi-faceted analysis of electric vehicle charging transactions](https://doi.org/10.1038/s41597-024-02942-9). Scientific Data 11, 262. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

复现/download.py 自动下载原表到复现/data/ChargingRecords.csv，MD5 为 09522f5d04d44a18548ac82c2b993663。清洗、聚合、模型、图表及误差分析为衍生工作。去重并去掉非正时长后剩 72,796 笔。按接入时间切分，使用标签时须已结束。初训与验证分别为 58,205 和 7,258 笔，最终拟合与测试分别为 65,494 和 7,280 笔。

## 按报告定位

| 页码 | 文件及核验方法 |
|---|---|
| 1–5 | LightGBM_811_C/common.py 负责时间边界和特征。diagnostics.py 输出 quantiles、places、slots、monthly 等统计。 |
| 6 | cohort.py 的 CohortExperiment 实现群体历史对照。check.py 测试文件缺失、JSON 损坏、配置错误。 |
| 7–8 | LightGBM_811_C/compare.py、scores.csv、intervals.csv。对 test_predictions.csv 的 C 与 y 求绝对差后取均值为 76.73858653，误差不超过半小时的有 3,199 条。row 是含表头行号。 |
| 9 | 零号用户处理依据/comparison.csv 保留原研究四方案汇总。cohort.py 从头核对 A、fill20，结果为 recheck.csv。B 和 fill5 为历史结果，未附这两种方案的训练程序。 |
| 10 | LightGBM_811_C_480 下的 validation_search.csv、validation_curves.csv、paired_intervals.csv。候选 82 的 1,364 轮仅用于敏感性分析。 |
| 11–12 | 逐项特征消融_542轮/ablate.py 生成逐列消融.csv、成组消融.csv 和 validation_all、test_all。正值表示删除后 MAE 增大，单项区间与全部 60 项同时区间分列。 |
| 13 | diagnostics.csv 中 seen 和 new 代表测试前有无已结束的同桩历史。 |

设备重抽样按充电桩整体抽取 3,000 次，每次用抽得的总连接数计算平均。固定模型的区间未涵盖训练、选参和跨月漂移的不确定性。随机种子 20261215。
