# Home Credit：风险排序与概率校准

本项目的课程报告所用代码、实验结果和图表复现说明见 [课程研究](coursework/)。该目录保留课程采用的原研究结果，与本页后续开发比较分开。

假设只能复核十分之一的申请，风险分能把多少阳性事件排进名单？如果同时要把模型输出当成概率，分数排得好还不够：一组预测风险为 20% 的申请，实际事件率也得在这个水平附近。

![同一历史留出集上的累计增益与十等频校准](figures/ranking-and-calibration.svg)

## 历史留出集

基于 Kaggle Home Credit Default Risk 数据，历史路线用 122 项特征比较梯度提升、逻辑回归和随机森林。带标签的 307,511 条申请沿用固定的随机划分：开发集 246,008 条，留出集 61,503 条，其中 4,965 条为阳性。历史信贷和还款信息汇总到申请层面。

| 模型 | ROC-AUC | AP |
|---|---:|---:|
| 梯度提升 | 0.7723 | 0.2684 |
| 逻辑回归 | 0.7594 | 0.2396 |
| 随机森林 | 0.7443 | 0.2311 |

梯度提升将 **36.52%** 的阳性排入名义前 **10%** 的复核名单。这个数不是通过率、准确率或收益。右图是同一批申请的原历史十等频校准图：横轴是组内平均预测概率，纵轴是实际事件率。靠近对角线说明分组平均值接近，不代表每个个体的概率都准确。

历史预测经过受控复现，在冻结容差内核验通过，不是恢复了遗失的原始逐申请预测。已查看过的随机留出集不能重新算成一次独立测试，也不证明跨期泛化。

## 后续开发是另一套比较

后续嵌套交叉验证中，LightGBM 与 XGBoost 的平均 AUC 分别为 **0.78517** 和 **0.78506**；XGBoost 的平均 Log Loss 略低（**0.23771** 对 **0.23776**）。这是开发期比较，不是对上表历史留出集的提升。排序和概率质量是两个目标，差异也不支持宣称哪一个模型全面胜出。

## 继续读

- [研究设计和结果口径](method.md)
- [历史累计增益](data/cumulative_gains.csv) · [十等频校准](data/historical_calibration_bins.csv) · [历史 AUC/AP](data/historical_auc_ap.csv) · [开发期对照](data/development_cv.csv)
- `python3 scripts/draw_figures.py` 从聚合表重画图；`python3 examples/same_ranking.py` 用六条人工申请说明：严格单调变换可以保留排序，却改变 Log Loss。

数据由 [Kaggle Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) 发布。主页展示部分包含聚合结果、研究说明和合成示例；课程目录另提供研究源码及复现方法。整个仓库均不公开原始竞赛数据、申请级预测、真实标签、模型权重或个人信息。本项目是离线课程研究，不是授信系统。

**English summary.** An offline Home Credit study separating prioritization from probability quality. The historical random holdout is distinguished from later nested development cross-validation. The coursework directory also provides the original research implementation, aggregate results and instructions for reproducing development experiments. No applicant-level data or fitted model artifacts are distributed.
