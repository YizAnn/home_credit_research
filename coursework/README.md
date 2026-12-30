# 信用资料与还款困难预测

《基于 Python 的问题解析与实践》课程研究的代码、实验结果及图表资料。

本研究利用 Kaggle Home Credit Default Risk 的申请与历史信贷资料，比较不同来源的信用信息及逻辑回归、随机森林和 LightGBM 的预测表现。带标签样本按 80:20 分层随机划分，开发集为 246,008 笔申请，留出集为 61,503 笔。开发集采用固定五折交叉验证选择参数。

| 模型（完整信息集） | ROC-AUC | AP | Brier Score |
|---|---:|---:|---:|
| 逻辑回归 | 0.7594 | 0.2396 | 0.0679 |
| 随机森林 | 0.7443 | 0.2311 | 0.0694 |
| LightGBM | 0.7723 | 0.2684 | 0.0667 |

固定 LightGBM 参数时，加入外部评分使历史留出集 AUC 由 0.6737 提高到 0.7460，继续加入历史信用资料后达到 0.7723。以上均为已有研究的评价结果；该留出集已经使用过，不构成新的独立检验。本目录不包含主页所述的后续嵌套交叉验证研究。

## 如何阅读

- [实验结果](results/README.md)：交叉验证、参数比较、历史评价、概率校准、变量组删除及敏感性分析。
- [数据与复现](REPRODUCE.md)：下载数据、重建开发特征和运行原交叉验证程序。
- [绘图](plots/README.md)：使用已公布的聚合统计重绘论文图表。
- [实现代码](src/)：申请数据清洗、历史记录聚合、模型训练和统计评价。
- [测试](tests/)：使用人工小样本检查代码行为。

## 快速运行

在本项目的 `coursework` 目录执行（原研究使用 Python 3.13.5）：

```bash
python main.py verify
python -m venv .venv
# 激活虚拟环境后：
python -m pip install -r requirements.txt
python main.py test
python main.py demo --out ../home_credit_demo
```

第一条命令只核对文件 SHA-256，不依赖第三方库。测试及演示使用人工构造的数据，演示指标不属于论文实验结果。完整真实数据复现见上面的说明。

## 代码结构

| 文件 | 主要内容 |
|---|---|
| `src/data_exploration.py` | 分层划分、开发集统计 |
| `src/applicant_features.py` | 申请资料清洗、特征构造及历史汇总 |
| `src/credit_history.py` | 分块读取、历史资料关联、时间窗口与行为统计 |
| `src/model_comparison.py` | 折内预处理、三种模型与评价指标 |
| `src/model_selection.py` | 候选参数比较、统一参数下的信息集比较 |
| `src/model_diagnostics.py` | 概率校准、变量组删除及 SHAP |
| `src/feature_sensitivity.py` | 时间、金额和支付记录定义的敏感性分析 |
| `src/historical_evaluation.py` | 历史评价实现，包括加权配对 Bootstrap（仅供查阅） |

源码来自最终审查通过的冻结课程研究，重新命名模块和修正导入路径，未改变算法和参数。为保持原配置和样本指纹的对应关系，`configs/`、`outputs/` 仍使用历史文件名。公开版本不包含原始竞赛资料、逐申请特征及预测、模型权重；历史评价的命令行入口已关闭。

数据来源：[Home Credit Default Risk（Kaggle）](https://www.kaggle.com/competitions/home-credit-default-risk/data)。请遵守竞赛的数据使用规则。
