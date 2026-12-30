# 实证结果

下表所列 CSV 来源于论文采用的冻结研究。它们保留原始精度，正文则按四位小数等规则显示。A、B、C、D 依次为基础申请、加入外部评分、加入征信及历史申请、加入详细信用行为（累积关系）。LR00–LR02 和 GB00–GB02 对应逻辑回归与 LightGBM 的三组候选参数，详见配置文件。

| 文件 | 内容 |
|---|---|
| [cross_validation.csv](cross_validation.csv) | 三种固定配置模型在各信息集上的五折均值、标准差及折外评价 |
| [cross_validation_folds.csv](cross_validation_folds.csv) | 固定配置各验证折的预测指标 |
| [hyperparameter_comparison.csv](hyperparameter_comparison.csv) | 各候选参数的交叉验证汇总结果 |
| [selected_parameters.csv](selected_parameters.csv) | 按平均 AUC 选出的各信息集参数 |
| [fixed_lightgbm_information.csv](fixed_lightgbm_information.csv) | 统一 LightGBM 参数下四个信息集的预测表现 |
| [hyperparameter_folds.csv](hyperparameter_folds.csv) | 候选参数在各验证折的评价指标 |
| [calibration_comparison.csv](calibration_comparison.csv) | 开发集原始概率、Sigmoid 与保序校准比较 |
| [calibration_selection.csv](calibration_selection.csv) | 各模型的校准方案选择结果 |
| [source_removal.csv](source_removal.csv) | 从完整信息集中删除指定来源后的平均变化 |
| [source_removal_folds.csv](source_removal_folds.csv) | 逐来源删除的各折结果 |
| [shap_importance.csv](shap_importance.csv) | 各变量的平均绝对 SHAP 值 |
| [feature_sensitivity.csv](feature_sensitivity.csv) | 三种替代特征定义的预测表现 |
| [feature_sensitivity_folds.csv](feature_sensitivity_folds.csv) | 替代定义的各验证折结果 |
| [historical_model_metrics.csv](historical_model_metrics.csv) | 已有留出集各模型的排序、概率和前10%申请评价 |
| [historical_paired_bootstrap.csv](historical_paired_bootstrap.csv) | 模型与信息集差值及配对 Bootstrap 区间 |
| [historical_calibration_bins.csv](historical_calibration_bins.csv) | 留出集概率校准分组 |

开发集各折 AUC 的标准差反映折间波动。历史留出集的配对 Bootstrap 区间来自已经完成的固定预测评价，不能作为新的独立测试。原表保留运行时间等统计列以便溯源。
