# 实证结果

下表所列 CSV 来源于论文采用的冻结研究。它们保留原始精度，正文则按四位小数等规则显示。A、B、C、D 依次为基础申请、加入外部评分、加入征信及历史申请、加入详细信用行为（累积关系）。LR00–LR02 和 GB00–GB02 对应逻辑回归与 LightGBM 的三组候选参数，详见配置文件。

| 文件 | 内容 |
|---|---|
| [cross_validation.csv](cross_validation.csv) | 原研究阶段 3b/summary.csv |
| [cross_validation_folds.csv](cross_validation_folds.csv) | 原研究阶段 3b/fold_metrics.csv |
| [hyperparameter_comparison.csv](hyperparameter_comparison.csv) | 原研究阶段 4a/candidate_summary.csv |
| [selected_parameters.csv](selected_parameters.csv) | 原研究阶段 4a/winners.csv |
| [fixed_lightgbm_information.csv](fixed_lightgbm_information.csv) | 原研究阶段 4a/shared_lightgbm.csv |
| [hyperparameter_folds.csv](hyperparameter_folds.csv) | 原研究阶段 4a/fold_metrics.csv |
| [calibration_comparison.csv](calibration_comparison.csv) | 原研究阶段 4b/calibration_metrics.csv |
| [calibration_selection.csv](calibration_selection.csv) | 原研究阶段 4b/calibration_selection.csv |
| [source_removal.csv](source_removal.csv) | 原研究阶段 4b/ablation_summary.csv |
| [source_removal_folds.csv](source_removal_folds.csv) | 原研究阶段 4b/ablation_fold_metrics.csv |
| [shap_importance.csv](shap_importance.csv) | 原研究阶段 4b/shap_importance.csv |
| [feature_sensitivity.csv](feature_sensitivity.csv) | 原研究阶段 4c/sensitivity_summary.csv |
| [feature_sensitivity_folds.csv](feature_sensitivity_folds.csv) | 原研究阶段 4c/sensitivity_fold_metrics.csv |
| [historical_model_metrics.csv](historical_model_metrics.csv) | 原研究阶段 5/holdout_metrics.csv |
| [historical_paired_bootstrap.csv](historical_paired_bootstrap.csv) | 原研究阶段 5/paired_bootstrap.csv |
| [historical_calibration_bins.csv](historical_calibration_bins.csv) | 原研究阶段 5/calibration_bins.csv |

开发集各折 AUC 的标准差反映折间波动。历史留出集的配对 Bootstrap 区间来自已经完成的固定预测评价，不能作为新的独立测试。原表保留运行时间等统计列以便溯源。
