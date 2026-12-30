# 真实数据复现说明

以下方法用于在自己的计算机上重建论文的开发数据和交叉验证结果。只需核对论文数值时，直接阅读 results/ 或运行 python main.py verify，不需要下载数据。

## 1. 数据与环境

从赛事来源获取数据后，放入工程之外的独立目录。原归档使用以下8份文件：

| 文件 | 用途 |
|---|---|
| `application_train.csv` | 申请资料、目标标签 |
| `HomeCredit_columns_description.csv` | 字段说明 |
| `bureau.csv` | 征信记录 |
| `previous_application.csv` | 历史申请 |
| `POS_CASH_balance.csv` | POS与现金贷款月度记录 |
| `credit_card_balance.csv` | 信用卡月度记录 |
| `bureau_balance.csv` | 征信月度状态 |
| `installments_payments.zip` | 分期还款记录（ZIP 内同名 CSV） |

原字节 SHA-256 分别位于 `outputs/phase2a_audit.json`、`outputs/phase2b_audit.json` 的 `source_sha256`。分期原件为 ZIP；解压后的 CSV 即使数据等价，也不是历史原件字节，不能直接宣称通过原件哈希核验。Python 3.13.5，`requirements.txt` 固定主要直接依赖。使用新环境时先 `python main.py test`。

## 2. 重建开发特征（显式授权才执行）

下列命令在新建、独立的工作目录保存结果，不能覆盖历史 `outputs/`。原构造代码要读取全申请表的 ID 和标签以重建冻结分层划分；它不对真实留出集做 EDA、拟合或预测。如果希望最大限度避免进一步读取原申请表，则使用先前冻结的私有开发集矩阵，直接做字节核验即可。

```powershell
# 替换为你自己的绝对路径；新输出目录必须与原工程、原数据分离。
$raw = 'D:\credit_private\raw'
$work = 'D:\credit_private\rebuild_01'
python src/credit_history.py --data-dir "$raw" --manifest outputs/phase1_split_manifest.json --phase2a-audit outputs/phase2a_audit.json --phase2a-groups outputs/feature_groups.json --out "$work\audit" --local-features "$work\development.csv"
python main.py check-development --features "$work\development.csv"
```

历史资料处理程序使用40万行分块、12个申请分区。构造前须检查原文件存在与指纹，留足临时空间；运行结束核验冻结 CSV SHA-256 `24dc85187805b8c0b7ad68e3f6f32f8df876339e638091d8fc294cedf4f081e1`，特征顺序、样本成员及五折指纹见原清单。若不一致，停止并报告，勿改规则来追求一致。矩阵含 ID、TARGET，只能私有保存。该命令未在本轮真实数据上执行。

## 3. 开发集实验（历史原方法，仅在明确需要时复现）

在同一冻结开发集上，按 `model_comparison.py` 原配置比较固定基准，`model_selection.py` 原有限候选规则选择超参数，随后 `model_diagnostics.py` 做已登记的诊断。须使用独立新输出目录，保持所有原实验记录。示例命令：

```powershell
$env:OPENBLAS_NUM_THREADS = '3'
$env:OMP_NUM_THREADS = '3'
$env:MKL_NUM_THREADS = '3'
python src/model_comparison.py --features "$work\development.csv" --manifest outputs/phase1_split_manifest.json --groups outputs/feature_groups_abcd.json --data-dir "$raw" --out "$work\baselines"
python src/model_selection.py --features "$work\development.csv" --manifest outputs/phase1_split_manifest.json --groups outputs/feature_groups_abcd.json --config configs/phase4a.json --baseline "$work\baselines" --data-dir "$raw" --out "$work\tuning"
python src/model_diagnostics.py --features "$work\development.csv" --manifest outputs/phase1_split_manifest.json --groups outputs/feature_groups_abcd.json --config configs/phase4b.json --previous "$work\tuning" --out "$work\diagnostics"
# 如需复现论文中的三种特征定义比较：
python src/feature_sensitivity.py --data-dir "$raw" --manifest outputs/phase1_split_manifest.json --groups outputs/feature_groups_abcd.json --previous "$work\diagnostics" --out "$work\sensitivity" --private-dir "$work\sensitivity_private"
```

检查每次输出的 failures、成功折数和候选完整性；失败不得用部分结果代替完整比较。原程序包含 assert 型研究门禁，勿用 `python -O`。文件中的实验配置沿用原研究，模块名改为便于阅读的英文名称。跨系统版本相同不保证逐位数值一致。

## 4. 历史留出集与 SHAP

不提供自动重跑留出集的主入口。`historical_evaluation.py` 是历史评价源码，公开版本关闭了直接执行入口，只保留原评价函数供阅读。原评价表、配对区间、曲线坐标和校准分组见 results/ 及 plots/results/data/。

历史预测的受控复现已完成，不应为重新绘图再次拟合或预测。SHAP 图使用此前已验收的开发集第0折复现数组，绘图使用既有贡献分布的图像和汇总值；行级数组不随工程发布。
