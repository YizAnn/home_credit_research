# 论文绘图

各脚本读取目录中的聚合结果，生成 PDF 和 PNG，无需原始信贷数据或模型权重。在课程目录运行：

```bash
python plots/eda/draw.py
python plots/structure/draw.py
python plots/results/draw.py --out plots/results/figures
```

安装宋体（SimSun）和 Times New Roman 可得到与论文一致的字体。Linux 可使用思源宋体或 Noto Serif CJK SC，英文使用 Liberation Serif；结果图如缺少指定字体，需在命令后加 `--allow-fallback`。图形尺寸与排版可能因平台字体而略有变化。

SHAP 分布图使用此前已验收的分布图像及汇总贡献值，不包含逐申请 SHAP 数组；重新绘制不需要重新训练模型。KDE 坐标和其他 EDA 统计均来自冻结开发集。

图形默认保存到各脚本附近的 figures/ 目录，EDA 脚本还会生成组图预览。绘图原始统计口径不随字体调整而改变。
