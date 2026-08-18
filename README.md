# Credit Line Prediction — 授信额度预测

基于机器学习的授信额度预测模型，使用多种算法对比优化。

## 算法

- 随机森林 (Random Forest)
- XGBoost
- LightGBM
- ExtraTrees
- 神经网络 (PyTorch MLP)
- Transformer
- 投票集成 (Voting Ensemble)

## 目录

- `*.py` — 各版本训练与预测脚本
- `results_*/` — 模型评估结果图表（特征重要性、准确率对比等）
- `credit_line_dataset/` — 数据字典与说明

## 依赖

Python 3.10+, pandas, numpy, scikit-learn, xgboost, lightgbm, torch