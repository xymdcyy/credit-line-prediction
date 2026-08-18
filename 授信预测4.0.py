# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from xgboost import XGBRegressor
from sklearn.neural_network import MLPRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error,
    mean_absolute_percentage_error, median_absolute_error, max_error,
    explained_variance_score, make_scorer
)
from sklearn.pipeline import Pipeline
import joblib
import matplotlib
from tabulate import tabulate
import optuna
from optuna.samplers import TPESampler
import ast
import warnings
warnings.filterwarnings("ignore")

# ==============================
# 基础显示设置（中文）
# ==============================
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# ==============================
# 读取数据
# ==============================
df = pd.read_excel('credit_line_dataset/credit_line_data.xlsx', sheet_name='Sheet1')

# ==============================
# 高级数据预处理
# ==============================
def advanced_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 日期派生
    df['application_date'] = pd.to_datetime(df['application_date'])
    df['application_year'] = df['application_date'].dt.year
    df['application_month'] = df['application_date'].dt.month
    df['application_weekday'] = df['application_date'].dt.weekday

    # 解析产品线比例为数值列
    product_cols = ['空调', '智屏', '白家电', '门锁']
    for col in product_cols:
        df[f'prod_ratio_{col}'] = df['product_line_ratio'].apply(
            lambda x: ast.literal_eval(x).get(col, 0)
        )

    # 显式交互与复合特征
    df['is_peak_season'] = df['application_month'].between(5, 8).astype(int)
    df['ac_peak'] = ((df['is_peak_season'] == 1) & (df['prod_ratio_空调'] >= 0.5)).astype(int)
    df['sales_stability'] = df['last_month_sales'] / (1 + np.abs(df['sales_growth_3m']))
    df['financial_leverage'] = df['debt_to_assets'] * df['current_ratio']

    # 保留类别原始列：channel_type, credit_rating, region, reconciliation_status
    # 删除仅用于显示/不可直接喂模的列
    drop_cols = [
        'client_id', 'application_date', 'product_line',
        'product_line_ratio', 'credit_line_category'
    ]
    df = df.drop(columns=drop_cols)

    # 确保类别列为字符串类型
    for c in ['channel_type', 'credit_rating', 'region', 'reconciliation_status']:
        df[c] = df[c].astype(str)

    return df

print("正在预处理数据...")
df = advanced_preprocessing(df)

# ==============================
# 特征与目标（使用 log 目标训练）
# ==============================
EPS = 1e-6
y_raw = df['credit_line'].astype(float).values            # 原始额度（用于评估/报表）
y = np.log1p(df['credit_line'].astype(float).values)      # 训练目标：log1p
X = df.drop(columns=['credit_line'])

# 划分（同时返回索引便于取原始 y）
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, np.arange(len(df)), test_size=0.2, random_state=42
)
y_test_raw = y_raw[idx_test]

# ==============================
# 列定义与两套前处理
# ==============================
categorical_features = ['region', 'reconciliation_status', 'channel_type', 'credit_rating']
numeric_features = [c for c in X.columns if c not in categorical_features]

# 树模型：数值直通，类别 OneHot（不标准化）
preprocessor_tree = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
    ],
    remainder='drop'
)

# 神经网络：数值标准化 + 类别 OneHot
preprocessor_mlp = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
    ],
    remainder='drop'
)

# ==============================
# 模型定义（与原参数保持一致）
# ==============================
models = {
    "随机森林": RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        n_jobs=-1,
        random_state=42
    ),
    "XGBoost": XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42
    ),
    "神经网络": MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        alpha=0.001,
        batch_size=64,
        max_iter=500,
        early_stopping=True,
        random_state=42
    ),
    "LightGBM": LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42
    ),
    "CatBoost": CatBoostRegressor(
        iterations=500,
        learning_rate=0.05,
        depth=8,
        l2_leaf_reg=3,
        random_strength=1,
        verbose=False,
        random_state=42
    ),
    "Stacking": StackingRegressor(
        estimators=[
            ('lgbm', LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=8, random_state=42)),
            ('xgb', XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=8, random_state=42)),
            ('catboost', CatBoostRegressor(iterations=300, learning_rate=0.05, depth=8, verbose=False, random_state=42))
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=5
    )
}

# ==============================
# 评估函数（基于原始额度）
# ==============================
def safe_mape(y_true, y_pred):
    denom = np.maximum(np.abs(y_true), EPS)
    return np.mean(np.abs(y_true - y_pred) / denom) * 100

def calculate_accuracy_metrics(y_true, y_pred):
    denom = np.maximum(np.abs(y_true), EPS)
    ape = np.abs((y_true - y_pred) / denom)
    return {
        '准确率(±5%)': (ape <= 0.05).mean(),
        '准确率(±10%)': (ape <= 0.10).mean(),
        '准确率(±15%)': (ape <= 0.15).mean(),
        '准确率(±20%)': (ape <= 0.20).mean(),
        '90%样本误差<': np.percentile(ape, 90) * 100,
        '75%样本误差<': np.percentile(ape, 75) * 100,
        '中位误差': np.median(ape) * 100,
    }

# ==============================
# 训练与评估
# ==============================
results = []
feature_importances = {}
original_pipelines = {}
original_predictions = {}

print("开始模型训练和评估...")
for name, model in models.items():
    print(f"\n正在训练 {name} 模型...")

    use_prep = preprocessor_mlp if name == "神经网络" else preprocessor_tree

    pipeline = Pipeline([
        ('preprocessor', use_prep),
        ('model', model)
    ])

    # 训练（目标是 log1p）
    pipeline.fit(X_train, y_train)

    # 存储原始管道
    original_pipelines[name] = pipeline

    # 预测并反变换
    y_pred_log = pipeline.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    original_predictions[name] = y_pred

    # 专业指标（基于原始额度）
    professional_metrics = {
        '模型': name,
        'MSE(↓)': mean_squared_error(y_test_raw, y_pred),
        'RMSE(↓)': np.sqrt(mean_squared_error(y_test_raw, y_pred)),
        'MAE(↓)': mean_absolute_error(y_test_raw, y_pred),
        'MedAE(↓)': median_absolute_error(y_test_raw, y_pred),
        'MaxError(↓)': max_error(y_test_raw, y_pred),
        'MAPE(↓)': safe_mape(y_test_raw, y_pred),
        'R²(↑)': r2_score(y_test_raw, y_pred),
        '解释方差(↑)': explained_variance_score(y_test_raw, y_pred)
    }

    # 业务准确率指标
    accuracy_metrics = calculate_accuracy_metrics(y_test_raw, y_pred)
    metrics = {**professional_metrics, **accuracy_metrics}
    results.append(metrics)

    # 特征重要性（树模型）
    if hasattr(model, 'feature_importances_'):
        try:
            # 拿到编码后的特征名
            prep = pipeline.named_steps['preprocessor']
            num_names = numeric_features
            cat_encoder = prep.named_transformers_['cat']
            cat_names = list(cat_encoder.get_feature_names_out(categorical_features))
            all_feature_names = list(num_names) + cat_names
            importances = pipeline.named_steps['model'].feature_importances_

            feature_importances[name] = pd.DataFrame({
                '特征': all_feature_names,
                '重要性': importances
            }).sort_values('重要性', ascending=False)
        except Exception as e:
            print(f"获取特征重要性失败: {str(e)}")

    print(f"{name} 模型评估完成")

# ==============================
# 结果视图与报告
# ==============================
results_df = pd.DataFrame(results)

leader_view = results_df[['模型', '准确率(±5%)', '准确率(±10%)', '准确率(±15%)', '90%样本误差<']].copy()
leader_view.sort_values('准确率(±15%)', ascending=False, inplace=True)
for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)']:
    leader_view[col] = leader_view[col].apply(lambda x: f"{x*100:.1f}%")
leader_view['90%样本误差<'] = leader_view['90%样本误差<'].apply(lambda x: f"{x:.1f}%")

tech_view = results_df.copy()
tech_view.sort_values('R²(↑)', ascending=False, inplace=True)

print("\n" + "="*100)
print("领导关注指标：模型准确率评估报告")
print("="*100)
print(tabulate(leader_view, headers='keys', tablefmt='pretty', showindex=False))

print("\n" + "="*100)
print("技术团队关注：完整模型评估报告")
print("="*100)
print(tabulate(tech_view, headers='keys', tablefmt='pretty', showindex=False))

def combined_score(row):
    accuracy_score = row['准确率(±15%)'] * 0.7
    r2_s = row['R²(↑)'] * 0.3
    return accuracy_score + r2_s

results_df['综合得分'] = results_df.apply(combined_score, axis=1)
results_df.sort_values('综合得分', ascending=False, inplace=True)
best_model_name = results_df.iloc[0]['模型']

print("\n" + "="*100)
print(f"基础模型评估：最佳模型为 {best_model_name}")
print("="*100)
print(f"综合得分: {results_df.iloc[0]['综合得分']:.4f}")
print(f"准确率(±15%): {results_df.iloc[0]['准确率(±15%)']*100:.1f}%")
print(f"R²: {results_df.iloc[0]['R²(↑)']:.4f}")

# ==============================
# Optuna 超参优化（对前三名）
# 目标：原始额度上的 MAE（更稳健）
# ==============================
print("\n" + "="*60)
print("开始执行 Optuna 超参数优化（前三名模型）...")
print("="*60)

top_three_models = results_df.head(3)['模型'].tolist()
print(f"将对以下前三名模型进行优化: {', '.join(top_three_models)}")

def mae_on_original_scorer(estimator, X_val, y_val_log):
    y_pred_log = estimator.predict(X_val)
    y_true = np.expm1(y_val_log)
    y_pred = np.expm1(y_pred_log)
    return -mean_absolute_error(y_true, y_pred)  # neg for maximize convention

scorer_neg_mae_original = make_scorer(
    lambda yt, yp: -mean_absolute_error(np.expm1(yt), np.expm1(yp)), greater_is_better=False
)

def objective_lgbm(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
        'random_state': 42
    }
    model = LGBMRegressor(**params)
    pipe = Pipeline([('preprocessor', preprocessor_tree), ('model', model)])
    scores = cross_val_score(pipe, X_train, y_train, cv=3,
                             scoring=scorer_neg_mae_original, n_jobs=-1)
    return -scores.mean()

def objective_xgb(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'gamma': trial.suggest_float('gamma', 0, 5),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 5),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 5),
        'n_jobs': -1,
        'random_state': 42
    }
    model = XGBRegressor(**params)
    pipe = Pipeline([('preprocessor', preprocessor_tree), ('model', model)])
    scores = cross_val_score(pipe, X_train, y_train, cv=3,
                             scoring=scorer_neg_mae_original, n_jobs=-1)
    return -scores.mean()

def objective_catboost(trial):
    params = {
        'iterations': trial.suggest_int('iterations', 200, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'depth': trial.suggest_int('depth', 3, 12),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
        'random_strength': trial.suggest_float('random_strength', 0, 5),
        'border_count': trial.suggest_int('border_count', 32, 255),
        'random_state': 42
    }
    model = CatBoostRegressor(**params, verbose=False)
    pipe = Pipeline([('preprocessor', preprocessor_tree), ('model', model)])
    scores = cross_val_score(pipe, X_train, y_train, cv=3,
                             scoring=scorer_neg_mae_original, n_jobs=-1)
    return -scores.mean()

def objective_rf(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
        'max_depth': trial.suggest_int('max_depth', 5, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
        'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
        'n_jobs': -1,
        'random_state': 42
    }
    model = RandomForestRegressor(**params)
    pipe = Pipeline([('preprocessor', preprocessor_tree), ('model', model)])
    scores = cross_val_score(pipe, X_train, y_train, cv=3,
                             scoring=scorer_neg_mae_original, n_jobs=-1)
    return -scores.mean()

optimization_functions = {
    "LightGBM": objective_lgbm,
    "XGBoost": objective_xgb,
    "CatBoost": objective_catboost,
    "随机森林": objective_rf
}

optimized_pipelines = {}
optimization_results = []
optimized_predictions = {}

for model_name in top_three_models:
    if model_name in optimization_functions:
        print(f"\n开始优化 {model_name} 模型...")
        study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=42))
        study.optimize(optimization_functions[model_name], n_trials=30, show_progress_bar=True)

        print(f"{model_name} 优化完成")
        print(f"最佳参数: {study.best_params}")
        print(f"最佳MAE(原始额度): {study.best_value:.4f}")

        optimization_results.append({
            '模型': model_name,
            '最佳参数': study.best_params,
            '最佳MAE': study.best_value
        })

        best_params = study.best_params.copy()
        if model_name == "LightGBM":
            best_params.update(dict(random_state=42, n_jobs=-1))
            optimized_model = LGBMRegressor(**best_params)
        elif model_name == "XGBoost":
            best_params.update(dict(random_state=42, n_jobs=-1))
            optimized_model = XGBRegressor(**best_params)
        elif model_name == "CatBoost":
            best_params.update(dict(verbose=False, random_state=42))
            optimized_model = CatBoostRegressor(**best_params)
        elif model_name == "随机森林":
            best_params.update(dict(random_state=42, n_jobs=-1))
            optimized_model = RandomForestRegressor(**best_params)

        optimized_pipeline = Pipeline([
            ('preprocessor', preprocessor_tree),
            ('model', optimized_model)
        ])

        optimized_pipeline.fit(X_train, y_train)
        y_pred_opt = np.expm1(optimized_pipeline.predict(X_test))
        optimized_predictions[model_name] = y_pred_opt

        acc_opt = calculate_accuracy_metrics(y_test_raw, y_pred_opt)
        mape_opt = safe_mape(y_test_raw, y_pred_opt)
        r2_opt = r2_score(y_test_raw, y_pred_opt)

        results.append({
            '模型': f"{model_name}(优化)",
            'MSE(↓)': mean_squared_error(y_test_raw, y_pred_opt),
            'RMSE(↓)': np.sqrt(mean_squared_error(y_test_raw, y_pred_opt)),
            'MAE(↓)': mean_absolute_error(y_test_raw, y_pred_opt),
            'MedAE(↓)': median_absolute_error(y_test_raw, y_pred_opt),
            'MaxError(↓)': max_error(y_test_raw, y_pred_opt),
            'MAPE(↓)': mape_opt,
            'R²(↑)': r2_opt,
            '解释方差(↑)': explained_variance_score(y_test_raw, y_pred_opt),
            **acc_opt
        })

        # 特征重要性
        if hasattr(optimized_model, 'feature_importances_'):
            try:
                prep = optimized_pipeline.named_steps['preprocessor']
                num_names = numeric_features
                cat_encoder = prep.named_transformers_['cat']
                cat_names = list(cat_encoder.get_feature_names_out(categorical_features))
                all_feature_names = list(num_names) + cat_names
                importances = optimized_pipeline.named_steps['model'].feature_importances_

                feature_importances[f"{model_name}(优化)"] = pd.DataFrame({
                    '特征': all_feature_names,
                    '重要性': importances
                }).sort_values('重要性', ascending=False)
            except Exception as e:
                print(f"获取优化模型特征重要性失败: {str(e)}")

        optimized_pipelines[model_name] = optimized_pipeline
    else:
        print(f"\n跳过 {model_name} 模型优化（无优化函数）")

# ==============================
# 再次输出优化后的报告
# ==============================
results_df = pd.DataFrame(results)

leader_view = results_df[['模型', '准确率(±5%)', '准确率(±10%)', '准确率(±15%)', '90%样本误差<']].copy()
leader_view.sort_values('准确率(±15%)', ascending=False, inplace=True)
for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)']:
    leader_view[col] = leader_view[col].apply(lambda x: f"{x*100:.1f}%")
leader_view['90%样本误差<'] = leader_view['90%样本误差<'].apply(lambda x: f"{x:.1f}%")

tech_view = results_df.copy()
tech_view.sort_values('R²(↑)', ascending=False, inplace=True)

print("\n" + "="*100)
print("优化后领导关注指标：模型准确率评估报告")
print("="*100)
print(tabulate(leader_view, headers='keys', tablefmt='pretty', showindex=False))

print("\n" + "="*100)
print("优化后技术团队关注：完整模型评估报告")
print("="*100)
print(tabulate(tech_view, headers='keys', tablefmt='pretty', showindex=False))

print("\n" + "="*100)
print("模型优化报告")
print("="*100)
print("{:<15} {:<60} {:<14}".format("模型", "最佳参数", "最佳MAE"))
for res in optimization_results:
    pstr = str(res['最佳参数'])
    pshort = pstr[:60] + ("..." if len(pstr) > 60 else "")
    print("{:<15} {:<60} {:<14.4f}".format(res['模型'], pshort, res['最佳MAE']))

# 重新识别最佳模型（含优化）
def combined_score(row):
    return row['准确率(±15%)'] * 0.7 + row['R²(↑)'] * 0.3

results_df['综合得分'] = results_df.apply(combined_score, axis=1)
results_df.sort_values('综合得分', ascending=False, inplace=True)
best_model_name = results_df.iloc[0]['模型']

print("\n" + "="*100)
print(f"最终最佳模型评估：{best_model_name}")
print("="*100)
print(f"综合得分: {results_df.iloc[0]['综合得分']:.4f}")
print(f"准确率(±15%): {results_df.iloc[0]['准确率(±15%)']*100:.1f}%")
print(f"R²: {results_df.iloc[0]['R²(↑)']:.4f}")

# ==============================
# 可视化
# ==============================
plt.figure(figsize=(12, 6))
leader_acc = leader_view.copy()
for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)']:
    leader_acc[col] = leader_acc[col].str.rstrip('%').astype(float)
leader_acc.plot(x='模型', y=['准确率(±5%)', '准确率(±10%)', '准确率(±15%)'], kind='bar')
plt.title('各模型预测准确率比较 (±5%, ±10%, ±15%)')
plt.ylabel('准确率(%)')
plt.xticks(rotation=15)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('accuracy_comparison.png', dpi=300)
print("\n准确率比较图已保存为 'accuracy_comparison.png'")

# 特征重要性
if best_model_name in feature_importances:
    best_importances = feature_importances[best_model_name].head(20)
    plt.figure(figsize=(12, 8))
    sns.barplot(x='重要性', y='特征', data=best_importances)
    plt.title(f'{best_model_name} 模型前20个重要特征')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300)
    print("特征重要性图已保存为 'feature_importance.png'")

# ==============================
# 模型优化前后对比可视化
# ==============================
print("\n" + "="*100)
print("生成模型优化前后对比图...")
print("="*100)

# 获取前三名模型（按综合得分）
top_three_models = results_df.head(3)['模型'].tolist()

# 创建3行2列的子图
fig, axes = plt.subplots(3, 2, figsize=(16, 20))
fig.suptitle('最佳模型优化前后对比', fontsize=20, fontweight='bold')

# 设置每个子图的标题和布局
for i, model_name in enumerate(top_three_models):
    # 检查是否是优化模型
    is_optimized = "(优化)" in model_name
    base_model_name = model_name.replace("(优化)", "")
    
    # 获取模型管道
    if is_optimized:
        # 优化模型
        optimized_pipeline = optimized_pipelines.get(base_model_name)
        # 原始模型
        original_pipeline = original_pipelines.get(base_model_name)
        
        # 模型名称（用于显示）
        display_name = base_model_name
    else:
        # 非优化模型（只显示原始版本）
        optimized_pipeline = None
        original_pipeline = original_pipelines.get(model_name)
        display_name = model_name
    
    # 原始模型预测
    if original_pipeline:
        y_pred_orig_log = original_pipeline.predict(X_test)
        y_pred_orig = np.expm1(y_pred_orig_log)
        r2_orig = r2_score(y_test_raw, y_pred_orig)
    else:
        y_pred_orig = np.zeros_like(y_test_raw)
        r2_orig = 0
    
    # 优化模型预测
    if optimized_pipeline:
        y_pred_opt_log = optimized_pipeline.predict(X_test)
        y_pred_opt = np.expm1(y_pred_opt_log)
        r2_opt = r2_score(y_test_raw, y_pred_opt)
    else:
        y_pred_opt = np.zeros_like(y_test_raw)
        r2_opt = 0
    
    # 确定坐标轴范围
    all_values = np.concatenate([y_test_raw, y_pred_orig, y_pred_opt])
    min_val = np.min(all_values) * 0.9
    max_val = np.max(all_values) * 1.1
    
    # 绘制原始模型散点图
    ax_orig = axes[i, 0]
    ax_orig.scatter(y_test_raw, y_pred_orig, alpha=0.6, s=30)
    ax_orig.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    ax_orig.set_xlabel('实际授信额度', fontsize=12)
    ax_orig.set_ylabel('预测授信额度', fontsize=12)
    ax_orig.set_title(f'{display_name} (优化前)\nR² = {r2_orig:.4f}', fontsize=14)
    ax_orig.grid(True, linestyle='--', alpha=0.7)
    ax_orig.set_xlim(min_val, max_val)
    ax_orig.set_ylim(min_val, max_val)
    
    # 添加±10%误差带
    ax_orig.fill_between([min_val, max_val], 
                        [min_val*0.9, max_val*0.9], 
                        [min_val*1.1, max_val*1.1], 
                        color='green', alpha=0.1, label='±10%误差范围')
    ax_orig.legend()
    
    # 绘制优化模型散点图
    ax_opt = axes[i, 1]
    if optimized_pipeline:
        ax_opt.scatter(y_test_raw, y_pred_opt, alpha=0.6, s=30)
        ax_opt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        ax_opt.set_xlabel('实际授信额度', fontsize=12)
        ax_opt.set_ylabel('预测授信额度', fontsize=12)
        ax_opt.set_title(f'{display_name} (优化后)\nR² = {r2_opt:.4f}', fontsize=14)
        ax_opt.grid(True, linestyle='--', alpha=0.7)
        ax_opt.set_xlim(min_val, max_val)
        ax_opt.set_ylim(min_val, max_val)
        
        # 添加±10%误差带
        ax_opt.fill_between([min_val, max_val], 
                           [min_val*0.9, max_val*0.9], 
                           [min_val*1.1, max_val*1.1], 
                           color='green', alpha=0.1, label='±10%误差范围')
        ax_opt.legend()
    else:
        ax_opt.text(0.5, 0.5, '无优化版本', 
                   horizontalalignment='center',
                   verticalalignment='center',
                   transform=ax_opt.transAxes,
                   fontsize=14)
        ax_opt.set_title(f'{display_name} (无优化版本)', fontsize=14)
        ax_opt.axis('off')

plt.tight_layout()
plt.subplots_adjust(top=0.95)
plt.savefig('model_optimization_comparison.png', dpi=300, bbox_inches='tight')
print("模型优化前后对比图已保存为 'model_optimization_comparison.png'")

# ==============================
# 模型持久化
# ==============================
if best_model_name.endswith('(优化)'):
    orig = best_model_name.replace('(优化)', '')
    if orig in optimized_pipelines:
        joblib.dump(optimized_pipelines[orig], 'best_credit_line_model.pkl')
        print(f"最终最佳模型 ({best_model_name}) 已保存为 'best_credit_line_model.pkl'")
    else:
        print(f"警告: 未找到优化模型 {best_model_name}")
else:
    if best_model_name in original_pipelines:
        joblib.dump(original_pipelines[best_model_name], 'best_credit_line_model.pkl')
        print(f"最终最佳模型 ({best_model_name}) 已保存为 'best_credit_line_model.pkl'")
    else:
        print(f"警告: 未找到模型 {best_model_name}")

print("\n评估完成!")