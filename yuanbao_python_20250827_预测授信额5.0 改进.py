import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sklearn.model_selection import train_test_split, RandomizedSearchCV, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from xgboost import XGBRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (mean_squared_error, r2_score, 
                            mean_absolute_error, mean_absolute_percentage_error,
                            median_absolute_error, max_error, explained_variance_score,
                            make_scorer)
from sklearn.pipeline import Pipeline
import joblib
import matplotlib
from tabulate import tabulate
from skopt import BayesSearchCV
from skopt.space import Real, Integer, Categorical
from functools import partial

# 设置中文字体和符号
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 使用微软雅黑
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
plt.rcParams['figure.constrained_layout.use'] = True  # 自动调整布局

# 创建输出目录
import os
from datetime import datetime
output_dir = f"output_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(output_dir, exist_ok=True)
print(f"所有输出文件将保存到目录: {output_dir}")

# 计时装饰器
def timing_decorator(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"{func.__name__} 执行时间: {end_time - start_time:.2f}秒")
        return result
    return wrapper

# 读取数据
df = pd.read_excel('credit_line_dataset/credit_line_data.xlsx', sheet_name='Sheet1')

# 高级数据预处理
def advanced_preprocessing(df):
    # 处理日期特征
    df['application_date'] = pd.to_datetime(df['application_date'])
    df['application_year'] = df['application_date'].dt.year
    df['application_month'] = df['application_date'].dt.month
    df['application_weekday'] = df['application_date'].dt.weekday
    
    # 处理渠道类型 - 有序编码 (全国连锁 > 区域连锁 > O2O > 传统)
    channel_mapping = {
        '全国连锁': 4,
        '区域连锁': 3,
        'O2O': 2,
        '传统': 1
    }
    df['channel_type_encoded'] = df['channel_type'].map(channel_mapping)
    
    # 信用评级有序编码
    credit_rating_order = [
        'AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC', 'CC', 'C', 'D'
    ]
    credit_mapping = {rating: i for i, rating in enumerate(credit_rating_order, 1)}
    df['credit_rating_encoded'] = df['credit_rating'].map(credit_mapping)
    
    # 处理产品线比例字典（JSON字符串格式）
    product_cols = ['空调', '智屏', '白家电', '门锁']
    for col in product_cols:
        df[f'prod_ratio_{col}'] = df['product_line_ratio'].apply(
            lambda x: eval(x).get(col, 0) if isinstance(x, str) else x.get(col, 0)
        )
    
    # 创建综合特征
    df['sales_stability'] = df['last_month_sales'] / (1 + np.abs(df['sales_growth_3m']))
    df['financial_leverage'] = df['debt_to_assets'] * df['current_ratio']
    
    # 删除不需要的原始列
    drop_cols = [
        'client_id', 'application_date', 'channel_type', 
        'product_line', 'product_line_ratio',
        'credit_line_category', 'credit_rating'
    ]
    
    return df.drop(columns=drop_cols)

# 应用高级预处理
print("正在预处理数据...")
df = advanced_preprocessing(df)

# 定义特征和目标变量
X = df.drop(columns=['credit_line'])
y = df['credit_line']

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 定义特征处理流程
categorical_features = ['region', 'reconciliation_status']
ordinal_features = []  # 已在预处理中编码
numeric_features = [
    col for col in X.columns if col not in categorical_features + ordinal_features
]

# 创建列变换器
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
    ], 
    remainder='passthrough'
)

# 定义准确率计算函数
def calculate_accuracy_metrics(y_true, y_pred):
    """
    计算多种准确率指标 - 业务领导关心的指标
    """
    # 计算绝对百分比误差
    ape = np.abs((y_true - y_pred) / y_true)
    
    # 不同阈值下的准确率
    return {
        '准确率(±5%)': (ape <= 0.05).mean(),
        '准确率(±10%)': (ape <= 0.10).mean(),
        '准确率(±15%)': (ape <= 0.15).mean(),
        '准确率(±20%)': (ape <= 0.20).mean(),
        '90%样本误差<': np.percentile(ape, 90) * 100,
        '75%样本误差<': np.percentile(ape, 75) * 100,
        '中位误差': np.median(ape) * 100,
    }

# 创建业务评分函数（±15%准确率）
def business_score(y_true, y_pred):
    ape = np.abs((y_true - y_pred) / y_true)
    return (ape <= 0.15).mean()

# 参数优化函数
@timing_decorator
def optimize_model(model_name, base_model, param_grid, X_train, y_train, optimization_method='random', scoring='neg_mean_absolute_error'):
    """
    模型参数优化函数
    optimization_method: 'random' - 随机搜索, 'grid' - 网格搜索, 'bayes' - 贝叶斯优化
    scoring: 优化指标，默认为负平均绝对误差（负值表示越小越好）
    """
    # 创建管道
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', base_model)
    ])
    
    # 根据优化方法选择优化器
    if optimization_method == 'random':
        optimizer = RandomizedSearchCV(
            pipeline,
            param_grid,
            n_iter=30,  # 随机搜索迭代次数
            cv=3,       # 交叉验证折数
            scoring=scoring,
            n_jobs=-1,  # 使用所有CPU核心
            random_state=42
        )
    elif optimization_method == 'grid':
        optimizer = GridSearchCV(
            pipeline,
            param_grid,
            cv=3,
            scoring=scoring,
            n_jobs=-1
        )
    elif optimization_method == 'bayes':
        # 贝叶斯优化需要特殊的参数空间定义
        bayes_param_grid = {}
        for param, values in param_grid.items():
            if isinstance(values, (Categorical, Integer, Real)):
                bayes_param_grid[param] = values
            elif hasattr(values, '__iter__') and not isinstance(values, str):
                if all(isinstance(x, int) for x in values):
                    bayes_param_grid[param] = Integer(min(values), max(values))
                elif all(isinstance(x, float) for x in values):
                    bayes_param_grid[param] = Real(min(values), max(values), prior='uniform')
                else:
                    bayes_param_grid[param] = Categorical(values)
            else:
                bayes_param_grid[param] = Categorical([values])
                
        optimizer = BayesSearchCV(
            pipeline,
            bayes_param_grid,
            n_iter=30,  # 贝叶斯迭代次数
            cv=3,
            scoring=scoring,
            n_jobs=1,   # 贝叶斯优化通常单线程
            random_state=42
        )
    
    print(f"开始优化 {model_name} 参数 ({optimization_method}方法)...")
    optimizer.fit(X_train, y_train)
    
    print(f"{model_name} 优化完成!")
    print(f"最佳参数: {optimizer.best_params_}")
    
    return optimizer.best_estimator_, optimizer.best_params_

# 模型评估函数
def evaluate_model(model, model_name, X_test, y_test):
    """
    评估模型并返回多种指标
    """
    # 预测
    y_pred = model.predict(X_test)
    
    # 计算专业指标（数据专家关心的）
    professional_metrics = {
        '模型': model_name,
        'MSE(↓)': mean_squared_error(y_test, y_pred),
        'RMSE(↓)': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE(↓)': mean_absolute_error(y_test, y_pred),
        'MedAE(↓)': median_absolute_error(y_test, y_pred),
        'MaxError(↓)': max_error(y_test, y_pred),
        'MAPE(↓)': mean_absolute_percentage_error(y_test, y_pred) * 100,
        'R²(↑)': r2_score(y_test, y_pred),
        '解释方差(↑)': explained_variance_score(y_test, y_pred)
    }
    
    # 计算准确率指标（业务领导关心的）
    accuracy_metrics = calculate_accuracy_metrics(y_test, y_pred)
    return {**professional_metrics, **accuracy_metrics}

# 定义模型及参数空间
models_config = {
    "随机森林": {
        'base_model': RandomForestRegressor(random_state=42, n_jobs=-1),
        'param_grid': {
            'model__n_estimators': [100, 200, 300, 400],
            'model__max_depth': [5, 10, 15, 20, None],
            'model__min_samples_split': [2, 5, 10],
            'model__min_samples_leaf': [1, 2, 4],
            'model__max_features': ['sqrt', 'log2']
        },
        'optimization_method': 'random'
    },
    "AdaBoost": {
        'base_model': AdaBoostRegressor(random_state=42),
        'param_grid': {
            'model__n_estimators': [50, 100, 200, 300],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.5, 1.0]
        },
        'optimization_method': 'random'
    },
    "XGBoost": {
        'base_model': XGBRegressor(random_state=42, n_jobs=-1),
        'param_grid': {
            'model__n_estimators': [100, 200, 300, 500],
            'model__learning_rate': [0.01, 0.05, 0.1],
            'model__max_depth': [3, 5, 7, 9],
            'model__subsample': [0.6, 0.8, 1.0],
            'model__colsample_bytree': [0.6, 0.8, 1.0],
            'model__gamma': [0, 0.1, 0.2],
            'model__reg_alpha': [0, 0.1, 0.5],
            'model__reg_lambda': [0.8, 1.0, 1.2]
        },
        'optimization_method': 'bayes'  # 使用贝叶斯优化处理复杂参数空间
    },
    #"支持向量机": {
        #'base_model': SVR(),
        #'param_grid': {
       #     'model__C': [0.1, 1, 10, 100],
       #     'model__gamma': ['scale', 'auto', 0.01, 0.1],
       #     'model__kernel': ['linear', 'rbf', 'poly'],
       #     'model__epsilon': [0.01, 0.1, 0.5]
       # },
        #'optimization_method': 'bayes'  # 贝叶斯优化处理较小参数空间
   # },
    "神经网络": {
        'base_model': MLPRegressor(random_state=42, early_stopping=True, max_iter=1000, tol=1e-4),
        'param_grid': {
            'model__hidden_layer_sizes': [(64,), (128,), (64, 32)],
            'model__activation': ['relu', 'tanh'],
            'model__alpha': [1e-4, 1e-3, 1e-2, 1e-1],
            'model__learning_rate_init': [1e-3, 1e-2, 1e-1]
        },
        'optimization_method': 'random'
    }
}

# 创建结果存储
base_results = []
optimized_results = []
optimized_params = {}
feature_importances = {}

# 1. 训练并评估基础模型
print("\n" + "="*50)
print("训练基础模型...")
print("="*50)

for name, config in models_config.items():
    base_model = config['base_model']
    
    # 创建基础模型管道
    base_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', base_model)
    ])
    
    print(f"\n训练基础 {name} 模型...")
    base_pipeline.fit(X_train, y_train)
    
    # 评估基础模型
    metrics = evaluate_model(base_pipeline, name, X_test, y_test)
    base_results.append(metrics)
    print(f"{name} 基础模型评估完成")

# 2. 参数优化
print("\n" + "="*50)
print("开始参数优化...")
print("="*50)

for name, config in models_config.items():
    base_model = config['base_model']
    param_grid = config['param_grid']
    opt_method = config['optimization_method']
    
    # 使用业务评分作为优化指标
    scoring = make_scorer(business_score, greater_is_better=True)
    
    # 优化模型
    optimized_model, best_params = optimize_model(
        name, 
        base_model, 
        param_grid, 
        X_train, 
        y_train,
        optimization_method=opt_method,
        scoring=scoring
    )
    
    # 保存优化后的模型和参数
    optimized_params[name] = best_params
    
    # 评估优化后模型
    metrics = evaluate_model(optimized_model, f"{name}(优化)", X_test, y_test)
    optimized_results.append(metrics)
    
    # 保存模型到输出目录
    model_save_name = name.replace("(优化)", "")
    model_path = os.path.join(output_dir, f'{model_save_name}_optimized_model.pkl')
    joblib.dump(optimized_model, model_path)
    print(f"优化后的 {name} 模型已保存到 {model_path}")

# 3. 结果分析与可视化
print("\n" + "="*50)
print("分析优化效果...")
print("="*50)

# 创建结果数据框
base_results_df = pd.DataFrame(base_results)
optimized_results_df = pd.DataFrame(optimized_results)

# 合并结果用于对比
comparison_df = pd.concat([
    base_results_df[['模型', 'R²(↑)', '准确率(±15%)', 'MAPE(↓)']],
    optimized_results_df[['模型', 'R²(↑)', '准确率(±15%)', 'MAPE(↓)']]
], axis=0).reset_index(drop=True)

# 添加模型类型标记
comparison_df['模型类型'] = ['基础'] * len(base_results_df) + ['优化'] * len(optimized_results_df)

# 提取模型名称用于分组
comparison_df['模型名称'] = comparison_df['模型'].str.replace('\(优化\)', '', regex=True)

# 计算优化增益 - 确保数据正确合并
gain_df = pd.DataFrame()
if not base_results_df.empty and not optimized_results_df.empty:
    temp_df = base_results_df[['模型', 'R²(↑)', '准确率(±15%)']].copy()
    temp_df.columns = ['模型', '基础R²', '基础准确率']
    
    gain_df = temp_df.merge(
        optimized_results_df[['模型', 'R²(↑)', '准确率(±15%)']],
        on='模型',
        suffixes=('_基础', '_优化'),
        how='outer'
    )
    
    # 确保数据转换正确
    gain_df['R²提升'] = pd.to_numeric(gain_df['R²(↑)'], errors='coerce') - pd.to_numeric(gain_df['基础R²'], errors='coerce')
    gain_df['准确率提升'] = pd.to_numeric(gain_df['准确率(±15%)'], errors='coerce') - pd.to_numeric(gain_df['基础准确率'], errors='coerce')
    gain_df = gain_df[['模型', '基础R²', 'R²(↑)', 'R²提升', '基础准确率', '准确率(±15%)', '准确率提升']]
    gain_df.sort_values('R²提升', ascending=False, inplace=True)
    gain_df.fillna(0, inplace=True)  # 填充可能的NaN值
else:
    print("警告: 基础结果或优化结果为空，无法计算优化增益")

# 打印调试信息
print("\n调试信息 - gain_df内容:")
print(gain_df)
print("\n调试信息 - gain_df数据类型:")
print(gain_df.dtypes)

# 打印优化增益报告
print("\n" + "="*100)
print("参数优化效果对比报告")
print("="*100)
print(tabulate(gain_df, headers='keys', tablefmt='pretty', showindex=False))
print("\n优化方法说明:")
for name, config in models_config.items():
    print(f"- {name}: {config['optimization_method'].upper()}优化")

# 可视化优化效果
plt.figure(figsize=(14, 8))

# R²提升可视化
plt.subplot(2, 2, 1)
sns.barplot(x='模型名称', y='R²(↑)', hue='模型类型', data=comparison_df, palette='Set1')
plt.title('模型优化前后R²对比')
plt.ylabel('R²')
plt.xticks(rotation=15)
plt.ylim(0.7, 1.0)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# 准确率提升可视化
plt.subplot(2, 2, 2)
sns.barplot(x='模型名称', y='准确率(±15%)', hue='模型类型', data=comparison_df, palette='Set1')
plt.title('模型优化前后±15%准确率对比')
plt.ylabel('准确率')
plt.xticks(rotation=15)
plt.ylim(0.7, 1.0)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# R²提升幅度
plt.subplot(2, 2, 3)
gain_df_sorted = gain_df.sort_values('R²提升', ascending=False)
sns.barplot(x='模型', y='R²提升', data=gain_df_sorted, palette='viridis')
plt.title('各模型R²提升幅度')
plt.ylabel('R²提升')
plt.xticks(rotation=15)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# 准确率提升幅度
plt.subplot(2, 2, 4)
gain_df_sorted = gain_df.sort_values('准确率提升', ascending=False)
sns.barplot(x='模型', y='准确率提升', data=gain_df_sorted, palette='viridis')
plt.title('各模型准确率提升幅度')
plt.ylabel('准确率提升')
plt.xticks(rotation=15)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# 确保数据有效后生成图表
if not gain_df.empty and not comparison_df.empty:
    # 重新生成完整图表
    plt.figure(figsize=(14, 10))
    
    # 图表1: 模型优化前后R²对比
    plt.subplot(2, 2, 1)
    sns.barplot(x='模型名称', y='R²(↑)', hue='模型类型', data=comparison_df, palette='Set1')
    plt.title('模型优化前后R²对比')
    plt.ylabel('R²')
    plt.xticks(rotation=15)
    plt.ylim(0.7, 1.0)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # 图表2: 模型优化前后准确率对比
    plt.subplot(2, 2, 2)
    sns.barplot(x='模型名称', y='准确率(±15%)', hue='模型类型', data=comparison_df, palette='Set1')
    plt.title('模型优化前后±15%准确率对比')
    plt.ylabel('准确率')
    plt.xticks(rotation=15)
    plt.ylim(0.7, 1.0)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # 图表3: R²提升幅度
    plt.subplot(2, 2, 3)
    if 'R²提升' in gain_df.columns:
        sns.barplot(x='模型', y='R²提升', 
                   data=gain_df.sort_values('R²提升', ascending=False),
                   palette='viridis')
        plt.title('各模型R²提升幅度')
        plt.ylabel('R²提升')
        plt.xticks(rotation=15)
        plt.grid(axis='y', linestyle='--', alpha=0.7)

    # 图表4: 准确率提升幅度
    plt.subplot(2, 2, 4)
    if '准确率提升' in gain_df.columns:
        sns.barplot(x='模型', y='准确率提升',
                   data=gain_df.sort_values('准确率提升', ascending=False),
                   palette='viridis')
        plt.title('各模型准确率提升幅度')
        plt.ylabel('准确率提升')
        plt.xticks(rotation=15)
        plt.grid(axis='y', linestyle='--', alpha=0.7)

    # 保存并显示图表
    plt.tight_layout()
    comparison_img_path = os.path.join(output_dir, 'optimization_comparison.png')
    try:
        plt.savefig(comparison_img_path, dpi=300, bbox_inches='tight')
        print(f"\n优化效果对比图已保存到 {comparison_img_path}")
        plt.show()  # 显示图表
    except Exception as e:
        print(f"\n图表保存/显示失败: {str(e)}")
        print("请检查: 1.输出目录权限 2.是否安装图形界面 3.字体配置")
else:
    print("\n警告: 数据为空，无法生成优化效果对比图")

# 识别最佳优化模型
optimized_results_df['综合得分'] = optimized_results_df['R²(↑)'] * 0.5 + optimized_results_df['准确率(±15%)'] * 0.5
best_optimized_idx = optimized_results_df['综合得分'].idxmax()
best_model_name = optimized_results_df.loc[best_optimized_idx, '模型']
best_model_path = os.path.join(output_dir, f'{best_model_name.replace("(优化)", "")}_optimized_model.pkl')
best_model = joblib.load(best_model_path)

print("\n" + "="*100)
print(f"最佳优化模型: {best_model_name}")
print("="*100)
print(f"综合得分: {optimized_results_df.loc[best_optimized_idx, '综合得分']:.4f}")
print(f"R²: {optimized_results_df.loc[best_optimized_idx, 'R²(↑)']:.4f}")
print(f"±15%准确率: {optimized_results_df.loc[best_optimized_idx, '准确率(±15%)']*100:.1f}%")
print(f"优化参数: {optimized_params[best_model_name.replace('(优化)', '')]}")

# 使用已在代码开头创建的output_dir

# 打印最佳模型的详细性能指标
print("\n" + "="*100)
print(f"最佳优化模型详细性能指标: {best_model_name}")
print("="*100)
best_metrics = optimized_results_df[optimized_results_df['模型'] == best_model_name].iloc[0]
for metric, value in best_metrics.items():
    if isinstance(value, (int, float)):
        print(f"{metric}: {value:.4f}")
    else:
        print(f"{metric}: {value}")

# 生成预测值 vs 实际值散点图
plt.figure(figsize=(10, 8))
y_pred = best_model.predict(X_test)
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.xlabel('实际值')
plt.ylabel('预测值')
plt.title('预测值 vs 实际值')
scatter_path = os.path.join(output_dir, 'actual_vs_predicted.png')
plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
plt.close()

# 特征重要性分析
try:
    if hasattr(best_model.named_steps['model'], 'feature_importances_'):
        importances = best_model.named_steps['model'].feature_importances_
        feature_names = numeric_features + list(
            best_model.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_features)
        )
        
        plt.figure(figsize=(12, 8))
        indices = np.argsort(importances)[-20:]  # 显示前20个重要特征
        plt.title('特征重要性')
        plt.barh(range(len(indices)), importances[indices], align='center')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('相对重要性')
        feature_imp_path = os.path.join(output_dir, 'feature_importance.png')
        plt.savefig(feature_imp_path, dpi=300, bbox_inches='tight')
        plt.close()
except Exception as e:
    print(f"\n特征重要性分析失败: {str(e)}")

# 保存所有输出文件到新目录
best_model_path = os.path.join(output_dir, 'best_optimized_credit_line_model.pkl')
joblib.dump(best_model, best_model_path)

comparison_img_path = os.path.join(output_dir, 'optimization_comparison.png')
plt.savefig(comparison_img_path, dpi=300, bbox_inches='tight')

# 保存优化参数
params_path = os.path.join(output_dir, 'optimized_params.txt')
with open(params_path, 'w') as f:
    for model, params in optimized_params.items():
        f.write(f"{model} 最佳参数:\n")
        f.write(f"{str(params)}\n\n")

print(f"\n所有输出文件已保存到目录: {output_dir}")
print("模型训练与优化完成!")