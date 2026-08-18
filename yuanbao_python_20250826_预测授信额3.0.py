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
from sklearn.metrics import (mean_squared_error, r2_score, 
                            mean_absolute_error, mean_absolute_percentage_error,
                            median_absolute_error, max_error, explained_variance_score)
from sklearn.pipeline import Pipeline
import joblib
import matplotlib
from tabulate import tabulate
import optuna
from optuna.samplers import TPESampler
import ast

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# 读取数据
df = pd.read_excel('credit_line_dataset/credit_line_data.xlsx', sheet_name='Sheet1')

# 高级数据预处理
def advanced_preprocessing(df):
    # 处理日期特征
    df['application_date'] = pd.to_datetime(df['application_date'])
    df['application_year'] = df['application_date'].dt.year
    df['application_month'] = df['application_date'].dt.month
    df['application_weekday'] = df['application_date'].dt.weekday
    
    # 处理渠道类型 - 有序编码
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
    
    # 处理产品线比例字典
    product_cols = ['空调', '智屏', '白家电', '门锁']
    for col in product_cols:
        df[f'prod_ratio_{col}'] = df['product_line_ratio'].apply(lambda x: ast.literal_eval(x).get(col, 0))
    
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

# 定义各模型的Optuna优化目标函数
def objective_lgbm(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 10)
    }
    
    model = LGBMRegressor(**params, random_state=42, verbose=-1)
    pipeline = Pipeline([('preprocessor', preprocessor), ('model', model)])
    
    scores = cross_val_score(pipeline, X_train, y_train, 
                           cv=3, scoring='neg_mean_absolute_percentage_error', n_jobs=-1)
    return -scores.mean()

def objective_xgb(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'gamma': trial.suggest_float('gamma', 0, 10),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 10)
    }
    
    model = XGBRegressor(**params, random_state=42)
    pipeline = Pipeline([('preprocessor', preprocessor), ('model', model)])
    
    scores = cross_val_score(pipeline, X_train, y_train, 
                           cv=3, scoring='neg_mean_absolute_percentage_error', n_jobs=-1)
    return -scores.mean()

def objective_catboost(trial):
    params = {
        'iterations': trial.suggest_int('iterations', 200, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'depth': trial.suggest_int('depth', 3, 12),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
        'random_strength': trial.suggest_float('random_strength', 0, 10),
        'border_count': trial.suggest_int('border_count', 32, 255)
    }
    
    model = CatBoostRegressor(**params, verbose=False, random_state=42)
    pipeline = Pipeline([('preprocessor', preprocessor), ('model', model)])
    
    scores = cross_val_score(pipeline, X_train, y_train, 
                           cv=3, scoring='neg_mean_absolute_percentage_error', n_jobs=-1)
    return -scores.mean()

def objective_rf(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
        'max_depth': trial.suggest_int('max_depth', 5, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
        'bootstrap': trial.suggest_categorical('bootstrap', [True, False])
    }
    
    model = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
    pipeline = Pipeline([('preprocessor', preprocessor), ('model', model)])
    
    scores = cross_val_score(pipeline, X_train, y_train, 
                           cv=3, scoring='neg_mean_absolute_percentage_error', n_jobs=-1)
    return -scores.mean()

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
numeric_features = [
    col for col in X.columns if col not in categorical_features
]

# 创建列变换器
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
    ], 
    remainder='passthrough'
)

# 初始化基础模型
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

# 创建结果存储
results = []
feature_importances = {}

# 定义准确率计算函数
def calculate_accuracy_metrics(y_true, y_pred):
    ape = np.abs((y_true - y_pred) / y_true)
    return {
        '准确率(±5%)': (ape <= 0.05).mean(),
        '准确率(±10%)': (ape <= 0.10).mean(),
        '准确率(±15%)': (ape <= 0.15).mean(),
        '准确率(±20%)': (ape <= 0.20).mean(),
        '90%样本误差<': np.percentile(ape, 90) * 100,
        '75%样本误差<': np.percentile(ape, 75) * 100,
        '中位误差': np.median(ape) * 100,
    }

print("开始模型训练和评估...")
original_pipelines = {}  # 存储原始模型管道
for name, model in models.items():
    print(f"\n正在训练 {name} 模型...")
    
    # 创建管道
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    
    # 训练模型
    pipeline.fit(X_train, y_train)
    
    # 存储原始管道
    original_pipelines[name] = pipeline
    
    # 预测
    y_pred = pipeline.predict(X_test)
    
    # 计算专业指标
    professional_metrics = {
        '模型': name,
        'MSE(↓)': mean_squared_error(y_test, y_pred),
        'RMSE(↓)': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE(↓)': mean_absolute_error(y_test, y_pred),
        'MedAE(↓)': median_absolute_error(y_test, y_pred),
        'MaxError(↓)': max_error(y_test, y_pred),
        'MAPE(↓)': mean_absolute_percentage_error(y_test, y_pred) * 100,
        'R²(↑)': r2_score(y_test, y_pred),
        '解释方差(↑)': explained_variance_score(y_test, y_pred)
    }
    
    # 计算准确率指标
    accuracy_metrics = calculate_accuracy_metrics(y_test, y_pred)
    metrics = {**professional_metrics, **accuracy_metrics}
    
    # 保存结果
    results.append(metrics)
    
    # 保存特征重要性
    if hasattr(model, 'feature_importances_'):
        try:
            num_features = numeric_features.copy()
            cat_encoder = preprocessor.named_transformers_['cat']
            if hasattr(cat_encoder, 'get_feature_names_out'):
                cat_features = cat_encoder.get_feature_names_out(categorical_features)
                num_features.extend(cat_features)
            
            importances = pipeline.named_steps['model'].feature_importances_
            
            feature_importances[name] = pd.DataFrame({
                '特征': num_features,
                '重要性': importances
            }).sort_values('重要性', ascending=False)
        except Exception as e:
            print(f"获取特征重要性失败: {str(e)}")
    
    print(f"{name} 模型评估完成")

# 创建结果数据框
results_df = pd.DataFrame(results)

# 为不同角色创建视图
leader_view = results_df[['模型', '准确率(±5%)', '准确率(±10%)', '准确率(±15%)', '90%样本误差<']].copy()
leader_view.sort_values('准确率(±15%)', ascending=False, inplace=True)

# 格式化百分比
for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)']:
    leader_view[col] = leader_view[col].apply(lambda x: f"{x*100:.1f}%")
leader_view['90%样本误差<'] = leader_view['90%样本误差<'].apply(lambda x: f"{x:.1f}%")

# 技术视图
tech_view = results_df.copy()
tech_view.sort_values('R²(↑)', ascending=False, inplace=True)

# 打印领导视图
print("\n" + "="*100)
print("领导关注指标：模型准确率评估报告")
print("="*100)
print(tabulate(leader_view, headers='keys', tablefmt='pretty', showindex=False))
print("\n指标说明:")
print("1. 准确率(±5%)：预测值与实际值误差在5%以内的比例")
print("2. 准确率(±10%)：预测值与实际值误差在10%以内的比例")
print("3. 准确率(±15%)：预测值与实际值误差在15%以内的比例（核心指标）")
print("4. 90%样本误差<：90%的样本预测误差小于该值")

# 打印技术视图
print("\n" + "="*100)
print("技术团队关注：完整模型评估报告")
print("="*100)
print(tabulate(tech_view, headers='keys', tablefmt='pretty', showindex=False))

# 识别最佳模型
def combined_score(row):
    accuracy_score = row['准确率(±15%)'] * 0.7
    r2_score = row['R²(↑)'] * 0.3
    return accuracy_score + r2_score

results_df['综合得分'] = results_df.apply(combined_score, axis=1)
results_df.sort_values('综合得分', ascending=False, inplace=True)
best_model_name = results_df.iloc[0]['模型']

print("\n" + "="*100)
print(f"基础模型评估：最佳模型为 {best_model_name}")
print("="*100)
print(f"综合得分: {results_df.iloc[0]['综合得分']:.4f}")
print(f"准确率(±15%): {results_df.iloc[0]['准确率(±15%)']*100:.1f}%")
print(f"R²: {results_df.iloc[0]['R²(↑)']:.4f}")

# =============================================================
# 对综合得分前三的模型进行Optuna超参数优化
# =============================================================
print("\n" + "="*60)
print("开始执行Optuna超参数优化（前三名模型）...")
print("="*60)

# 获取前三名模型
top_three_models = results_df.head(3)['模型'].tolist()
print(f"将对以下前三名模型进行优化: {', '.join(top_three_models)}")

# 模型优化函数映射
optimization_functions = {
    "LightGBM": objective_lgbm,
    "XGBoost": objective_xgb,
    "CatBoost": objective_catboost,
    "随机森林": objective_rf
}

# 存储优化后的模型管道
optimized_pipelines = {}
optimization_results = []  # 存储优化结果

for model_name in top_three_models:
    if model_name in optimization_functions:
        print(f"\n开始优化 {model_name} 模型...")
        
        # 创建研究
        study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=42))
        study.optimize(optimization_functions[model_name], n_trials=30, show_progress_bar=True)
        
        print(f"{model_name} 优化完成")
        print(f"最佳参数: {study.best_params}")
        print(f"最佳MAPE: {study.best_value:.4f}%")
        
        # 记录优化结果
        optimization_results.append({
            '模型': model_name,
            '最佳参数': study.best_params,
            '最佳MAPE': study.best_value
        })
        
        # 使用优化参数训练最终模型
        best_params = study.best_params.copy()
        
        # 为不同模型添加特定参数
        if model_name == "LightGBM":
            best_params['random_state'] = 42
            best_params['verbose'] = -1
            best_params['n_jobs'] = -1
            optimized_model = LGBMRegressor(**best_params)
        elif model_name == "XGBoost":
            best_params['random_state'] = 42
            best_params['n_jobs'] = -1
            optimized_model = XGBRegressor(**best_params)
        elif model_name == "CatBoost":
            best_params['verbose'] = False
            best_params['random_state'] = 42
            optimized_model = CatBoostRegressor(**best_params)
        elif model_name == "随机森林":
            best_params['random_state'] = 42
            best_params['n_jobs'] = -1
            optimized_model = RandomForestRegressor(**best_params)
        
        # 创建优化后的管道
        optimized_pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('model', optimized_model)
        ])
        
        # 训练模型
        optimized_pipeline.fit(X_train, y_train)
        y_pred_optimized = optimized_pipeline.predict(X_test)
        
        # 计算优化后性能
        accuracy_metrics_optimized = calculate_accuracy_metrics(y_test, y_pred_optimized)
        mape_optimized = mean_absolute_percentage_error(y_test, y_pred_optimized) * 100
        r2_optimized = r2_score(y_test, y_pred_optimized)
        
        # 添加优化模型到结果
        optimized_metrics = {
            '模型': f"{model_name}(优化)",
            'MSE(↓)': mean_squared_error(y_test, y_pred_optimized),
            'RMSE(↓)': np.sqrt(mean_squared_error(y_test, y_pred_optimized)),
            'MAE(↓)': mean_absolute_error(y_test, y_pred_optimized),
            'MedAE(↓)': median_absolute_error(y_test, y_pred_optimized),
            'MaxError(↓)': max_error(y_test, y_pred_optimized),
            'MAPE(↓)': mape_optimized,
            'R²(↑)': r2_optimized,
            '解释方差(↑)': explained_variance_score(y_test, y_pred_optimized),
            **accuracy_metrics_optimized
        }
        results.append(optimized_metrics)
        
        # 保存特征重要性
        if hasattr(optimized_model, 'feature_importances_'):
            try:
                num_features = numeric_features.copy()
                cat_encoder = preprocessor.named_transformers_['cat']
                if hasattr(cat_encoder, 'get_feature_names_out'):
                    cat_features = cat_encoder.get_feature_names_out(categorical_features)
                    num_features.extend(cat_features)
                
                importances = optimized_pipeline.named_steps['model'].feature_importances_
                
                feature_importances[f"{model_name}(优化)"] = pd.DataFrame({
                    '特征': num_features,
                    '重要性': importances
                }).sort_values('重要性', ascending=False)
            except Exception as e:
                print(f"获取优化模型特征重要性失败: {str(e)}")
        
        # 保存优化后的管道
        optimized_pipelines[model_name] = optimized_pipeline
        
        print(f"{model_name} 优化模型性能:")
        print(f"MAPE: {mape_optimized:.2f}%")
        print(f"R²: {r2_optimized:.4f}")
        print(f"±15%准确率: {accuracy_metrics_optimized['准确率(±15%)']*100:.1f}%")
    else:
        print(f"\n跳过 {model_name} 模型优化（无优化函数）")

# 更新结果数据框
results_df = pd.DataFrame(results)

# 重新为不同角色创建视图
leader_view = results_df[['模型', '准确率(±5%)', '准确率(±10%)', '准确率(±15%)', '90%样本误差<']].copy()
leader_view.sort_values('准确率(±15%)', ascending=False, inplace=True)

# 格式化百分比
for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)']:
    leader_view[col] = leader_view[col].apply(lambda x: f"{x*100:.1f}%")
leader_view['90%样本误差<'] = leader_view['90%样本误差<'].apply(lambda x: f"{x:.1f}%")

# 技术视图
tech_view = results_df.copy()
tech_view.sort_values('R²(↑)', ascending=False, inplace=True)

# 打印优化后的领导视图
print("\n" + "="*100)
print("优化后领导关注指标：模型准确率评估报告")
print("="*100)
print(tabulate(leader_view, headers='keys', tablefmt='pretty', showindex=False))

# 打印优化后的技术视图
print("\n" + "="*100)
print("优化后技术团队关注：完整模型评估报告")
print("="*100)
print(tabulate(tech_view, headers='keys', tablefmt='pretty', showindex=False))

# 打印优化结果报告
print("\n" + "="*100)
print("模型优化报告")
print("="*100)
print("{:<15} {:<60} {:<10}".format("模型", "最佳参数", "最佳MAPE(%)"))
for res in optimization_results:
    print("{:<15} {:<60} {:.4f}".format(
        res['模型'], 
        str(res['最佳参数'])[:60] + ("..." if len(str(res['最佳参数'])) > 60 else ""), 
        res['最佳MAPE'] * 100  # 转换为百分比
    ))

# 重新识别最佳模型（包括优化后的）
results_df['综合得分'] = results_df.apply(combined_score, axis=1)
results_df.sort_values('综合得分', ascending=False, inplace=True)
best_model_name = results_df.iloc[0]['模型']

print("\n" + "="*100)
print(f"最终最佳模型评估：{best_model_name}")
print("="*100)
print(f"综合得分: {results_df.iloc[0]['综合得分']:.4f}")
print(f"准确率(±15%): {results_df.iloc[0]['准确率(±15%)']*100:.1f}%")
print(f"R²: {results_df.iloc[0]['R²(↑)']:.4f}")

# 可视化
plt.figure(figsize=(10, 6))
leader_acc = leader_view.copy()
for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)']:
    leader_acc[col] = leader_acc[col].str.rstrip('%').astype(float)

plt.figure(figsize=(12, 6))
leader_acc.plot(x='模型', y=['准确率(±5%)', '准确率(±10%)', '准确率(±15%)'], kind='bar')
plt.title('各模型预测准确率比较 (±5%, ±10%, ±15%)')
plt.ylabel('准确率(%)')
plt.xticks(rotation=15)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('accuracy_comparison.png', dpi=300)
print("\n准确率比较图已保存为 'accuracy_comparison.png'")

# 特征重要性可视化
if best_model_name in feature_importances:
    best_importances = feature_importances[best_model_name].head(20)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x='重要性', y='特征', data=best_importances)
    plt.title(f'{best_model_name} 模型前20个重要特征')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300)
    print("特征重要性图已保存为 'feature_importance.png'")

# 保存最终最佳模型
if best_model_name.endswith('(优化)'):
    original_name = best_model_name.replace('(优化)', '')
    if original_name in optimized_pipelines:
        best_pipeline = optimized_pipelines[original_name]
        joblib.dump(best_pipeline, 'best_credit_line_model.pkl')
        print(f"最终最佳模型 ({best_model_name}) 已保存为 'best_credit_line_model.pkl'")
    else:
        print(f"警告: 未找到优化模型 {best_model_name}")
else:
    if best_model_name in original_pipelines:
        best_pipeline = original_pipelines[best_model_name]
        joblib.dump(best_pipeline, 'best_credit_line_model.pkl')
        print(f"最终最佳模型 ({best_model_name}) 已保存为 'best_credit_line_model.pkl'")
    else:
        print(f"警告: 未找到模型 {best_model_name}")

# 创建三个最佳模型优化前后的回归散点图对比
def plot_model_comparison_scatter(models_to_compare, y_true, y_pred_dict):
    """
    绘制多个模型的回归散点图对比
    
    Parameters:
    models_to_compare: 要比较的模型名称列表
    y_true: 真实值
    y_pred_dict: 字典，键为模型名称，值为预测值
    """
    n_models = len(models_to_compare)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('最佳模型优化前后回归散点图对比', fontsize=16, fontweight='bold')
    
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    for i, model_name in enumerate(models_to_compare):
        if model_name in y_pred_dict:
            # 原始位置
            row, col = divmod(i, 3)
            ax = axes[row, col]
            
            y_pred = y_pred_dict[model_name]
            
            # 绘制散点图
            ax.scatter(y_true, y_pred, alpha=0.6, color=colors[i], s=30)
            
            # 绘制理想预测线
            min_val = min(min(y_true), min(y_pred))
            max_val = max(max(y_true), max(y_pred))
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, alpha=0.8)
            
            # 计算R²和MAE
            r2 = r2_score(y_true, y_pred)
            mae = mean_absolute_error(y_true, y_pred)
            
            # 添加统计信息
            ax.text(0.05, 0.95, f'R² = {r2:.3f}\nMAE ={mae:.2f}', 
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            ax.set_xlabel('真实值')
            ax.set_ylabel('预测值')
            ax.set_title(f'{model_name}')
            ax.grid(True, alpha=0.3)
            
            # 设置相同的坐标轴范围以确保公平比较
            ax.set_xlim(min_val, max_val)
            ax.set_ylim(min_val, max_val)
    
    plt.tight_layout()
    plt.savefig('model_comparison_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()

# 选择要比较的模型（前三名原始模型和对应的优化模型）
top_models_to_compare = []
y_predictions = {}

# 收集前三名原始模型的预测
for model_name in top_three_models:
    if model_name in original_pipelines:
        pipeline = original_pipelines[model_name]
        y_pred = pipeline.predict(X_test)
        top_models_to_compare.append(model_name)
        y_predictions[model_name] = y_pred
        
        # 如果有优化版本，也收集
        optimized_name = f"{model_name}(优化)"
        if model_name in optimized_pipelines:
            opt_pipeline = optimized_pipelines[model_name]
            y_pred_opt = opt_pipeline.predict(X_test)
            top_models_to_compare.append(optimized_name)
            y_predictions[optimized_name] = y_pred_opt

# 绘制对比图
if len(top_models_to_compare) >= 3:  # 确保至少有3个模型可以比较
    print("\n正在生成模型回归散点图对比...")
    plot_model_comparison_scatter(top_models_to_compare[:6], y_test, y_predictions)
    print("模型回归散点图对比已保存为 'model_comparison_scatter.png'")
else:
    print("模型数量不足，无法生成对比图")

