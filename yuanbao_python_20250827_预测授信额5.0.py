import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from xgboost import XGBRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (mean_squared_error, r2_score, 
                            mean_absolute_error, mean_absolute_percentage_error,
                            median_absolute_error, max_error, explained_variance_score)
from sklearn.pipeline import Pipeline
import joblib
import matplotlib
from tabulate import tabulate

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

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
    
    # 处理产品线比例字典
    product_cols = ['空调', '智屏', '白家电', '门锁']
    for col in product_cols:
        df[f'prod_ratio_{col}'] = df['product_line_ratio'].apply(lambda x: x.get(col, 0))
    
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

# 初始化模型 - 使用优化参数
models = {
    "随机森林": RandomForestRegressor(
        n_estimators=300, 
        max_depth=15, 
        min_samples_split=5,
        n_jobs=-1,
        random_state=42
    ),
    "AdaBoost": AdaBoostRegressor(
        n_estimators=300, 
        learning_rate=0.05,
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
    "支持向量机": SVR(
        kernel='rbf',
        C=10,
        gamma='scale',
        max_iter=10000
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
    )
}

# 创建结果存储
results = []
feature_importances = {}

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

print("开始模型训练和评估...")
for name, model in models.items():
    print(f"\n正在训练 {name} 模型...")
    
    # 创建管道
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    
    # 训练模型
    pipeline.fit(X_train, y_train)
    
    # 预测
    y_pred = pipeline.predict(X_test)
    
    # 计算专业指标（数据专家关心的）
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
    
    # 计算准确率指标（业务领导关心的）
    accuracy_metrics = calculate_accuracy_metrics(y_test, y_pred)
    metrics = {**professional_metrics, **accuracy_metrics}
    
    # 保存结果
    results.append(metrics)
    
    # 保存特征重要性（仅适用于有feature_importances_属性的模型）
    if hasattr(model, 'feature_importances_'):
        try:
            # 获取特征名称 - 处理列变换器特征名称
            num_features = numeric_features.copy()
            cat_encoder = preprocessor.named_transformers_['cat']
            if hasattr(cat_encoder, 'get_feature_names_out'):
                cat_features = cat_encoder.get_feature_names_out(categorical_features)
                num_features.extend(cat_features)
            
            # 获取特征重要性
            importances = pipeline.named_steps['model'].feature_importances_
            
            # 保存特征重要性
            feature_importances[name] = pd.DataFrame({
                '特征': num_features,
                '重要性': importances
            }).sort_values('重要性', ascending=False)
        except Exception as e:
            print(f"获取特征重要性失败: {str(e)}")
    
    print(f"{name} 模型评估完成")

# 创建结果数据框
results_df = pd.DataFrame(results)

# 为不同角色创建不同视图
# 1. 给领导的视图 - 关注直观准确率
leader_view = results_df[['模型', '准确率(±5%)', '准确率(±10%)', '准确率(±15%)', '90%样本误差<']].copy()
leader_view.sort_values('准确率(±15%)', ascending=False, inplace=True)

# 格式化百分比
for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)']:
    leader_view[col] = leader_view[col].apply(lambda x: f"{x*100:.1f}%")
leader_view['90%样本误差<'] = leader_view['90%样本误差<'].apply(lambda x: f"{x:.1f}%")

# 2. 给技术团队的视图 - 包含所有指标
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
print("\n指标说明:")
print("(↓) 表示指标越低越好, (↑) 表示指标越高越好")
print("MSE：均方误差，RMSE：均方根误差，MAE：平均绝对误差")
print("MedAE：中位数绝对误差，MaxError：最大误差，MAPE：平均绝对百分比误差")
print("R²：决定系数（越高越好，最大1.0），解释方差：模型解释的数据方差比例")

# 识别最佳模型（基于准确率±15%和R²综合评估）
def combined_score(row):
    """结合业务准确率和技术指标的评分函数"""
    accuracy_score = row['准确率(±15%)'] * 0.5
    r2_score = row['R²(↑)'] * 0.5
    return accuracy_score + r2_score

results_df['综合得分'] = results_df.apply(combined_score, axis=1)
results_df.sort_values('综合得分', ascending=False, inplace=True)
best_model_name = results_df.iloc[0]['模型']

print("\n" + "="*100)
print(f"最佳模型评估：{best_model_name}")
print("="*100)
print(f"综合得分: {results_df.iloc[0]['综合得分']:.4f}")
print(f"准确率(±15%): {results_df.iloc[0]['准确率(±15%)']*100:.1f}%")
print(f"R²: {results_df.iloc[0]['R²(↑)']:.4f}")

# 可视化 - 领导关注的准确率分布
plt.figure(figsize=(10, 6))
leader_acc = leader_view.copy()
# 转换回数值用于绘图
for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)']:
    leader_acc[col] = leader_acc[col].str.rstrip('%').astype(float)

leader_acc.plot(x='模型', y=['准确率(±5%)', '准确率(±10%)', '准确率(±15%)'], 
               kind='bar', figsize=(12, 6))
plt.title('各模型预测准确率比较 (±5%, ±10%, ±15%)')
plt.ylabel('准确率(%)')
plt.xticks(rotation=15)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('accuracy_comparison.png', dpi=300)
print("\n准确率比较图已保存为 'accuracy_comparison.png'")

# 可视化 - 特征重要性
if best_model_name in feature_importances:
    best_importances = feature_importances[best_model_name].head(20)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x='重要性', y='特征', data=best_importances, palette='viridis')
    plt.title(f'{best_model_name} 模型前20个重要特征')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300)
    print("特征重要性图已保存为 'feature_importance.png'")

# 选择三个最佳模型进行优化前后对比
top_models = results_df.head(3)['模型'].tolist()

# 定义优化后的模型参数
optimized_models = {
    "XGBoost": XGBRegressor(
        n_estimators=800,
        learning_rate=0.02,
        max_depth=10,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=0.3,
        n_jobs=-1,
        random_state=42
    ),
    "随机森林": RandomForestRegressor(
        n_estimators=500, 
        max_depth=20, 
        min_samples_split=3,
        min_samples_leaf=2,
        max_features='sqrt',
        n_jobs=-1,
        random_state=42
    ),
    "神经网络": MLPRegressor(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu',
        solver='adam',
        alpha=0.0005,
        batch_size=32,
        max_iter=1000,
        early_stopping=True,
        random_state=42
    )
}

# 创建优化前后的对比图
fig, axes = plt.subplots(3, 2, figsize=(15, 18))
fig.suptitle('最佳模型优化前后对比', fontsize=16, fontweight='bold')

# 存储原始模型预测结果
original_predictions = {}

for i, model_name in enumerate(top_models):
    # 获取原始模型预测
    original_pred = None
    for result in results:
        if result['模型'] == model_name:
            # 重新创建原始模型管道
            original_pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('model', models[model_name])
            ])
            original_pipeline.fit(X_train, y_train)
            original_pred = original_pipeline.predict(X_test)
            original_predictions[model_name] = original_pred
            break
    
    # 训练优化后的模型
    optimized_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', optimized_models[model_name])
    ])
    
    optimized_pipeline.fit(X_train, y_train)
    optimized_pred = optimized_pipeline.predict(X_test)
    
    # 计算R²
    original_r2 = r2_score(y_test, original_pred)
    optimized_r2 = r2_score(y_test, optimized_pred)
    
    # 绘制原始模型散点图
    axes[i, 0].scatter(y_test, original_pred, alpha=0.6, s=30)
    axes[i, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[i, 0].set_xlabel('实际授信额度')
    axes[i, 0].set_ylabel('预测授信额度')
    axes[i, 0].set_title(f'{model_name} (优化前)\nR² = {original_r2:.4f}')
    axes[i, 0].grid(True, linestyle='--', alpha=0.7)
    
    # 绘制优化后模型散点图
    axes[i, 1].scatter(y_test, optimized_pred, alpha=0.6, s=30)
    axes[i, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[i, 1].set_xlabel('实际授信额度')
    axes[i, 1].set_ylabel('预测授信额度')
    axes[i, 1].set_title(f'{model_name} (优化后)\nR² = {optimized_r2:.4f}')
    axes[i, 1].grid(True, linestyle='--', alpha=0.7)
    
    # 添加误差带
    for j in range(2):
        pred = original_pred if j == 0 else optimized_pred
        # 添加±10%误差带
        max_val = max(y_test.max(), pred.max())
        axes[i, j].fill_between([0, max_val], [0, max_val*0.9], [0, max_val*1.1], 
                               color='green', alpha=0.1, label='±10%误差范围')
        axes[i, j].legend()

plt.tight_layout()
plt.savefig('model_optimization_comparison.png', dpi=300, bbox_inches='tight')
print("模型优化前后对比图已保存为 'model_optimization_comparison.png'")

# 添加优化前后性能对比表
optimization_results = []
for model_name in top_models:
    # 获取原始模型性能
    original_perf = next((item for item in results if item['模型'] == model_name), None)
    
    # 训练优化后的模型并评估
    optimized_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', optimized_models[model_name])
    ])
    optimized_pipeline.fit(X_train, y_train)
    optimized_pred = optimized_pipeline.predict(X_test)
    
    # 计算优化后的指标
    optimized_r2 = r2_score(y_test, optimized_pred)
    optimized_mape = mean_absolute_percentage_error(y_test, optimized_pred) * 100
    optimized_accuracy_15 = (np.abs((y_test - optimized_pred) / y_test) <= 0.15).mean()
    
    optimization_results.append({
        '模型': model_name,
        '优化前R²': original_perf['R²(↑)'],
        '优化后R²': optimized_r2,
        'R²提升': optimized_r2 - original_perf['R²(↑)'],
        '优化前准确率(±15%)': original_perf['准确率(±15%)'] * 100,
        '优化后准确率(±15%)': optimized_accuracy_15 * 100,
        '准确率提升': (optimized_accuracy_15 - original_perf['准确率(±15%)']) * 100
    })

# 创建优化对比表
optimization_df = pd.DataFrame(optimization_results)
optimization_df.sort_values('R²提升', ascending=False, inplace=True)

print("\n" + "="*100)
print("模型优化前后性能对比")
print("="*100)
print(tabulate(optimization_df, headers='keys', tablefmt='pretty', showindex=False))
print("\n优化说明:")
print("- XGBoost: 增加树数量，降低学习率，添加正则化")
print("- 随机森林: 增加树数量和深度，调整分裂参数")
print("- 神经网络: 增加隐藏层节点，降低正则化强度，增加迭代次数")

# 保存最佳模型
best_model_pipeline = None
for name, model in models.items():
    if name == best_model_name:
        best_model_pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('model', model)
        ])
        best_model_pipeline.fit(X_train, y_train)
        joblib.dump(best_model_pipeline, 'best_credit_line_model.pkl')
        print(f"最佳模型 ({best_model_name}) 已保存为 'best_credit_line_model.pkl'")

print("\n评估完成!")