import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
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

# 设置字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']  # 支持中文的字体
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
plt.rcParams['mathtext.fontset'] = 'stix'  # 数学符号字体

# 读取数据
df = pd.read_excel('credit_line_dataset/credit_line_data.xlsx', sheet_name='Sheet1')

# 高级数据预处理
class DataPreprocessor:
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.feature_stats = {}
        
    def log(self, message):
        if self.verbose:
            print(f"[预处理] {message}")
    
    def handle_datetime_features(self, df):
        """处理日期特征"""
        self.log("处理日期特征...")
        df['application_date'] = pd.to_datetime(df['application_date'])
        df['application_year'] = df['application_date'].dt.year
        df['application_month'] = df['application_date'].dt.month
        df['application_weekday'] = df['application_date'].dt.weekday
        df['is_weekend'] = df['application_weekday'].isin([5, 6]).astype(int)
        return df
    
    def encode_ordinal_features(self, df):
        """有序编码分类特征"""
        self.log("有序编码分类特征...")
        # 渠道类型编码
        channel_mapping = {
            '全国连锁': 4, '区域连锁': 3, 'O2O': 2, '传统': 1
        }
        df['channel_type_encoded'] = df['channel_type'].map(channel_mapping)
        
        # 信用评级编码
        credit_rating_order = [
            'AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC', 'CC', 'C', 'D'
        ]
        credit_mapping = {rating: i for i, rating in enumerate(credit_rating_order, 1)}
        df['credit_rating_encoded'] = df['credit_rating'].map(credit_mapping)
        return df
    
    def process_dict_features(self, df):
        """处理字典类型特征"""
        self.log("处理产品线比例字典...")
        product_cols = ['空调', '智屏', '白家电', '门锁']
        for col in product_cols:
            df[f'prod_ratio_{col}'] = df['product_line_ratio'].apply(
                lambda x: x.get(col, 0) if isinstance(x, dict) else 0
            )
            # 添加比例检查
            invalid_ratio = (df[f'prod_ratio_{col}'] < 0) | (df[f'prod_ratio_{col}'] > 1)
            if invalid_ratio.any():
                self.log(f"警告: {col}比例有{invalid_ratio.sum()}条异常值")
        return df
    
    def detect_outliers(self, df, cols, method='iqr', threshold=3):
        """检测和处理异常值"""
        self.log(f"检测{cols}的异常值...")
        for col in cols:
            if method == 'iqr':
                # IQR方法
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - threshold * iqr
                upper_bound = q3 + threshold * iqr
            else:
                # Z-score方法
                mean = df[col].mean()
                std = df[col].std()
                lower_bound = mean - threshold * std
                upper_bound = mean + threshold * std
            
            outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
            if outliers.any():
                self.log(f"发现{col}有{outliers.sum()}个异常值")
                # 记录统计信息
                self.feature_stats[col] = {
                    'outliers': outliers.sum(),
                    'lower_bound': lower_bound,
                    'upper_bound': upper_bound
                }
                # 缩尾处理
                df[col] = np.where(df[col] < lower_bound, lower_bound, 
                                 np.where(df[col] > upper_bound, upper_bound, df[col]))
        return df
    
    def create_composite_features(self, df):
        """创建综合特征"""
        self.log("创建综合特征...")
        # 销售稳定性指标
        df['sales_stability'] = df['last_month_sales'] / (1 + np.abs(df['sales_growth_3m']))
        
        # 财务杠杆指标
        df['financial_leverage'] = df['debt_to_assets'] * df['current_ratio']
        
        # 添加时间相关特征（仅在employee_count存在时计算）
        if 'employee_count' in df.columns:
            df['sales_per_employee'] = df['last_month_sales'] / (df['employee_count'] + 1)
        else:
            self.log("警告: employee_count列不存在，跳过计算人均销售额")
        return df
    
    def check_data_quality(self, df):
        """数据质量检查"""
        self.log("执行数据质量检查...")
        # 检查缺失值
        missing = df.isnull().sum()
        if missing.any():
            self.log(f"警告: 发现缺失值\n{missing[missing > 0]}")
        
        # 检查数值范围
        numeric_cols = df.select_dtypes(include=np.number).columns
        for col in numeric_cols:
            if df[col].min() < 0 and 'ratio' not in col.lower():
                self.log(f"警告: {col}有负值")
        return df
    
    def preprocess(self, df):
        """执行完整预处理流程"""
        self.log("开始数据预处理")
        df = df.copy()
        
        # 处理流程
        df = self.handle_datetime_features(df)
        df = self.encode_ordinal_features(df) 
        df = self.process_dict_features(df)
        
        # 处理异常值
        numeric_cols = ['credit_line', 'last_month_sales', 'sales_growth_3m', 
                       'debt_to_assets', 'current_ratio']
        df = self.detect_outliers(df, numeric_cols)
        
        # 特征工程
        df = self.create_composite_features(df)
        
        # 数据质量检查
        df = self.check_data_quality(df)
        
        # 删除原始列
        drop_cols = [
            'client_id', 'application_date', 'channel_type',
            'product_line', 'product_line_ratio',
            'credit_line_category', 'credit_rating'
        ]
        df = df.drop(columns=drop_cols)
        
        self.log("预处理完成")
        return df

# 创建带时间戳的输出目录
from datetime import datetime
output_dir = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(output_dir, exist_ok=True)
print(f"所有结果将保存至: {output_dir}")

# 应用高级预处理
print("正在预处理数据...")
preprocessor = DataPreprocessor(verbose=True)
df = preprocessor.preprocess(df)

# 定义特征和目标变量
X = df.drop(columns=['credit_line'])
y = df['credit_line']

# 定义特征处理流程
categorical_features = ['region', 'reconciliation_status']
ordinal_features = []  # 已在预处理中编码
numeric_features = [
    col for col in X.columns if col not in categorical_features + ordinal_features
]

# 验证并转换特征类型
print("\n特征预处理验证:")
for col in categorical_features:
    if col in X.columns:
        X[col] = X[col].astype('category')
        print(f"- 转换 {col} 为category类型")
    else:
        print(f"! 警告: 分类特征 {col} 不存在")

print("\n最终特征类型:")
for col in X.columns:
    dtype = '数值型' if col in numeric_features else ('分类型' if col in categorical_features else '其他')
    print(f"{col}: {dtype} ({X[col].dtype})")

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

from sklearn.model_selection import RandomizedSearchCV, KFold
from lightgbm import LGBMRegressor

# 模型配置
def get_model_configs():
    """返回模型配置和参数搜索空间"""
    return {
        "XGBoost": {
            'model': XGBRegressor(
                n_jobs=-1,
                random_state=42,
                eval_metric='mae',
                enable_categorical=True,
                tree_method='hist'
            ).set_params(**{
                'enable_categorical': True,
                'validate_parameters': True
            }),
            'params': {
                'n_estimators': [300, 500, 800],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [6, 8, 10],
                'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0],
                'reg_alpha': [0, 0.1, 0.5],
                'reg_lambda': [0, 0.1, 1.0]
            }
        },
        "随机森林": {
            'model': RandomForestRegressor(
                n_jobs=-1,
                random_state=42
            ),
            'params': {
                'n_estimators': [200, 300, 500],
                'max_depth': [10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None]
            }
        },
        "LightGBM": {
            'model': LGBMRegressor(
                random_state=42,
                n_jobs=-1,
                verbose=-1
            ),
            'params': {
                'n_estimators': [200, 300, 500],
                'learning_rate': [0.01, 0.05, 0.1],
                'num_leaves': [31, 63, 127],
                'max_depth': [5, 10, 15],
                'min_child_samples': [20, 50, 100],
                'reg_alpha': [0, 0.1, 0.5],
                'reg_lambda': [0, 0.1, 1.0]
            }
        }
    }

# 初始化模型训练
print("\n开始模型训练和调参...")
model_configs = get_model_configs()
models = {name: config['model'] for name, config in model_configs.items()}
results = []
feature_importances = {}

# 5折交叉验证
cv = KFold(n_splits=5, shuffle=True, random_state=42)

for name, config in model_configs.items():
    print(f"\n训练 {name} 模型...")
    
    # 参数搜索
    search = RandomizedSearchCV(
        estimator=config['model'],
        param_distributions=config['params'],
        n_iter=30,
        cv=cv,
        scoring='neg_mean_absolute_error',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    # 创建完整管道（包含预处理和模型）
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', search)
    ])
    
    # 训练模型
    pipeline.fit(X_train, y_train)
    best_model = search.best_estimator_
    
    # 验证特征维度
    X_test_transformed = pipeline.named_steps['preprocessor'].transform(X_test)
    print(f"特征维度验证 - 训练: {pipeline.named_steps['preprocessor'].transform(X_train).shape[1]}, 测试: {X_test_transformed.shape[1]}")
    
    # 使用完整管道进行预测（确保预处理一致）
    y_pred = pipeline.predict(X_test)
    
    # 验证特征维度
    train_features = pipeline.named_steps['preprocessor'].transform(X_train).shape[1]
    test_features = pipeline.named_steps['preprocessor'].transform(X_test).shape[1]
    print(f"特征维度验证 - 训练: {train_features}, 测试: {test_features}")
    
    # 确保预测结果与测试集大小一致
    assert len(y_pred) == len(y_test), f"预测结果与测试集大小不匹配: 预测{len(y_pred)} vs 测试{len(y_test)}"
    assert train_features == test_features, f"特征维度不匹配: 训练{train_features} vs 测试{test_features}"
    
    # 计算指标
    metrics = {
        '模型': name,
        '最佳参数': search.best_params_,
        'MAE': mean_absolute_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred),
        'MAPE': mean_absolute_percentage_error(y_test, y_pred) * 100
    }
    
    # 计算业务准确率
    ape = np.abs((y_test - y_pred) / y_test)
    for threshold in [0.05, 0.1, 0.15, 0.2]:
        metrics[f'准确率(±{int(threshold*100)}%)'] = (ape <= threshold).mean()
    
    results.append(metrics)
    
    # 保存特征重要性
    if hasattr(best_model, 'feature_importances_'):
        try:
            # 获取特征名称
            num_features = numeric_features.copy()
            cat_encoder = preprocessor.named_transformers_['cat']
            if hasattr(cat_encoder, 'get_feature_names_out'):
                cat_features = cat_encoder.get_feature_names_out(categorical_features)
                num_features.extend(cat_features)
            
            # 保存特征重要性
            feature_importances[name] = pd.DataFrame({
                '特征': num_features,
                '重要性': best_model.feature_importances_
            }).sort_values('重要性', ascending=False)
        except Exception as e:
            print(f"获取{name}特征重要性失败: {str(e)}")
    
    print(f"{name} 训练完成 - 最佳MAE: {-search.best_score_:.4f}")

def calculate_accuracy_metrics(y_true, y_pred):
    """计算业务准确率指标"""
    ape = np.abs((y_true - y_pred) / y_true)  # 绝对百分比误差
    return {
        '准确率(±5%)': (ape <= 0.05).mean(),
        '准确率(±10%)': (ape <= 0.10).mean(),
        '准确率(±15%)': (ape <= 0.15).mean(),
        '准确率(±20%)': (ape <= 0.20).mean(),
        '90%样本误差<': np.percentile(ape, 90)
    }

# 评估指标计算类
class ModelEvaluator:
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.metrics_history = []
        
    def log(self, message):
        if self.verbose:
            print(f"[评估] {message}")
    
    def calculate_metrics(self, y_true, y_pred):
        """计算全面的评估指标"""
        # 计算绝对误差
        abs_error = np.abs(y_true - y_pred)
        ape = abs_error / y_true  # 绝对百分比误差
        
        metrics = {
            # 基础指标
            'MAE': mean_absolute_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAPE': mean_absolute_percentage_error(y_true, y_pred) * 100,
            'R2': r2_score(y_true, y_pred),
            '解释方差': explained_variance_score(y_true, y_pred),
            
            # 业务准确率
            '准确率(±5%)': (ape <= 0.05).mean(),
            '准确率(±10%)': (ape <= 0.10).mean(),
            '准确率(±15%)': (ape <= 0.15).mean(),
            '准确率(±20%)': (ape <= 0.20).mean(),
            
            # 误差分布
            '最大误差': np.max(abs_error),
            '90%分位误差': np.percentile(abs_error, 90),
            '75%分位误差': np.percentile(abs_error, 75),
            '中位误差': np.median(abs_error),
            
            # 百分比误差分布
            '最大百分比误差': np.max(ape) * 100,
            '90%分位百分比误差': np.percentile(ape, 90) * 100,
            '75%分位百分比误差': np.percentile(ape, 75) * 100,
            '中位百分比误差': np.median(ape) * 100
        }
        
        # 保存历史记录
        self.metrics_history.append(metrics)
        return metrics
    
    def plot_error_distribution(self, y_true, y_pred, model_name, save_path=None):
        """绘制误差分布图"""
        plt.figure(figsize=(15, 5))
        
        # 计算误差
        errors = y_pred - y_true
        ape = np.abs(errors) / y_true * 100  # 百分比误差
        
        # 误差分布直方图
        plt.subplot(1, 2, 1)
        sns.histplot(errors, kde=True, bins=50)
        plt.axvline(x=0, color='r', linestyle='--')
        plt.title(f'{model_name} - 误差分布')
        plt.xlabel('预测误差 (实际值 - 预测值)')
        plt.ylabel('样本数量')
        
        # 百分比误差分布
        plt.subplot(1, 2, 2)
        sns.histplot(ape, kde=True, bins=50)
        plt.axvline(x=0, color='r', linestyle='--')
        plt.title(f'{model_name} - 百分比误差分布')
        plt.xlabel('百分比误差 (%)')
        plt.ylabel('样本数量')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.log(f"误差分布图已保存至: {save_path}")
        plt.close()
    
    def plot_residuals(self, y_true, y_pred, model_name, save_path=None):
        """绘制残差图"""
        plt.figure(figsize=(8, 6))
        residuals = y_true - y_pred
        plt.scatter(y_pred, residuals, alpha=0.5)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.title(f'{model_name} - 残差图')
        plt.xlabel('预测值')
        plt.ylabel('残差 (实际值 - 预测值)')
        plt.grid(True, linestyle='--', alpha=0.7)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.log(f"残差图已保存至: {save_path}")
        plt.close()
    
    def generate_report(self, metrics, model_name, output_dir='reports'):
        """生成评估报告"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 创建DataFrame便于展示
        report_df = pd.DataFrame([metrics]).T.reset_index()
        report_df.columns = ['指标', '值']
        
        # 格式化输出
        formatted_df = report_df.copy()
        for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)', '准确率(±20%)']:
            if col in formatted_df['指标'].values:
                formatted_df.loc[formatted_df['指标'] == col, '值'] = formatted_df.loc[formatted_df['指标'] == col, '值'].apply(lambda x: f"{x*100:.1f}%")
        
        for col in ['MAPE', '最大百分比误差', '90%分位百分比误差', '75%分位百分比误差', '中位百分比误差']:
            if col in formatted_df['指标'].values:
                formatted_df.loc[formatted_df['指标'] == col, '值'] = formatted_df.loc[formatted_df['指标'] == col, '值'].apply(lambda x: f"{x:.1f}%")
        
        # 保存报告
        report_path = os.path.join(output_dir, f"{model_name}_report.csv")
        formatted_df.to_csv(report_path, index=False)
        self.log(f"评估报告已保存至: {report_path}")
        
        return formatted_df

# 初始化评估器
evaluator = ModelEvaluator(verbose=True)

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
        'R2(↑)': r2_score(y_test, y_pred),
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
tech_view.sort_values('R2(↑)', ascending=False, inplace=True)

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
print(tabulate(tech_view, headers='keys', tablefmt='grid', showindex=False))
print("\n指标说明:")
print("(↓) 表示指标越低越好, (↑) 表示指标越高越好")
print("MSE：均方误差，RMSE：均方根误差，MAE：平均绝对误差")
print("MedAE：中位数绝对误差，MaxError：最大误差，MAPE：平均绝对百分比误差")
print("R²：决定系数（越高越好，最大1.0），解释方差：模型解释的数据方差比例")

# 识别最佳模型（基于准确率±15%和R²综合评估）
def combined_score(row):
    """结合业务准确率和技术指标的评分函数"""
    accuracy_score = row['准确率(±15%)'] * 0.5
    r2_score = row['R2(↑)'] * 0.5
    return accuracy_score + r2_score

results_df['综合得分'] = results_df.apply(combined_score, axis=1)
results_df.sort_values('综合得分', ascending=False, inplace=True)
best_model_name = results_df.iloc[0]['模型']

print("\n" + "="*100)
print(f"最佳模型评估：{best_model_name}")
print("="*100)
print(f"综合得分: {results_df.iloc[0]['综合得分']:.4f}")
print(f"准确率(±15%): {results_df.iloc[0]['准确率(±15%)']*100:.1f}%")
print(f"R2: {results_df.iloc[0]['R2(↑)']:.4f}")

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
plt.savefig(os.path.join(output_dir, 'accuracy_comparison.png'), dpi=300)
print(f"\n准确率比较图已保存为 '{os.path.join(output_dir, 'accuracy_comparison.png')}'")

# 可视化 - 特征重要性
if best_model_name in feature_importances:
    best_importances = feature_importances[best_model_name].head(20)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x='重要性', y='特征', data=best_importances, palette='viridis')
    plt.title(f'{best_model_name} 模型前20个重要特征')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300)
    print(f"特征重要性图已保存为 '{os.path.join(output_dir, 'feature_importance.png')}'")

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
    "LightGBM": LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=15,
        min_child_samples=30,
        reg_alpha=0.1,
        reg_lambda=0.3,
        n_jobs=-1,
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
plt.savefig(os.path.join(output_dir, 'model_optimization_comparison.png'), dpi=300, bbox_inches='tight')
print(f"模型优化前后对比图已保存为 '{os.path.join(output_dir, 'model_optimization_comparison.png')}'")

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
        '优化前R²': original_perf['R2'],
        '优化后R²': optimized_r2,
        'R²提升': optimized_r2 - original_perf['R2'],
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

# 检查最佳模型是否在原始模型中
if best_model_name in models:
    # 使用原始模型
    best_model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', models[best_model_name])
    ])
    print(f"正在保存原始最佳模型: {best_model_name}")
elif best_model_name in optimized_models:
    # 使用优化后的模型
    best_model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', optimized_models[best_model_name])
    ])
    print(f"正在保存优化后的最佳模型: {best_model_name}")
else:
    print(f"警告：最佳模型 {best_model_name} 未找到对应的模型对象")

if best_model_pipeline:
    best_model_pipeline.fit(X_train, y_train)
    model_save_path = os.path.join(output_dir, 'best_credit_line_model.pkl')
    joblib.dump(best_model_pipeline, model_save_path)
    print(f"最佳模型 ({best_model_name}) 已保存为 '{model_save_path}'")
    
    # 验证模型文件是否成功保存
    if os.path.exists(model_save_path):
        file_size = os.path.getsize(model_save_path)
        print(f"模型文件保存成功，文件大小: {file_size:,} 字节")
    else:
        print("错误：模型文件保存失败！")

# 保存模型评估指标到Excel文件
print("\n" + "="*100)
print("保存模型评估指标到Excel文件")
print("="*100)

try:
    # 创建Excel写入器
    excel_path = os.path.join(output_dir, 'model_evaluation_results.xlsx')
    
    # 准备要保存的数据
    # 1. 领导视图（去除格式化，保留数值）
    leader_view_numeric = leader_view.copy()
    for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)', '90%样本误差<']:
        if col in leader_view_numeric.columns:
            leader_view_numeric[col] = leader_view_numeric[col].str.rstrip('%').astype(float)
    
    # 2. 技术视图（已经是数值格式）
    tech_view_clean = tech_view.copy()
    
    # 3. 优化对比表
    optimization_clean = optimization_df.copy()
    
    # 4. 完整评估结果
    results_clean = results_df.copy()
    
    # 5. 最佳模型信息
    best_model_info = pd.DataFrame([{
        '最佳模型': best_model_name,
        '综合得分': results_df.iloc[0]['综合得分'],
        '准确率(±15%)': results_df.iloc[0]['准确率(±15%)'] * 100,
        'R2': results_df.iloc[0]['R2(↑)'],
        '保存时间': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }])
    
    # 保存到Excel
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        leader_view_numeric.to_excel(writer, sheet_name='领导视图', index=False)
        tech_view_clean.to_excel(writer, sheet_name='技术视图', index=False)
        optimization_clean.to_excel(writer, sheet_name='优化对比', index=False)
        results_clean.to_excel(writer, sheet_name='完整评估结果', index=False)
        best_model_info.to_excel(writer, sheet_name='最佳模型', index=False)
    
    print(f"模型评估指标已保存到 '{excel_path}'")
    print("Excel文件包含以下工作表:")
    print("- 领导视图：领导关注的核心指标（数值格式）")
    print("- 技术视图：完整的技术评估指标")
    print("- 优化对比：模型优化前后性能对比")
    print("- 完整评估结果：所有模型的详细评估数据")
    print("- 最佳模型：最佳模型信息和保存时间")
    
except Exception as e:
    print(f"保存Excel文件时出错: {e}")
    # 如果Excel保存失败，尝试保存为CSV文件
    try:
        csv_path = os.path.join(output_dir, 'model_evaluation_results.csv')
        results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"已回退保存为CSV文件: '{csv_path}'")
    except Exception as csv_error:
        print(f"CSV文件保存也失败: {csv_error}")

print("\n评估完成!")
