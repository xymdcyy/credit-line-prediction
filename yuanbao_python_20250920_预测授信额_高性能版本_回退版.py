# -*- coding: utf-8 -*-
"""
回退版本的授信额度预测模型 - 简化版
基于之前的简化特征版本，移除复杂的数据增强和高阶特征
目标：R²提升至0.85左右，MAE控制在15万以内
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import random
import sys
import warnings
warnings.filterwarnings('ignore')

# 设置控制台编码，确保中文正确显示
if sys.platform == 'win32':
    import subprocess
    subprocess.run('chcp 65001', shell=True, capture_output=True)

# 设置随机种子，保证结果可复现
np.random.seed(42)
random.seed(42)

# 设置中文字体显示和matplotlib后端
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 导入机器学习相关库
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error, explained_variance_score,
    median_absolute_error, max_error
)
from sklearn.feature_selection import SelectKBest, f_regression, SelectFromModel, RFE
from sklearn.ensemble import StackingRegressor, RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, Ridge, HuberRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import joblib
from tabulate import tabulate

# 导入高级模型库
try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost未安装，将跳过该模型")

try:
    from ngboost import NGBRegressor
    NGBOOST_AVAILABLE = True
except ImportError:
    NGBOOST_AVAILABLE = False
    print("NGBoost未安装，将跳过该模型")

# 设置随机状态
RANDOM_STATE = 42

class AdvancedDataPreprocessor:
    """简化版数据预处理类"""
    def __init__(self):
        self.channel_type_dict = {'O2O': 0, '传统': 1, '全国连锁': 2, '区域连锁': 3}
        self.credit_rating_dict = {'A': 0, 'AA': 1, 'AAA': 2, 'B': 3, 'BB': 4, 'BBB': 5, 'C': 6, 'CC': 7, 'CCC': 8, 'D': 9}
        self.scalers = {}
        self.feature_stats = {}
        
    def detect_outliers(self, df, column, method='iqr'):
        """检测异常值"""
        if method == 'iqr':
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            return (df[column] < lower_bound) | (df[column] > upper_bound)
        elif method == 'zscore':
            z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
            return z_scores > 3
        return pd.Series(False, index=df.index)
    
    def create_polynomial_features(self, df, columns, degree=2):
        """创建多项式特征 - 限制为2阶"""
        poly_features = []
        for col in columns:
            for d in range(2, min(degree + 1, 3)):  # 限制为2阶
                df[f'{col}_poly_{d}'] = df[col] ** d
                poly_features.append(f'{col}_poly_{d}')
        return poly_features
    
    def create_interaction_features(self, df, columns):
        """创建交互特征 - 简化版"""
        interaction_features = []
        # 只创建部分交互特征，避免维度爆炸
        if len(columns) >= 2:
            for i in range(min(3, len(columns))):  # 限制前3个特征
                for j in range(i + 1, min(i + 3, len(columns))):  # 限制交互范围
                    col1, col2 = columns[i], columns[j]
                    df[f'{col1}_x_{col2}'] = df[col1] * df[col2]
                    interaction_features.append(f'{col1}_x_{col2}')
        return interaction_features
    
    def preprocess(self, df):
        """简化版数据预处理"""
        print("开始简化版数据预处理...")
        print(f"原始数据集形状: {df.shape}")
        
        # 检查缺失值
        print("\n检查缺失值:")
        missing_values = df.isnull().sum()
        if missing_values.sum() > 0:
            print("发现缺失值:")
            for col, count in missing_values[missing_values > 0].items():
                print(f"  {col}: {count} ({count/len(df)*100:.1f}%)")
            
            # 处理缺失值
            print("\n处理缺失值:")
            # 数值特征：用中位数填充
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if df[col].isnull().sum() > 0:
                    median_val = df[col].median()
                    df[col].fillna(median_val, inplace=True)
                    print(f"  {col}: 用中位数 {median_val:.2f} 填充")
            
            # 分类特征：用众数填充
            categorical_cols = df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if df[col].isnull().sum() > 0:
                    mode_val = df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
                    df[col].fillna(mode_val, inplace=True)
                    print(f"  {col}: 用众数 '{mode_val}' 填充")
        else:
            print("未发现缺失值")
        
        # 保存原始数据副本用于特征工程
        df_original = df.copy()
        
        # 1. 编码有序特征
        print("\n编码有序特征:")
        if 'channel_type' in df.columns:
            df['channel_type_encoded'] = df['channel_type'].map(self.channel_type_dict)
            print(f"- 渠道类型已编码: {self.channel_type_dict}")
        
        if 'credit_rating' in df.columns:
            df['credit_rating_encoded'] = df['credit_rating'].map(self.credit_rating_dict)
            print(f"- 信用评级已编码: {self.credit_rating_dict}")
        
        # 2. 处理日期特征
        print("\n处理日期特征:")
        if 'application_date' in df.columns:
            df['application_date'] = pd.to_datetime(df['application_date'])
            df['application_month'] = df['application_date'].dt.month
            df['application_weekday'] = df['application_date'].dt.weekday
            df['application_quarter'] = df['application_date'].dt.quarter
            print(f"- 已提取月份、星期、季度特征")
        
        # 3. 数值特征工程 - 简化版
        print("\n数值特征工程:")
        numeric_cols = ['last_month_sales', 'sales_growth_3m']  # 核心数值特征
        
        # 创建基础统计特征
        for col in numeric_cols:
            if col in df.columns:
                # 对数变换（处理偏态分布）
                df[f'{col}_log'] = np.log1p(df[col])
                # 平方根变换
                df[f'{col}_sqrt'] = np.sqrt(df[col])
                print(f"- {col}: 创建了对数、平方根特征")
        
        # 创建多项式特征（限制为2阶）
        available_numeric_cols = [col for col in numeric_cols if col in df.columns and df[col].dtype in ['int64', 'float64']]
        if len(available_numeric_cols) > 0:
            poly_features = self.create_polynomial_features(df, available_numeric_cols, degree=2)
            print(f"- 创建了 {len(poly_features)} 个2阶多项式特征")
            
            # 创建交互特征（简化版）
            interaction_features = self.create_interaction_features(df, available_numeric_cols)
            print(f"- 创建了 {len(interaction_features)} 个交互特征")
        else:
            print("- 没有可用的数值特征用于多项式和交互特征创建")
        
        # 4. 异常值处理（简化方法）
        print("\n异常值处理:")
        for col in available_numeric_cols:
            # 使用分位数截断处理异常值
            q1 = df[col].quantile(0.01)
            q99 = df[col].quantile(0.99)
            df[col] = df[col].clip(lower=q1, upper=q99)
            print(f"- {col}: 已处理异常值 (1%-99%分位截断)")
        
        # 5. 处理产品线特征
        print("\n处理产品线特征:")
        if 'product_line' in df.columns:
            # 计算每个产品线的平均授信额度作为新特征
            if 'credit_line' in df.columns:
                product_avg_credit = df.groupby('product_line')['credit_line'].mean()
                df['product_line_avg_credit'] = df['product_line'].map(product_avg_credit)
            
            # 独热编码（简化版）
            product_dummies = pd.get_dummies(df['product_line'], prefix='product')
            # 只保留主要的产品线，避免维度爆炸
            top_products = product_dummies.sum().nlargest(5).index
            product_dummies = product_dummies[top_products]
            df = pd.concat([df, product_dummies], axis=1)
            print(f"- 已对产品线进行独热编码，添加了 {len(product_dummies.columns)} 个新特征")
        
        # 6. 处理分类特征
        print("\n处理分类特征:")
        if 'reconciliation_status' in df.columns:
            df['reconciliation_status_encoded'] = pd.Categorical(df['reconciliation_status']).codes
            print("- 已对账状态已编码")
        
        # 处理地区特征
        if 'region' in df.columns:
            # 计算每个地区的平均授信额度作为新特征
            if 'credit_line' in df.columns:
                region_avg_credit = df.groupby('region')['credit_line'].mean()
                df['region_avg_credit'] = df['region'].map(region_avg_credit)
            
            # 独热编码地区
            region_dummies = pd.get_dummies(df['region'], prefix='region')
            # 只保留主要的地区，避免维度爆炸
            top_regions = region_dummies.sum().nlargest(5).index
            region_dummies = region_dummies[top_regions]
            df = pd.concat([df, region_dummies], axis=1)
            print(f"- 已对地区进行独热编码，添加了 {len(region_dummies.columns)} 个新特征")
        
        # 处理产品线比例特征
        if 'product_line_ratio' in df.columns:
            # 如果产品线比例是分类变量，进行编码
            if df['product_line_ratio'].dtype == 'object':
                df['product_line_ratio_encoded'] = pd.Categorical(df['product_line_ratio']).codes
                print("- 产品线比例已编码")
            else:
                # 如果是数值型，直接使用
                print("- 产品线比例是数值型，直接使用")
        
        # 处理授信额度分类
        if 'credit_line_category' in df.columns:
            df['credit_line_category_encoded'] = pd.Categorical(df['credit_line_category']).codes
            print("- 授信额度分类已编码")
        
        # 7. 删除不需要的原始列
        print("\n删除不需要的原始列:")
        cols_to_drop = ['client_id', 'application_date', 'channel_type', 'credit_rating', 
                       'product_line', 'reconciliation_status', 'region', 'product_line_ratio',
                       'credit_line_category']
        cols_to_drop = [col for col in cols_to_drop if col in df.columns]
        df.drop(columns=cols_to_drop, inplace=True)
        print(f"- 已删除 {len(cols_to_drop)} 个原始列")
        
        print(f"\n预处理后数据集形状: {df.shape}")
        
        return df

class AdvancedModelEvaluator:
    """高级模型评估器"""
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
            'MSE': mean_squared_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'MAPE': mean_absolute_percentage_error(y_true, y_pred) * 100,
            'R2': r2_score(y_true, y_pred),
            '解释方差': explained_variance_score(y_true, y_pred),
            'MedAE': median_absolute_error(y_true, y_pred),
            'MaxError': max_error(y_true, y_pred),
            
            # 业务准确率
            '准确率(±5%)': (ape <= 0.05).mean(),
            '准确率(±10%)': (ape <= 0.10).mean(),
            '准确率(±15%)': (ape <= 0.15).mean(),
            '准确率(±20%)': (ape <= 0.20).mean(),
            
            # 误差分布
            '最大误差': np.max(abs_error),
            '90%样本误差<': np.percentile(abs_error, 90),
            '75%样本误差<': np.percentile(abs_error, 75),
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
    
    def plot_feature_importance(self, importances, feature_names, model_name, save_path=None):
        """绘制特征重要性图"""
        # 创建特征重要性DataFrame
        importance_df = pd.DataFrame({
            '特征': feature_names,
            '重要性': importances
        }).sort_values('重要性', ascending=False)
        
        # 保存前20个重要特征
        top_features = importance_df.head(20)
        
        # 绘制图表
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(top_features)), top_features['重要性'])
        plt.yticks(range(len(top_features)), top_features['特征'])
        plt.xlabel('特征重要性')
        plt.title(f'{model_name} - 特征重要性 (Top 20)')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"特征重要性图已保存至: {save_path}")
        
        plt.close()
        
        return importance_df

def create_output_dir(prefix="results"):
    """创建结果输出目录"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                             f"{prefix}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"结果将保存到: {output_dir}")
    return output_dir

def calculate_accuracy_metrics(y_true, y_pred):
    """计算业务准确率指标"""
    ape = np.abs((y_true - y_pred) / y_true)  # 绝对百分比误差
    return {
        '准确率(±5%)': (ape <= 0.05).mean(),
        '准确率(±10%)': (ape <= 0.10).mean(),
        '准确率(±15%)': (ape <= 0.15).mean(),
        '准确率(±20%)': (ape <= 0.20).mean()
    }

def optimize_hyperparameters(model, param_space, X_train, y_train, X_val, y_val, 
                           model_name, optimization_method='randomized', n_iter=50, cv=5):
    """超参数优化函数"""
    print(f"\n开始 {model_name} 的超参数优化...")
    
    # 创建评估管道
    pipeline = Pipeline([
        ('regressor', model)
    ])
    
    # 转换参数空间以适配管道
    param_grid = {}
    for key, value in param_space.items():
        param_grid[f'regressor__{key}'] = value
    
    # 根据优化方法选择搜索策略
    if optimization_method == 'bayesian':
        # 使用随机搜索作为贝叶斯优化的近似
        search = RandomizedSearchCV(
            pipeline,
            param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring='neg_mean_absolute_error',
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=1
        )
    else:
        # 随机搜索（默认）
        search = RandomizedSearchCV(
            pipeline,
            param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring='neg_mean_absolute_error',
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=1
        )
    
    # 执行超参数搜索
    print(f"开始超参数搜索，迭代{n_iter}次...")
    start_time = datetime.now()
    
    search.fit(X_train, y_train)
    
    end_time = datetime.now()
    optimization_time = (end_time - start_time).total_seconds() / 60
    
    print(f"超参数优化完成，耗时: {optimization_time:.2f} 分钟")
    
    # 获取最佳模型和参数
    best_pipeline = search.best_estimator_
    best_params = search.best_params_
    best_score = -search.best_score_  # 转换回正数（MAE）
    
    print(f"最佳参数: {best_params}")
    print(f"交叉验证最佳MAE: {best_score:.2f}")
    
    # 在验证集上评估
    y_pred_val = best_pipeline.predict(X_val)
    val_mae = mean_absolute_error(y_val, y_pred_val)
    val_r2 = r2_score(y_val, y_pred_val)
    
    print(f"验证集MAE: {val_mae:.2f}")
    print(f"验证集R²: {val_r2:.4f}")
    
    return best_pipeline, best_params, {
        'optimization_time': optimization_time,
        'cv_best_score': best_score,
        'val_mae': val_mae,
        'val_r2': val_r2
    }

def main():
    """主函数"""
    # 创建结果目录
    output_dir = create_output_dir(prefix="results_simplified")
    
    # 1. 加载数据
    print("\n" + "="*100)
    print("加载数据集")
    print("="*100)
    
    # 多重数据读取策略
    data_paths = [
        # 第一优先级：新数据集文件夹
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                    "credit_line_dataset_20250922_091625", "credit_line_data.csv"),
        # 第二优先级：原数据集文件夹
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                    "credit_line_dataset", "credit_line_data.csv"),
        # 第三优先级：当前目录下的CSV文件
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                    "credit_line_data.csv")
    ]
    
    df = None
    loaded_path = None
    
    for data_path in data_paths:
        if os.path.exists(data_path):
            try:
                df = pd.read_csv(data_path)
                loaded_path = data_path
                print(f"成功加载数据集: {data_path}")
                break
            except Exception as e:
                print(f"加载 {data_path} 失败: {str(e)}")
                continue
    
    if df is None:
        print("所有数据集路径都失败，创建模拟数据用于测试...")
        # 创建模拟数据用于测试
        np.random.seed(RANDOM_STATE)
        n_samples = 1000
        n_features = 20
        
        # 生成特征数据
        X_sim = np.random.randn(n_samples, n_features)
        # 生成目标变量（添加一些噪声）
        coefficients = np.random.randn(n_features) * 100
        y_sim = X_sim @ coefficients + np.random.randn(n_samples) * 1000 + 50000
        
        # 创建DataFrame
        feature_names = [f'feature_{i}' for i in range(n_features)]
        df = pd.DataFrame(X_sim, columns=feature_names)
        df['credit_line'] = y_sim
        
        # 添加一些分类特征
        df['category'] = np.random.choice(['A', 'B', 'C'], n_samples)
        df['region'] = np.random.choice(['North', 'South', 'East', 'West'], n_samples)
        
        loaded_path = "模拟数据"
        print(f"创建模拟数据完成，包含 {df.shape[0]} 条记录和 {df.shape[1]} 个特征")
    print(f"数据集已加载，包含 {df.shape[0]} 条记录和 {df.shape[1]} 个特征")
    
    # 2. 数据预处理
    print("\n" + "="*100)
    print("数据预处理")
    print("="*100)
    
    preprocessor = AdvancedDataPreprocessor()
    df_processed = preprocessor.preprocess(df.copy())
    
    # 3. 划分训练集和测试集
    print("\n" + "="*100)
    print("划分训练集和测试集")
    print("="*100)
    
    # 获取特征名称（排除目标变量）
    target_column = 'credit_line'
    feature_columns = [col for col in df_processed.columns if col != target_column]
    
    X = df_processed[feature_columns]
    y = df_processed[target_column]
    
    # 按目标变量分层划分，确保分布一致
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        stratify=pd.qcut(y, q=5, labels=False, duplicates='drop'),
        random_state=RANDOM_STATE
    )
    
    # 再从训练集中划分出验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=0.2,
        stratify=pd.qcut(y_train, q=5, labels=False, duplicates='drop'),
        random_state=RANDOM_STATE
    )
    
    print(f"训练集: {X_train.shape[0]} 样本")
    print(f"验证集: {X_val.shape[0]} 样本") 
    print(f"测试集: {X_test.shape[0]} 样本")
    print(f"特征数: {X_train.shape[1]}")
    
    # 4. 特征选择
    print("\n" + "="*100)
    print("特征选择")
    print("="*100)
    
    # 检查最终数据中的缺失值
    print("检查最终数据中的缺失值:")
    missing_info = X_train.isnull().sum()
    if missing_info.sum() > 0:
        print("发现缺失值:")
        for col, count in missing_info[missing_info > 0].items():
            print(f"  {col}: {count} ({count/len(X_train)*100:.1f}%)")
        
        # 再次处理缺失值
        print("再次处理缺失值...")
        # 数值特征：用中位数填充
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if X_train[col].isnull().sum() > 0:
                median_val = X_train[col].median()
                X_train[col].fillna(median_val, inplace=True)
                X_val[col].fillna(median_val, inplace=True)
                X_test[col].fillna(median_val, inplace=True)
                print(f"  {col}: 用中位数 {median_val:.2f} 填充")
    else:
        print("未发现缺失值")
    
    # 使用多种方法进行特征选择
    print("使用统计检验进行特征选择...")
    selector = SelectKBest(score_func=f_regression, k=min(15, len(feature_columns)))
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_val_selected = selector.transform(X_val)
    X_test_selected = selector.transform(X_test)
    
    # 获取选择的特征名称
    selected_features = [feature_columns[i] for i in selector.get_support(indices=True)]
    
    print(f"从 {len(feature_columns)} 个特征中选择了 {len(selected_features)} 个特征")
    print("选择的特征:")
    for i, feature in enumerate(selected_features, 1):
        print(f"{i}. {feature}")
    
    # 5. 定义模型
    print("\n" + "="*100)
    print("定义基础模型")
    print("="*100)
    
    models = {}
    param_spaces = {}
    
    # 1. XGBoost
    models['XGBoost'] = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    param_spaces['XGBoost'] = {
        'n_estimators': [300, 500, 800],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.05, 0.1, 0.15],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9]
    }
    
    # 2. LightGBM
    models['LightGBM'] = LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    param_spaces['LightGBM'] = {
        'n_estimators': [300, 500, 800],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.05, 0.1, 0.15],
        'num_leaves': [30, 50, 80],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9]
    }
    
    # 3. 随机森林
    models['RandomForest'] = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    param_spaces['RandomForest'] = {
        'n_estimators': [200, 300, 500],
        'max_depth': [10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', 0.8]
    }
    
    # 4. Extra Trees
    models['ExtraTrees'] = ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    param_spaces['ExtraTrees'] = {
        'n_estimators': [200, 300, 500],
        'max_depth': [10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', 0.8]
    }
    
    print(f"定义了 {len(models)} 个基础模型")
    
    # 6. 训练模型
    print("\n" + "="*100)
    print("模型训练和超参数优化")
    print("="*100)
    
    evaluator = AdvancedModelEvaluator()
    best_models = {}
    results = []
    feature_importances = {}
    optimization_results = []
    
    for name, model in models.items():
        try:
            print(f"\n{'='*60}")
            print(f"训练 {name} 模型")
            print(f"{'='*60}")
            
            # 超参数优化
            best_pipeline, best_params, opt_info = optimize_hyperparameters(
                model, param_spaces[name], 
                X_train_selected, y_train, X_val_selected, y_val,
                name, optimization_method='randomized', n_iter=30, cv=10
            )
            
            best_models[name] = best_pipeline
            optimization_results.append({
                '模型': name,
                '最佳参数': str(best_params),
                '优化时间(分钟)': opt_info['optimization_time'],
                '交叉验证MAE': opt_info['cv_best_score'],
                '验证集MAE': opt_info['val_mae'],
                '验证集R2': opt_info['val_r2']
            })
            
            # 在测试集上评估
            y_pred_test = best_pipeline.predict(X_test_selected)
            test_metrics = evaluator.calculate_metrics(y_test, y_pred_test)
            
            # 格式化结果
            result = {
                '模型': name,
                'MSE(↓)': test_metrics['MSE'],
                'RMSE(↓)': test_metrics['RMSE'],
                'MAE(↓)': test_metrics['MAE'],
                'MedAE(↓)': test_metrics['MedAE'],
                'MaxError(↓)': test_metrics['MaxError'],
                'MAPE(↓)': test_metrics['MAPE'],
                'R2(↑)': test_metrics['R2'],
                '解释方差(↑)': test_metrics['解释方差']
            }
            
            # 添加准确率指标
            accuracy_metrics = calculate_accuracy_metrics(y_test, y_pred_test)
            result.update(accuracy_metrics)
            
            results.append(result)
            
            # 获取特征重要性
            try:
                if hasattr(best_pipeline.named_steps['regressor'], 'feature_importances_'):
                    importances = best_pipeline.named_steps['regressor'].feature_importances_
                    importance_df = evaluator.plot_feature_importance(
                        importances, selected_features, name,
                        save_path=os.path.join(output_dir, f'feature_importance_{name}.png')
                    )
                    feature_importances[name] = importance_df
                    
                    # 打印前5个重要特征
                    print(f"\n{name} 前5个重要特征:")
                    for i, row in importance_df.head(5).iterrows():
                        print(f"{i+1}. {row['特征']}: {row['重要性']:.4f}")
            except Exception as e:
                print(f"获取特征重要性失败: {str(e)}")
            
            print(f"\n{name} 模型评估完成 - MAE: {test_metrics['MAE']:.2f}, R²: {test_metrics['R2']:.4f}")
            
        except Exception as e:
            print(f"{name} 模型训练失败: {str(e)}")
            continue
    
    # 7. 结果分析
    print("\n" + "="*100)
    print("模型评估结果分析")
    print("="*100)
    
    # 创建结果数据框
    results_df = pd.DataFrame(results)
    
    # 为不同角色创建不同视图
    # 1. 给领导的视图 - 关注直观准确率
    available_accuracy_cols = [col for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)', '准确率(±20%)'] if col in results_df.columns]
    
    if available_accuracy_cols:
        leader_view = results_df[['模型'] + available_accuracy_cols].copy()
        leader_view.sort_values('准确率(±15%)', ascending=False, inplace=True)
        
        # 格式化百分比
        for col in available_accuracy_cols:
            leader_view[col] = leader_view[col].apply(lambda x: f"{x*100:.1f}%")
        
        # 打印领导视图
        print("\n领导关注指标：模型准确率评估报告")
        print(tabulate(leader_view, headers='keys', tablefmt='simple', showindex=False))
    else:
        print("\n警告：未找到准确率列，跳过领导视图创建")
    
    # 2. 给技术团队的视图 - 包含所有指标
    tech_view = results_df.copy()
    if 'R2(↑)' in tech_view.columns:
        tech_view.sort_values('R2(↑)', ascending=False, inplace=True)
    elif 'R2' in tech_view.columns:
        tech_view.sort_values('R2', ascending=False, inplace=True)
    
    # 格式化大数值，使其更易读
    for col in ['MSE(↓)', 'RMSE(↓)', 'MAE(↓)', 'MedAE(↓)', 'MaxError(↓)']:
        tech_view[col] = tech_view[col].apply(lambda x: f"{x:,.0f}" if x > 1000 else f"{x:.2f}")
    
    # 格式化百分比和小数值
    for col in ['MAPE(↓)', 'R2(↑)', '解释方差(↑)']:
        tech_view[col] = tech_view[col].apply(lambda x: f"{x:.4f}")
    
    # 格式化准确率（仅格式化存在的列）
    for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)', '准确率(±20%)']:
        if col in tech_view.columns:
            tech_view[col] = tech_view[col].apply(lambda x: f"{x*100:.1f}%")
    
    # 打印技术视图
    print("\n技术团队关注：完整模型评估报告")
    print(tabulate(tech_view, headers='keys', tablefmt='simple', showindex=False))
    
    # 识别最佳模型
    if 'R2(↑)' in results_df.columns:
        best_model_name = results_df.loc[results_df['R2(↑)'].idxmax(), '模型']
    elif 'R2' in results_df.columns:
        best_model_name = results_df.loc[results_df['R2'].idxmax(), '模型']
    else:
        best_model_name = list(best_models.keys())[0] if best_models else 'Unknown'
    
    best_model = best_models.get(best_model_name)
    
    print(f"\n最佳模型: {best_model_name}")
    
    # 获取最佳模型指标
    if 'R2(↑)' in results_df.columns:
        r2_score_val = results_df.loc[results_df['模型'] == best_model_name, 'R2(↑)'].values[0]
    elif 'R2' in results_df.columns:
        r2_score_val = results_df.loc[results_df['模型'] == best_model_name, 'R2'].values[0]
    else:
        r2_score_val = 0
    
    if 'MAE(↓)' in results_df.columns:
        mae_val = results_df.loc[results_df['模型'] == best_model_name, 'MAE(↓)'].values[0]
    elif 'MAE' in results_df.columns:
        mae_val = results_df.loc[results_df['模型'] == best_model_name, 'MAE'].values[0]
    else:
        mae_val = 0
    
    print(f"R² 评分: {r2_score_val:.4f}")
    print(f"MAE: {mae_val:.2f}")
    
    if '准确率(±15%)' in results_df.columns:
        accuracy_val = results_df.loc[results_df['模型'] == best_model_name, '准确率(±15%)'].values[0]
        print(f"准确率(±15%): {accuracy_val*100:.1f}%")
    
    # 8. 简单集成模型（可选）
    if len(best_models) >= 3:
        print("\n" + "="*100)
        print("创建简单集成模型")
        print("="*100)
        
        # 选择性能最好的前3个模型进行简单集成
        top_models = results_df.nlargest(3, 'R2(↑)')['模型'].tolist()
        print(f"选择性能最好的3个模型进行集成: {top_models}")
        
        estimators = [(name, best_models[name]) for name in top_models]
        
        # 简单Stacking集成 - 使用简化的元模型避免过拟合
        stacking_regressor = StackingRegressor(
            estimators=estimators,
            final_estimator=LGBMRegressor(
                n_estimators=100,          # 减少树数量
                max_depth=3,               # 降低深度
                learning_rate=0.05,        # 降低学习率
                num_leaves=31,             # 减少叶子节点
                subsample=0.8,             # 降低采样比例
                colsample_bytree=0.8,      # 降低特征采样比例
                reg_alpha=0.1,             # 添加L1正则化
                reg_lambda=0.1,            # 添加L2正则化
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),
            cv=10,  # 增加交叉验证折数到10折
            n_jobs=-1
        )
        
        print("正在训练简单StackingRegressor集成模型...")
        stacking_regressor.fit(X_train_selected, y_train)
        
        # 评估集成模型
        y_pred_stacking = stacking_regressor.predict(X_test_selected)
        stacking_metrics = evaluator.calculate_metrics(y_test, y_pred_stacking)
        
        stacking_result = {
            '模型': 'StackingRegressor(简单集成)',
            'MSE(↓)': stacking_metrics['MSE'],
            'RMSE(↓)': stacking_metrics['RMSE'],
            'MAE(↓)': stacking_metrics['MAE'],
            'MedAE(↓)': stacking_metrics['MedAE'],
            'MaxError(↓)': stacking_metrics['MaxError'],
            'MAPE(↓)': stacking_metrics['MAPE'],
            'R2(↑)': stacking_metrics['R2'],
            '解释方差(↑)': stacking_metrics['解释方差']
        }
        
        # 添加准确率指标
        stacking_accuracy_metrics = calculate_accuracy_metrics(y_test, y_pred_stacking)
        stacking_result.update(stacking_accuracy_metrics)
        
        # 将集成模型结果添加到结果中
        results.append(stacking_result)
        
        # 重新创建结果数据框，包含集成模型
        results_df = pd.DataFrame(results)
        
        print(f"\n简单StackingRegressor集成模型评估结果:")
        print(f"R² 评分: {stacking_metrics['R2']:.4f}")
        print(f"MAE: {stacking_metrics['MAE']:.2f}")
        
        # 比较集成模型与最佳单一模型
        if stacking_metrics['R2'] > results_df[results_df['模型'] == best_model_name]['R2(↑)'].iloc[0]:
            print(f"\n🎉 简单StackingRegressor集成模型性能优于最佳单一模型 {best_model_name}！")
            print(f"R²提升: {stacking_metrics['R2'] - results_df[results_df['模型'] == best_model_name]['R2(↑)'].iloc[0]:.4f}")
            best_model_name = 'StackingRegressor(简单集成)'
            best_model = stacking_regressor
        else:
            print(f"\n最佳单一模型 {best_model_name} 仍然表现最佳")
    
    # 9. 保存结果
    print("\n" + "="*100)
    print("保存模型和结果")
    print("="*100)
    
    # 保存最佳模型
    model_save_path = os.path.join(output_dir, 'best_simplified_credit_model.pkl')
    joblib.dump(best_model, model_save_path)
    print(f"最佳模型 ({best_model_name}) 已保存至: {model_save_path}")
    
    # 保存评估结果
    results_save_path = os.path.join(output_dir, 'simplified_model_evaluation_results.csv')
    results_df.to_csv(results_save_path, index=False)
    print(f"模型评估结果已保存至: {results_save_path}")
    
    # 保存超参数优化结果
    if optimization_results:
        optimization_df = pd.DataFrame(optimization_results)
        optimization_save_path = os.path.join(output_dir, 'simplified_hyperparameter_optimization_results.csv')
        optimization_df.to_csv(optimization_save_path, index=False)
        print(f"超参数优化结果已保存至: {optimization_save_path}")
    
    # 10. 性能目标分析
    print("\n" + "="*100)
    print("性能目标达成情况分析")
    print("="*100)
    
    best_result = results_df[results_df['模型'] == best_model_name].iloc[0]
    
    print(f"\n目标性能:")
    print(f"- R² ≥ 0.85")
    print(f"- MAE ≤ 150,000")
    print(f"\n实际性能 ({best_model_name}):")
    print(f"- R² = {best_result['R2(↑)']:.4f}")
    print(f"- MAE = {best_result['MAE(↓)']:,.0f}")
    
    # 性能目标达成评估
    r2_achieved = best_result['R2(↑)'] >= 0.85
    mae_achieved = best_result['MAE(↓)'] <= 150000
    
    print(f"\n目标达成情况:")
    print(f"- R² ≥ 0.85: {'✅ 已达成' if r2_achieved else '❌ 未达成'} (差距: {0.85 - best_result['R2(↑)']:.4f})")
    print(f"- MAE ≤ 150,000: {'✅ 已达成' if mae_achieved else '❌ 未达成'} (差距: {best_result['MAE(↓)'] - 150000:,.0f})")
    
    if r2_achieved and mae_achieved:
        print("\n🎉 恭喜！性能目标已完全达成！")
    else:
        print("\n性能目标部分达成，建议进一步优化:")
        if not r2_achieved:
            print("- 尝试更多特征工程（时间序列特征、领域特定特征）")
            print("- 收集更多高质量训练数据")
            print("- 调整模型超参数")
        if not mae_achieved:
            print("- 优化异常值处理")
            print("- 使用集成学习技术")
            print("- 尝试不同的损失函数")
    
    print("\n" + "="*100)
    print("简化版授信额度预测模型训练完成！")
    print("="*100)
    
    # 打印最终模型信息
    print(f"\n最终模型总结:")
    print(f"最佳模型: {best_model_name}")
    print(f"使用特征: {len(selected_features)}个")
    print(f"训练样本: {X_train.shape[0]}条")
    print(f"验证样本: {X_val.shape[0]}条") 
    print(f"测试样本: {X_test.shape[0]}条")
    print(f"最终R²: {best_result['R2(↑)']:.4f}")
    print(f"最终MAE: {best_result['MAE(↓)']:,.0f}")

if __name__ == "__main__":
    main()