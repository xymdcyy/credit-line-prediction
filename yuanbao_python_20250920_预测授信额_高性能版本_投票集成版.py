#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
授信额度预测模型 - 高性能版本（投票集成版）

基于回退版代码，增加VotingRegressor投票集成算法
包含多种机器学习模型的比较和超参数优化
支持多种评估指标和详细的性能分析

作者：AI助手
版本：投票集成版
创建时间：2025年1月
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
import joblib
import json
from typing import Dict, List, Tuple, Optional, Any
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_validate
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor, 
    GradientBoostingRegressor,
    VotingRegressor  # 新增投票集成
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, explained_variance_score
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
from tabulate import tabulate
import matplotlib.pyplot as plt
import seaborn as sns

# 设置随机种子确保结果可重现
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# 忽略警告信息
warnings.filterwarnings('ignore')

# 设置matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 检查是否安装了XGBoost和LightGBM
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("警告：未安装XGBoost，将跳过该模型")

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("警告：未安装LightGBM，将跳过该模型")

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("警告：未安装CatBoost，将跳过该模型")


class AdvancedDataPreprocessor:
    """高级数据预处理器"""
    
    def __init__(self):
        self.numeric_features = []
        self.categorical_features = []
        self.label_encoders = {}
        self.scaler = None
    
    def identify_feature_types(self, df):
        """识别特征类型"""
        for col in df.columns:
            if col == 'credit_line':  # 跳过目标变量
                continue
            
            if df[col].dtype in ['int64', 'float64']:
                # 检查是否为分类变量（唯一值较少）
                if df[col].nunique() <= 10:
                    self.categorical_features.append(col)
                else:
                    self.numeric_features.append(col)
            else:
                self.categorical_features.append(col)
    
    def preprocess_numeric_features(self, df):
        """预处理数值特征"""
        if not self.numeric_features:
            return df
        
        # 处理异常值（使用IQR方法）
        for col in self.numeric_features:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # 将异常值限制在边界内（winsorization）
            df[col] = df[col].clip(lower_bound, upper_bound)
        
        return df
    
    def preprocess_categorical_features(self, df):
        """预处理分类特征"""
        if not self.categorical_features:
            return df
        
        for col in self.categorical_features:
            # 处理缺失值
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna('Unknown')
            
            # 标签编码
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        
        return df
    
    def create_polynomial_features(self, df, degree=2):
        """创建多项式特征"""
        if not self.numeric_features:
            return df
        
        # 选择最重要的数值特征创建多项式特征
        top_numeric_features = self.numeric_features[:min(3, len(self.numeric_features))]
        
        for feature in top_numeric_features:
            for d in range(2, degree + 1):
                df[f'{feature}_poly_{d}'] = df[feature] ** d
        
        return df
    
    def create_interaction_features(self, df):
        """创建交互特征"""
        if len(self.numeric_features) < 2:
            return df
        
        # 创建前5个数值特征的交互
        top_features = self.numeric_features[:min(5, len(self.numeric_features))]
        
        for i in range(len(top_features)):
            for j in range(i + 1, len(top_features)):
                feat1, feat2 = top_features[i], top_features[j]
                df[f'{feat1}_x_{feat2}'] = df[feat1] * df[feat2]
        
        return df
    
    def preprocess(self, df):
        """完整的数据预处理流程"""
        print(f"开始预处理数据，原始形状: {df.shape}")
        
        # 识别特征类型
        self.identify_feature_types(df)
        print(f"数值特征: {len(self.numeric_features)} 个")
        print(f"分类特征: {len(self.categorical_features)} 个")
        
        # 处理缺失值
        df = df.copy()
        
        # 处理数值特征
        df = self.preprocess_numeric_features(df)
        
        # 处理分类特征
        df = self.preprocess_categorical_features(df)
        
        # 创建多项式特征
        df = self.create_polynomial_features(df, degree=2)
        
        # 创建交互特征
        df = self.create_interaction_features(df)
        
        print(f"预处理完成，最终形状: {df.shape}")
        
        return df


class AdvancedModelEvaluator:
    """高级模型评估器"""
    
    def __init__(self):
        self.metrics_history = []
    
    def calculate_metrics(self, y_true, y_pred):
        """计算全面的评估指标"""
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        
        # 计算中位数绝对误差
        medae = np.median(np.abs(y_true - y_pred))
        
        # 计算最大误差
        max_error = np.max(np.abs(y_true - y_pred))
        
        # 计算MAPE（避免除以零）
        non_zero_mask = y_true != 0
        if np.sum(non_zero_mask) > 0:
            mape = np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100
        else:
            mape = np.inf
        
        # R²分数
        r2 = r2_score(y_true, y_pred)
        
        # 解释方差
        explained_var = explained_variance_score(y_true, y_pred)
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MedAE': medae,
            'MaxError': max_error,
            'MAPE': mape,
            'R2': r2,
            '解释方差': explained_var
        }
    
    def cross_validate_model(self, model, X, y, cv=5):
        """执行交叉验证"""
        scoring = ['neg_mean_absolute_error', 'neg_mean_squared_error', 'r2']
        
        scores = cross_validate(
            model, X, y, 
            cv=cv, 
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False
        )
        
        return {
            'MAE': -scores['test_neg_mean_absolute_error'],
            'RMSE': np.sqrt(-scores['test_neg_mean_squared_error']),
            'R2': scores['test_r2']
        }


def calculate_accuracy_metrics(y_true, y_pred):
    """计算准确率指标"""
    errors = np.abs(y_true - y_pred)
    
    # 计算不同误差范围内的准确率
    accuracy_5 = np.mean(errors <= y_true * 0.05)
    accuracy_10 = np.mean(errors <= y_true * 0.10)
    accuracy_15 = np.mean(errors <= y_true * 0.15)
    accuracy_20 = np.mean(errors <= y_true * 0.20)
    
    return {
        '准确率(±5%)': accuracy_5,
        '准确率(±10%)': accuracy_10,
        '准确率(±15%)': accuracy_15,
        '准确率(±20%)': accuracy_20
    }


def create_output_dir(prefix="results"):
    """创建输出目录"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{prefix}_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def optimize_hyperparameters(model, param_space, X_train, y_train, X_val, y_val, model_name, 
                           optimization_method='randomized', n_iter=50, cv=10):
    """超参数优化"""
    print(f"\n开始优化 {model_name} 的超参数...")
    
    # 创建预处理器 - 直接使用StandardScaler处理所有特征
    # 因为X_train已经是数值特征，不需要ColumnTransformer
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', model)
    ])
    
    # 转换参数空间（添加model__前缀）
    pipeline_param_space = {}
    for key, value in param_space.items():
        pipeline_param_space[f'model__{key}'] = value
    
    # 根据优化方法选择搜索策略
    if optimization_method == 'randomized':
        search = RandomizedSearchCV(
            pipeline, 
            pipeline_param_space,
            n_iter=n_iter,
            cv=cv,
            scoring='neg_mean_absolute_error',
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=1
        )
    else:
        # 网格搜索（对于大参数空间可能很慢）
        search = RandomizedSearchCV(
            pipeline, 
            pipeline_param_space,
            n_iter=min(n_iter, 100),  # 限制最大迭代次数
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
    output_dir = create_output_dir(prefix="results_voting")
    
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
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1)
        param_spaces['XGBoost'] = {
            'n_estimators': [300, 500, 800],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1, 0.15],
            'subsample': [0.7, 0.8, 0.9],
            'colsample_bytree': [0.7, 0.8, 0.9]
        }
    
    # 2. LightGBM
    if LIGHTGBM_AVAILABLE:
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
    
    # 5. 梯度提升
    models['GradientBoosting'] = GradientBoostingRegressor(random_state=RANDOM_STATE)
    param_spaces['GradientBoosting'] = {
        'n_estimators': [200, 300, 500],
        'max_depth': [3, 4, 5],
        'learning_rate': [0.05, 0.1, 0.15],
        'subsample': [0.7, 0.8, 0.9]
    }
    
    # 6. KNN
    models['KNN'] = KNeighborsRegressor(n_jobs=-1)
    param_spaces['KNN'] = {
        'n_neighbors': [3, 5, 7, 10, 15],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }
    
    # 7. AdaBoostM1 (替换CatBoost)
    from sklearn.ensemble import AdaBoostRegressor
    models['AdaBoostM1'] = AdaBoostRegressor(random_state=RANDOM_STATE)
    param_spaces['AdaBoostM1'] = {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.1, 0.5, 1.0, 2.0],
        'loss': ['linear', 'square', 'exponential']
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
        print(f"\n训练 {name} 模型...")
        
        try:
            # 超参数优化
            best_pipeline, best_params, opt_info = optimize_hyperparameters(
                model, param_spaces[name], 
                X_train_selected, y_train, X_val_selected, y_val,
                name, optimization_method='randomized', n_iter=30, cv=10
            )
            
            # 保存优化结果
            optimization_results.append({
                '模型': name,
                '最佳参数': json.dumps(best_params),
                '优化时间(分钟)': opt_info['optimization_time'],
                '交叉验证MAE': opt_info['cv_best_score'],
                '验证集MAE': opt_info['val_mae'],
                '验证集R2': opt_info['val_r2']
            })
            
            # 保存最佳模型
            best_models[name] = best_pipeline
            
            # 在测试集上评估
            y_pred_test = best_pipeline.predict(X_test_selected)
            test_metrics = evaluator.calculate_metrics(y_test, y_pred_test)
            
            # 计算准确率指标
            accuracy_metrics = calculate_accuracy_metrics(y_test, y_pred_test)
            
            # 保存结果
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
            result.update(accuracy_metrics)
            results.append(result)
            
            print(f"{name} 测试集评估结果:")
            print(f"  R²: {test_metrics['R2']:.4f}")
            print(f"  MAE: {test_metrics['MAE']:.2f}")
            print(f"  RMSE: {test_metrics['RMSE']:.2f}")
            
        except Exception as e:
            print(f"训练 {name} 时出错: {str(e)}")
            continue
    
    # 7. 创建投票集成模型（新增）
    print("\n" + "="*100)
    print("创建投票集成模型 (VotingRegressor)")
    print("="*100)
    
    if len(best_models) >= 3:
        # 先创建结果数据框
        results_df = pd.DataFrame(results)
        
        if len(results_df) > 0 and 'R2(↑)' in results_df.columns:
            top_models = results_df.nlargest(3, 'R2(↑)')['模型'].tolist()
            print(f"选择性能最好的3个模型进行投票集成: {top_models}")
            
            # 创建投票集成模型
            voting_estimators = [(name, best_models[name]) for name in top_models]
            voting_regressor = VotingRegressor(estimators=voting_estimators, n_jobs=-1)
            
            print("正在训练VotingRegressor投票集成模型...")
            voting_regressor.fit(X_train_selected, y_train)
            
            # 评估投票集成模型
            y_pred_voting = voting_regressor.predict(X_test_selected)
            voting_metrics = evaluator.calculate_metrics(y_test, y_pred_voting)
            voting_accuracy_metrics = calculate_accuracy_metrics(y_test, y_pred_voting)
            
            voting_result = {
                '模型': 'VotingRegressor(投票集成)',
                'MSE(↓)': voting_metrics['MSE'],
                'RMSE(↓)': voting_metrics['RMSE'],
                'MAE(↓)': voting_metrics['MAE'],
                'MedAE(↓)': voting_metrics['MedAE'],
                'MaxError(↓)': voting_metrics['MaxError'],
                'MAPE(↓)': voting_metrics['MAPE'],
                'R2(↑)': voting_metrics['R2'],
                '解释方差(↑)': voting_metrics['解释方差']
            }
            voting_result.update(voting_accuracy_metrics)
            
            # 将投票集成结果添加到结果中
            results.append(voting_result)
            best_models['VotingRegressor'] = voting_regressor
            
            print(f"\nVotingRegressor投票集成模型评估结果:")
            print(f"R²: {voting_metrics['R2']:.4f}")
            print(f"MAE: {voting_metrics['MAE']:.2f}")
            print(f"RMSE: {voting_metrics['RMSE']:.2f}")
            
            # 比较投票集成与最佳单一模型
            best_single_model = results_df.loc[results_df['R2(↑)'].idxmax(), '模型']
            best_single_r2 = results_df['R2(↑)'].max()
            
            if voting_metrics['R2'] > best_single_r2:
                print(f"\n🎉 VotingRegressor投票集成模型性能优于最佳单一模型 {best_single_model}！")
                print(f"R²提升: {voting_metrics['R2'] - best_single_r2:.4f}")
            else:
                print(f"\n最佳单一模型 {best_single_model} 仍然表现最佳")
        else:
            print("警告：没有基础模型结果或结果数据框为空，跳过投票集成模型创建")
    else:
        print(f"警告：基础模型数量不足（{len(best_models)} < 3），无法创建投票集成模型")
    
    # 8. 结果汇总和比较（跳过Stacking集成，仅保留投票集成）
    print("\n" + "="*100)
    print("模型性能汇总")
    print("="*100)
    
    # 重新创建结果数据框，包含所有模型
    results_df = pd.DataFrame(results)
    
    # 检查是否有结果数据
    if len(results_df) == 0:
        print("警告：没有模型评估结果，无法生成汇总")
        return
    
    # 检查必要的列是否存在
    if 'R2(↑)' not in results_df.columns:
        print("警告：结果数据框中缺少'R2(↑)'列，可用列包括:", results_df.columns.tolist())
        return
    
    # 按R²排序
    results_df.sort_values('R2(↑)', ascending=False, inplace=True)
    
    # 格式化大数值，使其更易读
    for col in ['MSE(↓)', 'RMSE(↓)', 'MAE(↓)', 'MedAE(↓)', 'MaxError(↓)']:
        results_df[col] = results_df[col].apply(lambda x: f"{x:,.0f}" if x > 1000 else f"{x:.2f}")
    
    # 格式化百分比和小数值
    for col in ['MAPE(↓)', 'R2(↑)', '解释方差(↑)']:
        results_df[col] = results_df[col].apply(lambda x: f"{x:.4f}")
    
    # 格式化准确率（仅格式化存在的列）
    for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)', '准确率(±20%)']:
        if col in results_df.columns:
            results_df[col] = results_df[col].apply(lambda x: f"{x*100:.1f}%")
    
    # 打印完整结果
    print("\n完整模型评估结果:")
    print(tabulate(results_df, headers='keys', tablefmt='simple', showindex=False))
    
    # 识别最佳模型
    best_model_name = results_df.loc[results_df['R2(↑)'].idxmax(), '模型']
    best_model = best_models.get(best_model_name.replace('(投票集成)', '').replace('(堆叠集成)', ''))
    
    print(f"\n最佳模型: {best_model_name}")
    
    # 获取最佳模型指标
    best_r2 = float(results_df.loc[results_df['模型'] == best_model_name, 'R2(↑)'].values[0])
    best_mae = float(results_df.loc[results_df['模型'] == best_model_name, 'MAE(↓)'].values[0].replace(',', ''))
    
    print(f"R² 评分: {best_r2:.4f}")
    print(f"MAE: {best_mae:.2f}")
    
    # 10. 保存结果
    print("\n" + "="*100)
    print("保存模型和结果")
    print("="*100)
    
    # 保存最佳模型
    model_save_path = os.path.join(output_dir, 'best_voting_credit_model.pkl')
    joblib.dump(best_model, model_save_path)
    print(f"最佳模型 ({best_model_name}) 已保存至: {model_save_path}")
    
    # 保存评估结果
    results_save_path = os.path.join(output_dir, 'voting_model_evaluation_results.csv')
    results_df.to_csv(results_save_path, index=False)
    print(f"模型评估结果已保存至: {results_save_path}")
    
    # 保存超参数优化结果
    if optimization_results:
        optimization_df = pd.DataFrame(optimization_results)
        optimization_save_path = os.path.join(output_dir, 'voting_hyperparameter_optimization_results.csv')
        optimization_df.to_csv(optimization_save_path, index=False)
        print(f"超参数优化结果已保存至: {optimization_save_path}")
    
    # 11. 性能目标分析
    print("\n" + "="*100)
    print("性能目标达成情况分析")
    print("="*100)
    
    print(f"\n目标性能:")
    print(f"- R² ≥ 0.85")
    print(f"- MAE ≤ 150,000")
    print(f"\n实际性能 ({best_model_name}):")
    print(f"- R² = {best_r2:.4f}")
    print(f"- MAE = {best_mae:,.0f}")
    
    # 性能目标达成评估
    r2_achieved = best_r2 >= 0.85
    mae_achieved = best_mae <= 150000
    
    print(f"\n目标达成情况:")
    print(f"- R² ≥ 0.85: {'✅ 已达成' if r2_achieved else '❌ 未达成'} (差距: {0.85 - best_r2:.4f})")
    print(f"- MAE ≤ 150,000: {'✅ 已达成' if mae_achieved else '❌ 未达成'} (差距: {best_mae - 150000:,.0f})")
    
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
    print("投票集成版授信额度预测模型训练完成！")
    print("="*100)
    
    # 打印最终模型信息
    print(f"\n最终模型总结:")
    print(f"最佳模型: {best_model_name}")
    print(f"使用特征: {len(selected_features)}个")
    print(f"训练样本: {X_train.shape[0]}条")
    print(f"验证样本: {X_val.shape[0]}条") 
    print(f"测试样本: {X_test.shape[0]}条")
    print(f"最终R²: {best_r2:.4f}")
    print(f"最终MAE: {best_mae:,.0f}")
    
    # 投票集成模型信息
    if 'VotingRegressor' in best_models:
        voting_r2 = float(results_df[results_df['模型'] == 'VotingRegressor(投票集成)']['R2(↑)'].values[0])
        print(f"\n投票集成模型 R²: {voting_r2:.4f}")


if __name__ == "__main__":
    main()