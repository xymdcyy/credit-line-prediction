#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终版授信额度预测模型 - 基于回退版优化
基于性能最佳的回退版进行微调优化
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
from sklearn.linear_model import LinearRegression
import lightgbm as lgb
import xgboost as xgb
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
from sklearn.impute import SimpleImputer
from tabulate import tabulate

warnings.filterwarnings('ignore')

# 设置随机种子确保可重复性
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

class AdvancedDataPreprocessor:
    """高级数据预处理器 - 基于回退版优化"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def fit_transform(self, df, target_col='credit_line'):
        """拟合并转换数据"""
        print("开始高级数据预处理...")
        
        df_processed = df.copy()
        
        # 1. 处理缺失值
        print("处理缺失值...")
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
            
        # 数值列用中位数填充
        for col in numeric_cols:
            if df_processed[col].isnull().sum() > 0:
                median_val = df_processed[col].median()
                df_processed[col].fillna(median_val, inplace=True)
                print(f"  {col}: 用中位数 {median_val:.2f} 填充 {df_processed[col].isnull().sum()} 个缺失值")
        
        # 分类列用众数填充
        categorical_cols = df_processed.select_dtypes(include=['object']).columns.tolist()
        for col in categorical_cols:
            if df_processed[col].isnull().sum() > 0:
                mode_val = df_processed[col].mode()[0] if len(df_processed[col].mode()) > 0 else 'Unknown'
                df_processed[col].fillna(mode_val, inplace=True)
                print(f"  {col}: 用众数 '{mode_val}' 填充 {df_processed[col].isnull().sum()} 个缺失值")
        
        # 2. 异常值处理 - 使用更严格的1%-99%分位数截断
        print("处理异常值...")
        for col in numeric_cols:
            if col != target_col:
                q1 = df_processed[col].quantile(0.01)
                q99 = df_processed[col].quantile(0.99)
                outliers_before = len(df_processed[(df_processed[col] < q1) | (df_processed[col] > q99)])
                df_processed[col] = df_processed[col].clip(q1, q99)
                print(f"  {col}: 截断到 [{q1:.2f}, {q99:.2f}] 范围，处理 {outliers_before} 个异常值")
        
        # 3. 创建高级特征 - 基于回退版优化
        print("创建高级特征...")
        
        # 产品线相关特征 - 简化处理
        if 'product_line' in df_processed.columns:
            # 计算产品线平均授信额度
            product_line_avg = df_processed.groupby('product_line')[target_col].mean()
            df_processed['product_line_avg_credit'] = df_processed['product_line'].map(product_line_avg)
            
            # 只保留前5个主要产品线进行独热编码
            top_product_lines = df_processed['product_line'].value_counts().head(5).index
            for pl in top_product_lines:
                df_processed[f'product_line_{pl}'] = (df_processed['product_line'] == pl).astype(int)
            
            # 产品线比例特征
            product_line_counts = df_processed['product_line'].value_counts()
            total_count = len(df_processed)
            df_processed['product_line_ratio'] = df_processed['product_line'].map(
                lambda x: product_line_counts.get(x, 0) / total_count
            )
            
            # 删除原始产品线列
            df_processed.drop('product_line', axis=1, inplace=True)
            print(f"  产品线特征: 创建平均授信额度、{len(top_product_lines)}个主要产品线独热编码、产品线比例")
        
        # 地区特征 - 简化处理
        if 'region' in df_processed.columns:
            # 计算地区平均授信额度
            region_avg_credit = df_processed.groupby('region')[target_col].mean()
            df_processed['region_avg_credit'] = df_processed['region'].map(region_avg_credit)
            
            # 只保留前5个主要地区进行独热编码
            top_regions = df_processed['region'].value_counts().head(5).index
            for region in top_regions:
                df_processed[f'region_{region}'] = (df_processed['region'] == region).astype(int)
            
            # 删除原始地区列
            df_processed.drop('region', axis=1, inplace=True)
            print(f"  地区特征: 创建平均授信额度、{len(top_regions)}个主要地区独热编码")
        
        # 对账状态特征
        if 'account_status' in df_processed.columns:
            account_status_mapping = {
                '正常': 1, '异常': 0, 'Unknown': 0
            }
            df_processed['account_status_encoded'] = df_processed['account_status'].map(account_status_mapping).fillna(0)
            df_processed.drop('account_status', axis=1, inplace=True)
            print("  对账状态: 编码为数值特征")
        
        # 授信额度分类特征
        if target_col in df_processed.columns:
            credit_median = df_processed[target_col].median()
            df_processed['credit_category'] = (df_processed[target_col] > credit_median).astype(int)
            print(f"  授信额度分类: 以中位数 {credit_median:.2f} 为界创建二分类特征")
        
        # 4. 数值特征标准化
        print("标准化数值特征...")
        numeric_features = df_processed.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_features:
            numeric_features.remove(target_col)
            
        if len(numeric_features) > 0:
            df_processed[numeric_features] = self.scaler.fit_transform(df_processed[numeric_features])
            print(f"  标准化了 {len(numeric_features)} 个数值特征")
        
        # 5. 创建多项式特征 - 限制为2阶防止过拟合
        print("创建多项式特征...")
        if len(numeric_features) >= 2:
            # 只为最重要的前2个特征创建多项式特征
            important_features = numeric_features[:2]
            for feature in important_features:
                df_processed[f'{feature}_squared'] = df_processed[feature] ** 2
                df_processed[f'{feature}_cubed'] = df_processed[feature] ** 3
            print(f"  为 {len(important_features)} 个重要特征创建了多项式特征")
        
        # 6. 创建交互特征 - 限制组合数量
        print("创建交互特征...")
        if len(numeric_features) >= 3:
            # 只创建前3个特征的两两交互
            top_3_features = numeric_features[:3]
            for i in range(len(top_3_features)):
                for j in range(i+1, len(top_3_features)):
                    feat1, feat2 = top_3_features[i], top_3_features[j]
                    df_processed[f'{feat1}_{feat2}_interaction'] = df_processed[feat1] * df_processed[feat2]
            print(f"  为前3个特征创建了 {len(list(range(3)))} 个交互特征")
        
        # 7. 处理任何剩余的分类变量
        print("处理分类变量...")
        remaining_categorical = df_processed.select_dtypes(include=['object']).columns.tolist()
        for col in remaining_categorical:
            if col != target_col:
                le = LabelEncoder()
                df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                self.label_encoders[col] = le
                print(f"  {col}: LabelEncoder 编码")
        
        # 8. 最终清理
        print("最终数据清理...")
        # 移除任何可能的非数值列
        for col in df_processed.columns:
            if col != target_col and df_processed[col].dtype == 'object':
                try:
                    df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
                    print(f"  {col}: 转换为数值类型")
                except:
                    df_processed.drop(col, axis=1, inplace=True)
                    print(f"  {col}: 删除无法转换的列")
        
        # 移除无穷大和过大数值
        df_processed = df_processed.replace([np.inf, -np.inf], np.nan)
        df_processed = df_processed.fillna(0)
        
        self.feature_names = [col for col in df_processed.columns if col != target_col]
        
        print(f"高级数据预处理完成！")
        print(f"最终特征数量: {len(self.feature_names)}")
        print(f"样本数量: {len(df_processed)}")
        
        return df_processed
    
    def transform(self, df):
        """转换新数据"""
        df_processed = df.copy()
        
        # 应用相同的预处理步骤
        # 这里应该实现与fit_transform相同的逻辑，但使用已拟合的参数
        # 为简化实现，暂时直接返回
        
        return df_processed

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
        exp_var = explained_variance_score(y_true, y_pred)
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MedAE': medae,
            'MaxError': max_error,
            'MAPE': mape,
            'R2': r2,
            '解释方差': exp_var
        }
    
    def plot_feature_importance(self, model, feature_names, model_name, save_path=None):
        """绘制特征重要性图"""
        try:
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                
                # 获取最重要的前15个特征
                indices = np.argsort(importances)[::-1][:15]
                
                plt.figure(figsize=(12, 8))
                plt.title(f'{model_name} - 特征重要性 (Top 15)')
                plt.bar(range(len(indices)), importances[indices])
                plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
                plt.tight_layout()
                
                if save_path:
                    plt.savefig(save_path, dpi=300, bbox_inches='tight')
                    print(f"特征重要性图已保存至: {save_path}")
                
                plt.close()
                
                # 返回最重要的前5个特征
                top_features = [(feature_names[i], importances[i]) for i in indices[:5]]
                return top_features
            else:
                print(f"{model_name} 没有feature_importances_属性")
                return []
        except Exception as e:
            print(f"绘制特征重要性图时出错: {e}")
            return []

def calculate_accuracy_metrics(y_true, y_pred, thresholds=[0.05, 0.1, 0.15, 0.2]):
    """计算不同阈值下的准确率"""
    accuracy_metrics = {}
    
    for threshold in thresholds:
        # 避免除以零
        non_zero_mask = y_true != 0
        if np.sum(non_zero_mask) > 0:
            relative_errors = np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])
            accuracy = np.mean(relative_errors <= threshold)
            accuracy_metrics[f'准确率(±{int(threshold*100)}%)'] = accuracy
        else:
            accuracy_metrics[f'准确率(±{int(threshold*100)}%)'] = 0.0
    
    return accuracy_metrics

def optimize_hyperparameters(model, param_distributions, X_train, y_train, cv_folds=5, n_iter=30):
    """超参数优化 - 基于回退版优化"""
    print(f"开始超参数优化: {type(model).__name__}")
    
    # 使用普通K折交叉验证 - 避免分层K折的问题
    cv_strategy = cv_folds  # 直接使用数字
    
    random_search = RandomizedSearchCV(
        model, 
        param_distributions=param_distributions,
        n_iter=n_iter,  # 减少迭代次数以平衡效率
        cv=cv_strategy,
        scoring='neg_mean_absolute_error',  # 重点关注MAE
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=0
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"最佳参数: {random_search.best_params_}")
    print(f"最佳CV分数: {-random_search.best_score_:.2f}")
    
    return random_search.best_estimator_, random_search.best_params_, -random_search.best_score_

def main():
    """主函数 - 最终版实现"""
    print("="*100)
    print("最终版授信额度预测模型")
    print("基于回退版优化，专注稳定性和性能")
    print("="*100)
    
    # 1. 创建结果目录
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results_final_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"结果将保存至: {output_dir}")
    
    # 2. 加载数据
    print("\n加载数据...")
    try:
        df = pd.read_csv('credit_line_dataset_20250922_091625/credit_line_data.csv')
        print(f"数据加载成功，形状: {df.shape}")
        print(f"列名: {list(df.columns)}")
    except FileNotFoundError:
        print("未找到credit_line_dataset_20250922_091625/credit_line_data.csv，尝试其他路径...")
        try:
            df = pd.read_csv('credit_line_dataset/credit_line_data.csv')
            print(f"数据加载成功，形状: {df.shape}")
            print(f"列名: {list(df.columns)}")
        except FileNotFoundError:
            try:
                df = pd.read_csv('credit_line_data.csv')
                print(f"数据加载成功，形状: {df.shape}")
            except FileNotFoundError:
                print("未找到数据文件，创建模拟数据进行测试...")
            # 创建模拟数据用于测试
            np.random.seed(RANDOM_STATE)
            n_samples = 50000
            
            df = pd.DataFrame({
                'annual_revenue': np.random.lognormal(10, 2, n_samples),
                'monthly_income': np.random.lognormal(8, 1.5, n_samples),
                'years_in_business': np.random.randint(1, 30, n_samples),
                'employee_count': np.random.randint(5, 1000, n_samples),
                'monthly_expense': np.random.lognormal(7, 1.8, n_samples),
                'debt_to_income': np.random.beta(2, 5, n_samples),
                'credit_score': np.random.randint(300, 850, n_samples),
                'previous_credit_line': np.random.lognormal(8, 2.5, n_samples),
                'product_line': np.random.choice(['电子产品', '制造业', '服务业', '贸易', '科技'], n_samples),
                'region': np.random.choice(['华东', '华南', '华北', '西南', '东北'], n_samples),
                'account_status': np.random.choice(['正常', '异常'], n_samples, p=[0.9, 0.1]),
                'credit_line': np.random.lognormal(10, 1.8, n_samples)  # 目标变量
            })
            
            # 添加一些相关性
            df['credit_line'] = (df['annual_revenue'] * 0.3 + 
                               df['monthly_income'] * 0.2 + 
                               df['credit_score'] * 100 + 
                               np.random.lognormal(8, 1.5, n_samples))
    
    # 3. 数据预处理
    print("\n数据预处理...")
    preprocessor = AdvancedDataPreprocessor()
    df_processed = preprocessor.fit_transform(df, target_col='credit_line')
    
    # 4. 准备特征和标签
    print("\n准备特征和标签...")
    X = df_processed.drop('credit_line', axis=1)
    y = df_processed['credit_line']
    
    print(f"特征数量: {X.shape[1]}")
    print(f"样本数量: {X.shape[0]}")
    
    # 5. 数据分割 - 使用更合理的比例
    print("\n数据分割...")
    # 首先分割出测试集（20%）
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    
    # 然后将剩余数据分割为训练集（80%）和验证集（20%）
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.2, random_state=RANDOM_STATE
    )
    
    print(f"训练集: {X_train.shape[0]} 样本")
    print(f"验证集: {X_val.shape[0]} 样本") 
    print(f"测试集: {X_test.shape[0]} 样本")
    
    # 6. 特征选择 - 使用更保守的策略
    print("\n特征选择...")
    # 使用SelectKBest选择最重要的特征
    n_features = min(15, X_train.shape[1])  # 最多选择15个特征
    selector = SelectKBest(score_func=f_regression, k=n_features)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_val_selected = selector.transform(X_val)
    X_test_selected = selector.transform(X_test)
    
    selected_features = [X.columns[i] for i in selector.get_support(indices=True)]
    
    print(f"从 {X_train.shape[1]} 个特征中选择了 {len(selected_features)} 个特征")
    print(f"验证集MAE: {mean_absolute_error(y_val, selector.fit(X_train, y_train).transform(X_val).dot(np.ones(X_val_selected.shape[1])))}")
    
    # 保存选择的特征
    selected_features_df = pd.DataFrame({'selected_features': selected_features})
    selected_features_df.to_csv(os.path.join(output_dir, 'selected_features_final.csv'), index=False)
    
    # 7. 定义模型和超参数空间 - 基于回退版优化
    print("\n定义模型和超参数...")
    
    models = {
        'LightGBM': lgb.LGBMRegressor(random_state=RANDOM_STATE, verbose=-1),
        'XGBoost': xgb.XGBRegressor(random_state=RANDOM_STATE, verbosity=0),
        'RandomForest': RandomForestRegressor(random_state=RANDOM_STATE),
        'ExtraTrees': ExtraTreesRegressor(random_state=RANDOM_STATE)
    }
    
    # 优化后的超参数空间 - 更聚焦的搜索范围
    param_spaces = {
        'LightGBM': {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 4, 5, 6],
            'learning_rate': [0.05, 0.1, 0.15],
            'num_leaves': [20, 31, 50],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        },
        'XGBoost': {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 4, 5, 6],
            'learning_rate': [0.05, 0.1, 0.15],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        },
        'RandomForest': {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        },
        'ExtraTrees': {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        }
    }
    
    # 8. 训练和评估模型
    print("\n训练模型...")
    evaluator = AdvancedModelEvaluator()
    best_models = {}
    results = []
    optimization_results = []
    
    for model_name, model in models.items():
        print(f"\n训练 {model_name}...")
        
        # 超参数优化
        best_model, best_params, best_score = optimize_hyperparameters(
            model, param_spaces[model_name], X_train_selected, y_train, 
            cv_folds=10, n_iter=20  # 使用10折交叉验证
        )
        
        # 保存优化结果
        optimization_results.append({
            '模型': model_name,
            '最佳参数': str(best_params),
            '最佳CV分数': best_score
        })
        
        # 在验证集上评估
        y_pred_val = best_model.predict(X_val_selected)
        val_metrics = evaluator.calculate_metrics(y_val, y_pred_val)
        
        # 在测试集上评估
        y_pred_test = best_model.predict(X_test_selected)
        test_metrics = evaluator.calculate_metrics(y_test, y_pred_test)
        
        # 保存模型
        best_models[model_name] = best_model
        
        # 绘制特征重要性
        feature_importance_path = os.path.join(output_dir, f'feature_importance_{model_name}.png')
        top_features = evaluator.plot_feature_importance(
            best_model, selected_features, model_name, feature_importance_path
        )
        
        # 记录结果
        result = {
            '模型': model_name,
            'MSE(↓)': test_metrics['MSE'],
            'RMSE(↓)': test_metrics['RMSE'],
            'MAE(↓)': test_metrics['MAE'],
            'MedAE(↓)': test_metrics['MedAE'],
            'MaxError(↓)': test_metrics['MaxError'],
            'MAPE(↓)': test_metrics['MAPE'],
            'R2(↑)': test_metrics['R2'],
            '解释方差(↑)': test_metrics['解释方差'],
            '验证集MAE': val_metrics['MAE'],
            '验证集R2': val_metrics['R2']
        }
        
        # 添加准确率指标
        accuracy_metrics = calculate_accuracy_metrics(y_test, y_pred_test)
        result.update(accuracy_metrics)
        
        results.append(result)
        
        print(f"{model_name} 测试集结果:")
        print(f"  R²: {test_metrics['R2']:.4f}")
        print(f"  MAE: {test_metrics['MAE']:.2f}")
        print(f"  验证集R²: {val_metrics['R2']:.4f}")
        print(f"  验证集MAE: {val_metrics['MAE']:.2f}")
    
    # 9. 结果分析和可视化
    print("\n" + "="*100)
    print("模型性能对比分析")
    print("="*100)
    
    results_df = pd.DataFrame(results)
    
    # 按R²排序
    results_df.sort_values('R2(↑)', ascending=False, inplace=True)
    
    # 创建领导视图 - 关注核心指标
    leader_view = results_df[['模型', 'R2(↑)', 'MAE(↓)', '准确率(±15%)']].copy()
    leader_view['准确率(±15%)'] = leader_view['准确率(±15%)'].apply(lambda x: f"{x*100:.1f}%")
    leader_view['R2(↑)'] = leader_view['R2(↑)'].apply(lambda x: f"{x:.4f}")
    leader_view['MAE(↓)'] = leader_view['MAE(↓)'].apply(lambda x: f"{x:,.0f}")
    
    print("\n领导关注：核心指标对比")
    print(tabulate(leader_view, headers='keys', tablefmt='simple', showindex=False))
    
    # 创建技术视图 - 包含所有指标
    tech_view = results_df.copy()
    
    # 格式化大数值
    for col in ['MSE(↓)', 'RMSE(↓)', 'MAE(↓)', 'MedAE(↓)', 'MaxError(↓)']:
        tech_view[col] = tech_view[col].apply(lambda x: f"{x:,.0f}" if x > 1000 else f"{x:.2f}")
    
    # 格式化百分比
    for col in ['MAPE(↓)', 'R2(↑)', '解释方差(↑)', '验证集R2']:
        tech_view[col] = tech_view[col].apply(lambda x: f"{x:.4f}")
    
    # 格式化准确率
    for col in ['准确率(±5%)', '准确率(±10%)', '准确率(±15%)', '准确率(±20%)']:
        tech_view[col] = tech_view[col].apply(lambda x: f"{x*100:.1f}%")
    
    print("\n技术团队关注：完整模型评估报告")
    print(tabulate(tech_view, headers='keys', tablefmt='simple', showindex=False))
    
    # 识别最佳模型
    best_model_name = results_df.loc[results_df['R2(↑)'].idxmax(), '模型']
    best_model = best_models[best_model_name]
    
    print(f"\n最佳模型: {best_model_name}")
    print(f"R² 评分: {results_df.loc[results_df['模型'] == best_model_name, 'R2(↑)'].values[0]:.4f}")
    print(f"MAE: {results_df.loc[results_df['模型'] == best_model_name, 'MAE(↓)'].values[0]:,.0f}")
    
    # 10. 高级集成模型
    print("\n" + "="*100)
    print("创建高级集成模型")
    print("="*100)
    
    if len(best_models) >= 3:
        # 选择性能最好的前3个模型
        top_models = results_df.nlargest(3, 'R2(↑)')['模型'].tolist()
        print(f"选择性能最好的3个模型进行集成: {top_models}")
        
        estimators = [(name, best_models[name]) for name in top_models]
        
        # 高级Stacking集成 - 使用简化的元模型避免过拟合
        final_estimator = lgb.LGBMRegressor(
            n_estimators=100,      # 减少树数量
            max_depth=3,           # 降低深度
            learning_rate=0.05,  # 降低学习率
            num_leaves=31,         # 减少叶子节点
            subsample=0.8,         # 降低子采样比例
            colsample_bytree=0.8,  # 降低特征采样比例
            reg_alpha=0.1,         # 添加L1正则化
            reg_lambda=0.1,        # 添加L2正则化
            random_state=RANDOM_STATE,
            verbose=-1
        )
        
        stacking_regressor = StackingRegressor(
            estimators=estimators,
            final_estimator=final_estimator,
            cv=10,                 # 增加交叉验证折数到10折
            n_jobs=-1
        )
        
        print("正在训练高级StackingRegressor集成模型...")
        stacking_regressor.fit(X_train_selected, y_train)
        
        # 评估集成模型
        y_pred_stacking = stacking_regressor.predict(X_test_selected)
        stacking_metrics = evaluator.calculate_metrics(y_test, y_pred_stacking)
        
        stacking_result = {
            '模型': 'StackingRegressor(高级集成)',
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
        
        # 重新创建结果数据框
        results_df = pd.DataFrame(results)
        results_df.sort_values('R2(↑)', ascending=False, inplace=True)
        
        print(f"\n高级StackingRegressor集成模型评估结果:")
        print(f"R² 评分: {stacking_metrics['R2']:.4f}")
        print(f"MAE: {stacking_metrics['MAE']:.2f}")
        
        # 比较集成模型与最佳单一模型
        best_single_r2 = results_df[results_df['模型'] == best_model_name]['R2(↑)'].iloc[0]
        if stacking_metrics['R2'] > best_single_r2:
            print(f"\n🎉 高级StackingRegressor集成模型性能优于最佳单一模型 {best_model_name}！")
            print(f"R²提升: {stacking_metrics['R2'] - best_single_r2:.4f}")
            best_model_name = 'StackingRegressor(高级集成)'
            best_model = stacking_regressor
        else:
            print(f"\n最佳单一模型 {best_model_name} 仍然表现最佳")
    
    # 11. 保存结果
    print("\n" + "="*100)
    print("保存模型和结果")
    print("="*100)
    
    # 保存最佳模型
    model_save_path = os.path.join(output_dir, 'best_final_credit_model.pkl')
    joblib.dump(best_model, model_save_path)
    print(f"最佳模型 ({best_model_name}) 已保存至: {model_save_path}")
    
    # 保存评估结果
    results_save_path = os.path.join(output_dir, 'final_model_evaluation_results.csv')
    results_df.to_csv(results_save_path, index=False)
    print(f"模型评估结果已保存至: {results_save_path}")
    
    # 保存超参数优化结果
    if optimization_results:
        optimization_df = pd.DataFrame(optimization_results)
        optimization_save_path = os.path.join(output_dir, 'final_hyperparameter_optimization_results.csv')
        optimization_df.to_csv(optimization_save_path, index=False)
        print(f"超参数优化结果已保存至: {optimization_save_path}")
    
    # 12. 性能目标分析
    print("\n" + "="*100)
    print("性能目标达成情况分析")
    print("="*100)
    
    best_result = results_df[results_df['模型'] == best_model_name].iloc[0]
    
    print(f"\n目标性能:")
    print(f"- R² ≥ 0.90")
    print(f"- MAE ≤ 50,000")
    print(f"\n实际性能 ({best_model_name}):")
    print(f"- R² = {best_result['R2(↑)']:.4f}")
    print(f"- MAE = {best_result['MAE(↓)']:,.0f}")
    
    # 性能目标达成评估
    r2_achieved = best_result['R2(↑)'] >= 0.90
    mae_achieved = best_result['MAE(↓)'] <= 50000
    
    print(f"\n目标达成情况:")
    print(f"- R² ≥ 0.90: {'✅ 已达成' if r2_achieved else '❌ 未达成'} (差距: {0.90 - best_result['R2(↑)']:.4f})")
    print(f"- MAE ≤ 50,000: {'✅ 已达成' if mae_achieved else '❌ 未达成'} (差距: {best_result['MAE(↓)'] - 50000:,.0f})")
    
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
    
    # 13. 最终总结
    print("\n" + "="*100)
    print("最终版授信额度预测模型训练完成！")
    print("="*100)
    
    print(f"\n最终模型总结:")
    print(f"最佳模型: {best_model_name}")
    print(f"使用特征: {len(selected_features)}个")
    print(f"训练样本: {X_train.shape[0]}条")
    print(f"验证样本: {X_val.shape[0]}条")
    print(f"测试样本: {X_test.shape[0]}条")
    print(f"最终R²: {best_result['R2(↑)']:.4f}")
    print(f"最终MAE: {best_result['MAE(↓)']:,.0f}")
    
    # 与回退版对比
    fallback_r2 = 0.8782
    fallback_mae = 90145
    current_r2 = best_result['R2(↑)']
    current_mae = best_result['MAE(↓)']
    
    print(f"\n与回退版对比:")
    print(f"R²变化: {((current_r2 - fallback_r2) / fallback_r2 * 100):+.1f}%")
    print(f"MAE变化: {((current_mae - fallback_mae) / fallback_mae * 100):+.1f}%")
    
    if current_r2 > fallback_r2 and current_mae < fallback_mae:
        print("\n🎉 最终版性能优于回退版！")
    else:
        print("\n回退版仍然是性能最佳的版本，建议继续使用回退版")

if __name__ == "__main__":
    main()