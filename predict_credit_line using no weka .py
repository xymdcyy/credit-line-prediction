import pandas as pd
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import NotFittedError
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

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
        return df
    
    def create_composite_features(self, df):
        """创建综合特征"""
        self.log("创建综合特征...")
        # 销售稳定性指标
        df['sales_stability'] = df['last_month_sales'] / (1 + np.abs(df['sales_growth_3m']))
        
        # 财务杠杆指标
        df['financial_leverage'] = df['debt_to_assets'] * df['current_ratio']
        
        return df
    
    def preprocess(self, df):
        """执行完整预处理流程"""
        self.log("开始数据预处理")
        df = df.copy()
        
        # 处理流程
        df = self.handle_datetime_features(df)
        df = self.encode_ordinal_features(df) 
        df = self.process_dict_features(df)
        df = self.create_composite_features(df)
        
        # 删除原始列
        drop_cols = [
            'client_id', 'application_date', 'channel_type',
            'product_line', 'product_line_ratio',
            'credit_line_category', 'credit_rating'
        ]
        # 只删除存在的列
        drop_cols = [col for col in drop_cols if col in df.columns]
        df = df.drop(columns=drop_cols)
        
        self.log("预处理完成")
        return df

def predict_credit(input_excel, output_file='predictions.xlsx'):
    """
    直接加载集成模型进行预测
    :param input_excel: 输入Excel文件路径
    :param output_file: 预测结果输出路径
    """
    # 加载预训练模型 - 更新为你的新模型路径
    model_path = Path('/Users/yimingxu/Dev/results_20250919_171320/best_credit_line_model.pkl')
    
    # 读取Excel数据
    try:
        df = pd.read_excel(input_excel)
        print(f"成功读取数据，形状: {df.shape}")
    except Exception as e:
        print(f'\n文件读取失败: {str(e)}')
        return
    
    # 保存原始数据用于结果输出
    original_df = df.copy()
    
    # 应用与训练时相同的特征工程
    preprocessor = DataPreprocessor(verbose=True)
    try:
        processed_df = preprocessor.preprocess(df)
        print(f"特征工程后数据形状: {processed_df.shape}")
        print("处理后的特征列:", list(processed_df.columns))
    except Exception as e:
        print(f'\n特征工程处理失败: {str(e)}')
        return
    
    # 加载模型并进行预测
    try:
        # 加载完整模型（包含预处理和预测）
        model = joblib.load(model_path)
        print("模型加载成功")
        
        # 执行预测
        predictions = model.predict(processed_df)
        print(f"预测完成，共{predictions.shape[0]}条记录")
        
        # 添加预测结果到原始数据
        original_df['预测授信额度'] = predictions
        
        # 保存结果
        original_df.to_excel(output_file, index=False)
        
        # 终端打印预测结果
        print('\n预测结果预览：')
        print(original_df[['预测授信额度']].describe().to_markdown())
        print('\n前5条预测结果：')
        print(original_df[['预测授信额度']].head().to_markdown(index=False))
        print(f'\n完整结果已保存至: {output_file}')
        
    except FileNotFoundError:
        print(f'\n模型文件未找到: {model_path}')
        print('请确认模型文件路径是否正确')
    except Exception as e:
        print(f'\n预测执行异常: {str(e)}')


if __name__ == '__main__':
    # 示例用法
    predict_credit('new_credit_requests.xlsx')