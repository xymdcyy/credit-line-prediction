import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import json
import os

# 初始化随机种子以确保可重复性
np.random.seed(42)
random.seed(42)

# 特征配置
PRODUCT_LINES = ["智屏", "空调", "白家电", "门锁"]
CHANNEL_TYPES = ["传统", "O2O", "全国连锁", "区域连锁"]
CHANNEL_WEIGHTS = [0.3, 0.25, 0.25, 0.2]  # 渠道分布权重
REGIONS = ["华东", "华南", "华北", "华中", "西南", "西北", "东北"]
CREDIT_RATINGS = ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC', 'CC', 'C', 'D']

# 生成包含14个特征的数据集
def generate_required_dataset(num_records=5000):
    data = []
    
    for i in range(1, num_records + 1):
        # 基础信息
        client_id = f"C{str(i).zfill(4)}"
        application_date = datetime.now() - timedelta(days=random.randint(0, 365))
        channel_type = random.choices(CHANNEL_TYPES, weights=CHANNEL_WEIGHTS)[0]
        
        # 产品线信息
        selected_product = random.choice(PRODUCT_LINES)
        product_line = selected_product
        
        # 销售表现
        # 基础销售额（根据渠道类型）
        base_sales = {
            "传统": random.randint(100000, 500000),
            "O2O": random.randint(50000, 300000),
            "区域连锁": random.randint(200000, 800000),
            "全国连锁": random.randint(500000, 2000000)
        }[channel_type]
        
        last_month_sales = base_sales * random.uniform(0.8, 1.2)
        
        # 季节性因子（空调产品专用）
        if selected_product == "空调":
            # 空调旺季（5-8月）
            if 5 <= application_date.month <= 8:
                sales_seasonality_factor = random.uniform(1.2, 1.8)
            else:
                sales_seasonality_factor = random.uniform(0.6, 0.9)
        else:
            sales_seasonality_factor = 1.0  # 非空调产品无季节性影响
        
        # 销售稳定性
        sales_stability = random.uniform(0.7, 1.0)
        
        # 库存管理
        inventory_sales_ratio = random.uniform(0.5, 3.0)
        
        # 信用状况
        # 信用评级（渠道类型影响评级）
        rating_bias = {
            "传统": -2,
            "O2O": 0,
            "区域连锁": -1,
            "全国连锁": +2
        }[channel_type]
        
        rating_idx = max(0, min(len(CREDIT_RATINGS)-1, 
                            int(np.random.normal(len(CREDIT_RATINGS)/2 + rating_bias, 2))))
        credit_rating = CREDIT_RATINGS[rating_idx]
        
        # 合作年限
        cooperation_years = random.randint(1, 10)
        
        # 目标变量：授信额度
        # 基础授信额度（根据渠道类型）
        base_credit = {
            "传统": random.randint(100000, 500000),
            "O2O": random.randint(50000, 300000),
            "区域连锁": random.randint(200000, 800000),
            "全国连锁": random.randint(500000, 2000000)
        }[channel_type]
        
        # 调整因子
        adjustment_factors = {
            "credit_rating": {
                'AAA': 1.5, 'AA': 1.3, 'A': 1.1, 'BBB': 1.0,
                'BB': 0.9, 'B': 0.8, 'CCC': 0.6, 'CC': 0.5, 'C': 0.4, 'D': 0.3
            }[credit_rating],
            "sales": last_month_sales / 500000,
            "inventory": 1.0 - (inventory_sales_ratio - 1.0) * 0.2,
            "seasonality": sales_seasonality_factor if selected_product == "空调" else 1.0,
            "stability": sales_stability,
            "cooperation": 0.8 + (cooperation_years / 10) * 0.2
        }
        
        # 计算最终授信额度
        credit_line = base_credit
        for factor in adjustment_factors.values():
            credit_line *= factor
        
        # 新客户不给授信
        new_client_flag = 1 if cooperation_years < 0.25 else 0  # 0.25年≈3个月
        if new_client_flag:
            credit_line = 0
        
        # 新增特征: 销售增长率（最近3个月）
        if new_client_flag:
            sales_growth_3m = 0  # 新客户没有历史数据
        else:
            sales_growth_3m = round(random.uniform(-0.2, 0.5), 2)  # 增长范围-20%到50%
        
        # 新增特征: 是否主要促销产品
        is_main_promotion = random.choice([0, 1])
        
        # 新增特征: 逾期相关特征
        # 基于信用评级和合作年限生成逾期特征
        if credit_rating in ['AAA', 'AA', 'A'] and cooperation_years > 2:
            overdue_flag = 0  # 低风险客户很少逾期
        else:
            overdue_prob = min(0.8, 0.1 + (5 - cooperation_years) * 0.05 + (5 - rating_idx) * 0.08)
            overdue_flag = 1 if random.random() < overdue_prob else 0
        
        # 逾期天数和逾期金额比例（如果有逾期）
        if overdue_flag:
            overdue_days = random.randint(1, 90)
            overdue_amount_ratio = round(random.uniform(0.01, 0.3), 2)
        else:
            overdue_days = 0
            overdue_amount_ratio = 0
        
        # 新增特征: 还款率
        repayment_rate = round(1 - overdue_amount_ratio * (overdue_flag * 0.7 + 0.3), 3)
        
        # 新增特征: 对账状态
        reconciliation_status_map = {
            0: "正常",
            1: "未对账",
            2: "部分对账",
            3: "异常"
        }
        # 基于逾期标志和还款率确定对账状态
        if overdue_flag:
            if repayment_rate < 0.8:
                reconciliation_status = reconciliation_status_map[3]  # 异常
            else:
                reconciliation_status = reconciliation_status_map[2]  # 部分对账
        else:
            if random.random() < 0.9:
                reconciliation_status = reconciliation_status_map[0]  # 正常
            else:
                reconciliation_status = reconciliation_status_map[1]  # 未对账
        
        # 新增特征: 授信额度类别
        if credit_line == 0:
            credit_line_category = "无授信"
        elif credit_line < 100000:
            credit_line_category = "小额"
        elif credit_line < 500000:
            credit_line_category = "中额"
        elif credit_line < 1000000:
            credit_line_category = "大额"
        else:
            credit_line_category = "超大额"
        
        # 组装记录，包含所有14个特征
        record = {
            "channel_type": channel_type,
            "product_line": product_line,
            "last_month_sales": round(last_month_sales),
            "sales_growth_3m": sales_growth_3m,
            "new_client_flag": new_client_flag,
            "is_main_promotion": is_main_promotion,
            "credit_rating": credit_rating,
            "overdue_flag": overdue_flag,
            "overdue_days": overdue_days,
            "overdue_amount_ratio": overdue_amount_ratio,
            "repayment_rate": repayment_rate,
            "reconciliation_status": reconciliation_status,
            "credit_line": round(credit_line),
            "credit_line_category": credit_line_category,
            "client_id": client_id,
            "application_date": application_date.strftime("%Y-%m-%d")
        }
        
        data.append(record)
    
    # 创建DataFrame
    df = pd.DataFrame(data)
    
    # 输出数据集信息
    print(f"\n生成的数据集信息：")
    print(f"- 总记录数：{len(df)}")
    print(f"- 特征数量：{len(df.columns)}")
    print(f"- 包含的特征：{', '.join(df.columns)}")
    print(f"- 授信额度统计：最小值={df['credit_line'].min()}, 最大值={df['credit_line'].max()}, 平均值={df['credit_line'].mean():.2f}")
    
    return df

# 保存数据集到文件，使用带时间戳的文件夹
def save_dataset(df, base_dir="credit_line_dataset", filename="credit_line_data.xlsx"):
    # 创建带时间戳的输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{base_dir}_{timestamp}"
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 保存为Excel和CSV格式
    excel_path = os.path.join(output_dir, filename)
    csv_path = os.path.join(output_dir, filename.replace(".xlsx", ".csv"))
    
    df.to_excel(excel_path, index=False)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    
    print(f"\n数据集已保存至：")
    print(f"- Excel文件：{excel_path}")
    print(f"- CSV文件：{csv_path}")
    
    # 生成TXT格式的数据字典
    generate_txt_data_dictionary(df, output_dir)
    
    # 生成数据报告
    generate_dataset_report(df, output_dir)

def generate_txt_data_dictionary(df, output_dir):
    """生成TXT格式的数据字典"""
    dict_path = os.path.join(output_dir, "data_dictionary.txt")
    
    with open(dict_path, 'w', encoding='utf-8') as f:
        f.write("=== 数据字典 ===\n\n")
        
        # 字段信息
        f.write("字段名 | 描述 | 数据类型 | 备注\n")
        f.write("--- | --- | --- | --\n")
        
        # 为每个字段添加详细信息
        field_info = {
            "channel_type": ["渠道类型", "分类变量", "客户所属销售渠道（传统、O2O、全国连锁、区域连锁）"],
            "product_line": ["产品线", "分类变量", "客户主要经营产品线（智屏、空调、白家电、门锁）"],
            "last_month_sales": ["上月销售额", "整数", "客户上个月销售额（元）"],
            "sales_growth_3m": ["销售增长率（3个月）", "浮点数", "最近3个月的销售额增长率（-20%到50%）"],
            "new_client_flag": ["新客户标志", "整数", "1表示新客户（合作不足3个月），0表示老客户"],
            "is_main_promotion": ["是否主要促销产品", "整数", "1表示是主要促销产品，0表示不是"],
            "credit_rating": ["信用评级", "分类变量", "客户信用评级（AAA到D）"],
            "overdue_flag": ["逾期标志", "整数", "1表示有逾期记录，0表示无逾期记录"],
            "overdue_days": ["逾期天数", "整数", "逾期的天数（0表示无逾期）"],
            "overdue_amount_ratio": ["逾期金额比例", "浮点数", "逾期金额占总金额的比例"],
            "repayment_rate": ["还款率", "浮点数", "成功还款的比例（越高越好）"],
            "reconciliation_status": ["对账状态", "字符串", "正常、未对账、部分对账、异常"],
            "credit_line": ["授信额度", "整数", "预测目标变量（元）"],
            "credit_line_category": ["授信额度类别", "字符串", "无授信、小额、中额、大额、超大额"],
            "client_id": ["客户ID", "字符串", "唯一标识符"],
            "application_date": ["申请日期", "日期", "授信申请提交日期"]
        }
        
        for col in df.columns:
            if col in field_info:
                desc, dtype, note = field_info[col]
                f.write(f"{col} | {desc} | {dtype} | {note}\n")
            else:
                f.write(f"{col} | 未定义 | {str(df[col].dtype)} | \n")
    
    print(f"- 数据字典（TXT格式）：{dict_path}")

def generate_dataset_report(df, output_dir):
    """生成数据集报告"""
    report_path = os.path.join(output_dir, "dataset_report.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=== 数据集报告 ===\n\n")
        
        # 基本信息
        f.write("1. 基本信息\n")
        f.write(f"总记录数: {len(df)}\n")
        f.write(f"特征数量: {len(df.columns)}\n")
        f.write(f"包含特征: {', '.join(df.columns)}\n\n")
        
        # 数值特征统计
        f.write("2. 数值特征统计\n")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            for col in numeric_cols:
                f.write(f"{col}:\n")
                f.write(f"  最小值: {df[col].min()}\n")
                f.write(f"  最大值: {df[col].max()}\n")
                f.write(f"  平均值: {df[col].mean():.2f}\n")
                f.write(f"  中位数: {df[col].median():.2f}\n")
                f.write(f"  标准差: {df[col].std():.2f}\n")
        else:
            f.write("无数值特征\n")
        f.write("\n")
        
        # 分类特征统计
        f.write("3. 分类特征统计\n")
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        if categorical_cols:
            for col in categorical_cols:
                if col != 'client_id' and col != 'application_date':  # 跳过ID和日期列
                    f.write(f"{col}:\n")
                    value_counts = df[col].value_counts()
                    for val, count in value_counts.items():
                        f.write(f"  {val}: {count} ({count/len(df)*100:.2f}%)\n")
        else:
            f.write("无分类特征\n")
        f.write("\n")
        
        # 目标变量分析
        if 'credit_line' in df.columns:
            f.write("4. 目标变量分析 (credit_line)\n")
            f.write(f"  无授信客户数: {(df['credit_line'] == 0).sum()} ({(df['credit_line'] == 0).sum()/len(df)*100:.2f}%)\n")
            f.write(f"  有授信客户数: {(df['credit_line'] > 0).sum()} ({(df['credit_line'] > 0).sum()/len(df)*100:.2f}%)\n")
            f.write(f"  平均授信额度: {df[df['credit_line'] > 0]['credit_line'].mean():.2f}\n")
        
        # 逾期情况分析
        if 'overdue_flag' in df.columns:
            f.write("\n5. 逾期情况分析\n")
            f.write(f"  逾期客户占比: {(df['overdue_flag'] == 1).sum()/len(df)*100:.2f}%\n")
            if (df['overdue_flag'] == 1).sum() > 0:
                avg_overdue_days = df[df['overdue_flag'] == 1]['overdue_days'].mean()
                avg_overdue_ratio = df[df['overdue_flag'] == 1]['overdue_amount_ratio'].mean()
                f.write(f"  平均逾期天数: {avg_overdue_days:.1f}\n")
                f.write(f"  平均逾期金额比例: {avg_overdue_ratio:.2%}\n")
        
        # 授信类别分布
        if 'credit_line_category' in df.columns:
            f.write("\n6. 授信类别分布\n")
            category_counts = df['credit_line_category'].value_counts()
            for category, count in category_counts.items():
                f.write(f"  {category}: {count} ({count/len(df)*100:.2f}%)\n")
    
    print(f"- 数据报告：{report_path}")

if __name__ == "__main__":
    # 生成20000条记录的数据集
    dataset_df = generate_required_dataset(num_records=20000)
    
    # 保存数据集及相关文件
    save_dataset(dataset_df)
    
    # 显示前5条记录作为预览
    print(f"\n数据集前5条记录预览：")
    print(dataset_df.head())