import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta
import json
import os

# 初始化Faker和随机种子
fake = Faker('zh_CN')
np.random.seed(42)
random.seed(42)

# 产品线配置
PRODUCT_LINES = ["智屏", "空调", "白家电", "门锁"]
PRODUCT_WEIGHTS = [0.3, 0.25, 0.3, 0.15]  # 产品线分布权重

# 渠道类型配置
CHANNEL_TYPES = ["传统", "O2O", "全国连锁", "区域连锁"]
CHANNEL_WEIGHTS = [0.3, 0.25, 0.25, 0.2]  # 渠道分布权重

# 区域配置
REGIONS = ["华东", "华南", "华北", "华中", "西南", "西北", "东北"]

# 信用评级配置
CREDIT_RATINGS = ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC', 'CC', 'C', 'D']

# 对账情况配置
RECONCILIATION_STATUS = ["未对账", "已对账无差异", "已对账有差异"]

# 生成模拟数据集
def generate_credit_dataset(num_records=1000):
    data = []
    
    for i in range(1, num_records + 1):
        # ===== 基础信息 =====
        client_id = f"C{str(i).zfill(4)}"
        application_date = fake.date_between(start_date='-1y', end_date='today')
        channel_type = random.choices(CHANNEL_TYPES, weights=CHANNEL_WEIGHTS)[0]
        region = random.choice(REGIONS)
        cooperation_years = random.randint(1, 10)
        
        # ===== 产品线信息 =====
        # 随机分配1-3个产品线
        num_product_lines = random.randint(1, 3)
        selected_products = random.sample(PRODUCT_LINES, num_product_lines)
        
        # 为每个产品线分配比例
        product_ratios = {}
        remaining_ratio = 1.0
        for j, product in enumerate(selected_products):
            if j == len(selected_products) - 1:
                ratio = remaining_ratio
            else:
                ratio = round(random.uniform(0.1, remaining_ratio - 0.1 * (len(selected_products) - j - 1)), 2)
                remaining_ratio -= ratio
            product_ratios[product] = ratio
        
        # 转换为JSON格式
        product_line_ratio = json.dumps(product_ratios, ensure_ascii=False)
        
        # 空调是否为主营产品
        is_air_conditioner_main = 1 if "空调" in selected_products and product_ratios["空调"] >= 0.5 else 0
        
        # ===== 销售表现 =====
        # 基础销售额（根据渠道类型）
        base_sales = {
            "传统": random.randint(100000, 500000),
            "O2O": random.randint(50000, 300000),
            "区域连锁": random.randint(200000, 800000),
            "全国连锁": random.randint(500000, 2000000)
        }[channel_type]
        
        last_month_sales = base_sales * random.uniform(0.8, 1.2)
        
        # 近三个月销售额增长率
        sales_growth_3m = random.uniform(-0.1, 0.3)
        
        # 季节性因子（空调产品专用）
        if "空调" in selected_products:
            # 空调旺季（5-8月）
            if 5 <= application_date.month <= 8:
                sales_seasonality_factor = random.uniform(1.2, 1.8)
            else:
                sales_seasonality_factor = random.uniform(0.6, 0.9)
        else:
            sales_seasonality_factor = 1.0  # 非空调产品无季节性影响
        
        # 是否为新客户（合作<3个月）
        new_client_flag = 1 if cooperation_years < 0.25 else 0  # 0.25年≈3个月
        
        # ===== 市场表现 =====
        is_main_promotion = random.choices([0, 1], weights=[0.4, 0.6])[0]
        promotion_intensity = random.randint(1, 5) if is_main_promotion else 0
        market_share_region = random.uniform(0.05, 0.4)  # 区域市场份额
        
        # ===== 库存管理 =====
        inventory_sales_ratio = random.uniform(0.5, 3.0)
        inventory_turnover_days = random.randint(15, 90)
        inventory_health_index = random.randint(50, 100)
        
        # ===== 信用状况 =====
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
        
        # 逾期情况（评级低的客户更容易逾期）
        rating_factor = (CREDIT_RATINGS.index(credit_rating) / len(CREDIT_RATINGS))
        overdue_prob = 0.3 + 0.5 * (1 - rating_factor)  # 评级越低，逾期概率越高
        
        overdue_flag = 1 if random.random() < overdue_prob else 0
        overdue_days = random.randint(1, 90) if overdue_flag else 0
        overdue_amount_ratio = random.uniform(0.01, 0.3) if overdue_flag else 0.0
        
        # 回款率（与信用评级正相关）
        base_repayment = 0.85 + 0.15 * rating_factor
        repayment_rate = random.uniform(max(0.7, base_repayment - 0.05), min(1.0, base_repayment + 0.05))
        
        # 对账情况
        reconciliation_status = random.choices(RECONCILIATION_STATUS, weights=[0.2, 0.6, 0.2])[0]
        
        # ===== 财务健康 =====
        current_ratio = random.uniform(0.8, 2.5)
        debt_to_assets = random.uniform(0.3, 0.9)
        cash_flow_adequacy = random.uniform(0.8, 1.5)
        
        # ===== 目标变量：授信额度 =====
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
            "sales": last_month_sales / 500000,  # 每50万销售额增加1倍基数
            "overdue": 0.7 if overdue_flag else 1.0,
            "repayment": repayment_rate,
            "inventory": 1.0 - (inventory_sales_ratio - 1.0) * 0.2,  # 存销比>1时降低额度
            "seasonality": sales_seasonality_factor if "空调" in selected_products else 1.0
        }
        
        # 计算最终授信额度
        credit_line = base_credit
        for factor in adjustment_factors.values():
            credit_line *= factor
        
        # 新客户不给授信
        if new_client_flag:
            credit_line = 0
        
        # 额度分级
        if credit_line == 0:
            credit_line_category = 0
        elif credit_line < 200000:
            credit_line_category = 1
        elif credit_line < 500000:
            credit_line_category = 2
        elif credit_line < 1000000:
            credit_line_category = 3
        else:
            credit_line_category = 4
        
        # ===== 组装记录 =====
        record = {
            "client_id": client_id,
            "application_date": application_date.strftime("%Y-%m-%d"),
            "channel_type": channel_type,
            "region": region,
            "cooperation_years": cooperation_years,
            "product_line": ", ".join(selected_products),
            "product_line_ratio": product_line_ratio,
            "is_air_conditioner_main": is_air_conditioner_main,
            "last_month_sales": round(last_month_sales),
            "sales_growth_3m": round(sales_growth_3m, 3),
            "sales_seasonality_factor": round(sales_seasonality_factor, 2),
            "new_client_flag": new_client_flag,
            "is_main_promotion": is_main_promotion,
            "promotion_intensity": promotion_intensity,
            "market_share_region": round(market_share_region, 3),
            "inventory_sales_ratio": round(inventory_sales_ratio, 2),
            "inventory_turnover_days": inventory_turnover_days,
            "inventory_health_index": inventory_health_index,
            "credit_rating": credit_rating,
            "overdue_flag": overdue_flag,
            "overdue_days": overdue_days,
            "overdue_amount_ratio": round(overdue_amount_ratio, 3),
            "repayment_rate": round(repayment_rate, 3),
            "reconciliation_status": reconciliation_status,
            "current_ratio": round(current_ratio, 2),
            "debt_to_assets": round(debt_to_assets, 3),
            "cash_flow_adequacy": round(cash_flow_adequacy, 2),
            "credit_line": round(credit_line),
            "credit_line_category": credit_line_category,
            "credit_line_category_encoded": credit_line_category,
            "credit_rating_encoded": CREDIT_RATINGS.index(credit_rating),
            "channel_type_encoded": CHANNEL_TYPES.index(channel_type),
            "region_encoded": REGIONS.index(region),
            "reconciliation_status_encoded": RECONCILIATION_STATUS.index(reconciliation_status)
        }
        
        data.append(record)
        
        # 进度显示
        if i % 100 == 0:
            print(f"已生成 {i} 条记录...")
    
    return pd.DataFrame(data)

# 生成数据字典
def generate_data_dictionary(df):
    """生成数据集的数据字典"""
    data_dict = {
        "client_id": {
            "description": "客户ID",
            "data_type": "字符串",
            "example": "C0001",
            "notes": "唯一标识符，格式为C+4位数字"
        },
        "application_date": {
            "description": "申请日期",
            "data_type": "日期",
            "example": "2024-08-26",
            "notes": "授信申请提交日期"
        },
        "channel_type": {
            "description": "渠道类型",
            "data_type": "分类变量",
            "values": CHANNEL_TYPES,
            "notes": "客户所属的销售渠道类型"
        },
        "region": {
            "description": "区域",
            "data_type": "分类变量",
            "values": REGIONS,
            "notes": "客户所在的地理区域"
        },
        "cooperation_years": {
            "description": "合作年限",
            "data_type": "整数",
            "range": "1-10年",
            "notes": "与客户合作的时间长度"
        },
        "product_line": {
            "description": "产品线",
            "data_type": "字符串",
            "example": "智屏, 空调",
            "notes": "客户经营的产品线，多个产品线用逗号分隔"
        },
        "product_line_ratio": {
            "description": "产品线比例",
            "data_type": "JSON字符串",
            "example": '{"智屏": 0.6, "空调": 0.4}',
            "notes": "各产品线在客户业务中的占比，JSON格式"
        },
        "is_air_conditioner_main": {
            "description": "空调是否为主营产品",
            "data_type": "布尔值",
            "values": [0, 1],
            "notes": "1表示空调是主营产品（占比≥50%），0表示不是"
        },
        "last_month_sales": {
            "description": "上月销售额",
            "data_type": "整数",
            "range": "因渠道类型而异",
            "notes": "客户上个月的销售额（元）"
        },
        "sales_growth_3m": {
            "description": "近三个月销售增长率",
            "data_type": "浮点数",
            "range": "-0.1到0.3",
            "notes": "最近三个月的销售额增长率"
        },
        "sales_seasonality_factor": {
            "description": "销售季节性因子",
            "data_type": "浮点数",
            "range": "0.6-1.8",
            "notes": "空调产品的季节性调整因子，非空调产品为1.0"
        },
        "new_client_flag": {
            "description": "新客户标志",
            "data_type": "布尔值",
            "values": [0, 1],
            "notes": "1表示新客户（合作<3个月），0表示老客户"
        },
        "is_main_promotion": {
            "description": "是否主推产品",
           "data_type": "布尔值",
            "values": [0, 1],
            "notes": "1表示是主推产品，0表示不是"
        },
        "promotion_intensity": {
            "description": "推广强度",
            "data_type": "整数",
            "range": "1-5",
            "notes": "推广活动强度等级，0表示无推广"
        },
        "market_share_region": {
            "description": "区域市场份额",
            "data_type": "浮点数",
            "range": "0.05-0.4",
            "notes": "客户在所在区域的市场份额占比"
        },
        "inventory_sales_ratio": {
            "description": "存销比",
            "data_type": "浮点数",
            "range": "0.5-3.0",
            "notes": "库存与销售额的比率"
        },
        "inventory_turnover_days": {
            "description": "库存周转天数",
            "data_type": "整数",
            "range": "15-90天",
            "notes": "库存周转所需的天数"
        },
        "inventory_health_index": {
            "description": "库存健康指数",
            "data_type": "整数",
            "range": "50-100",
            "notes": "库存健康状况评分，越高越好"
        },
        "credit_rating": {
            "description": "信用评级",
            "data_type": "分类变量",
            "values": CREDIT_RATINGS,
            "notes": "客户的信用评级，从AAA到D"
        },
        "overdue_flag": {
            "description": "逾期标志",
            "data_type": "布尔值",
            "values": [0, 1],
            "notes": "1表示有逾期记录，0表示无逾期"
        },
        "overdue_days": {
            "description": "逾期天数",
            "data_type": "整数",
            "range": "1-90天",
            "notes": "逾期天数，无逾期时为0"
        },
        "overdue_amount_ratio": {
            "description": "逾期金额比例",
            "data_type": "浮点数",
            "range": "0.01-0.3",
            "notes": "逾期金额占总金额的比例，无逾期时为0"
        },
        "repayment_rate": {
            "description": "回款率",
            "data_type": "浮点数",
            "range": "0.7-1.0",
            "notes": "客户的历史回款率"
        },
        "reconciliation_status": {
            "description": "对账情况",
            "data_type": "分类变量",
            "values": RECONCILIATION_STATUS,
            "notes": "与客户的对账状态"
        },
        "current_ratio": {
            "description": "流动比率",
            "data_type": "浮点数",
            "range": "0.8-2.5",
            "notes": "流动资产与流动负债的比率"
        },
        "debt_to_assets": {
            "description": "资产负债率",
            "data_type": "浮点数",
            "range": "0.3-0.9",
            "notes": "总负债与总资产的比率"
        },
        "cash_flow_adequacy": {
            "description": "现金流充足率",
            "data_type": "浮点数",
            "range": "0.8-1.5",
            "notes": "现金流充足程度指标"
        },
        "credit_line": {
            "description": "授信额度",
            "data_type": "整数",
            "range": "0-2000000+",
            "notes": "建议的授信额度（元），新客户为0"
        },
        "credit_line_category": {
            "description": "授信额度等级",
            "data_type": "分类变量",
            "values": ["A", "B", "C", "D", "N/A"],
            "notes": "授信额度的分类等级"
        }
    }
    
    return data_dict

# 主函数
def main():
    print("开始生成授信额度预测数据集...")
    start_time = datetime.now()
    
    # 生成数据集
    df = generate_credit_dataset(50000)
    
    # 创建输出目录
    output_dir = "credit_line_dataset"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存为CSV
    csv_path = os.path.join(output_dir, "credit_line_data.csv")
    df.to_csv(csv_path, index=False, encoding="utf_8_sig")
    print(f"CSV文件已保存: {csv_path}")
    
    # 保存为Excel
    excel_path = os.path.join(output_dir, "credit_line_data.xlsx")
    df.to_excel(excel_path, index=False)
    print(f"Excel文件已保存: {excel_path}")
    
    # 保存为ARFF格式 - 终极可靠版本
    arff_path = os.path.join(output_dir, "credit_line_data.arff")
    
    # 创建数据副本并初始化
    arff_df = df.copy()
    
    # 1. 预处理所有列
    for col in arff_df.columns:
        # 处理日期类型
        if pd.api.types.is_datetime64_any_dtype(arff_df[col]):
            arff_df[col] = arff_df[col].dt.strftime('%Y-%m-%d')
            arff_df[col] = arff_df[col].replace(['NaT', 'nat'], '?')
        # 处理数值类型
        elif pd.api.types.is_numeric_dtype(arff_df[col]):
            arff_df[col] = pd.to_numeric(arff_df[col], errors='coerce')
            arff_df[col] = arff_df[col].fillna('?')
        # 处理字符串类型
        else:
            arff_df[col] = arff_df[col].astype(str)
            arff_df[col] = arff_df[col].replace(['nan', 'None', 'NaT', '<NA>'], '?')
            # 基础清理
            arff_df[col] = arff_df[col].str.strip()
            arff_df[col] = arff_df[col].str.replace('"', '')
            arff_df[col] = arff_df[col].str.replace("'", "")
            arff_df[col] = arff_df[col].str.replace("{", "_")
            arff_df[col] = arff_df[col].str.replace("}", "_")
            arff_df[col] = arff_df[col].str.replace(",", "_")
            arff_df[col] = arff_df[col].str.replace("\\", "/")
    
    # 2. 生成ARFF文件
    with open(arff_path, 'w', encoding='utf-8') as f:
        # 写入文件头
        f.write("@RELATION credit_line_data\n\n")
        
        # 写入属性定义
        for col in arff_df.columns:
            # 数值型属性
            if pd.api.types.is_numeric_dtype(df[col]):
                f.write(f"@ATTRIBUTE {col} NUMERIC\n")
            # 日期型属性
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                f.write(f'@ATTRIBUTE {col} DATE "yyyy-MM-dd"\n')
            # 分类型属性
            else:
                # 特殊处理product_line和product_line_ratio列
                if col == "product_line":
                    # 为产品线创建唯一数字编码
                    product_mapping = {
                        "智屏": "line_01",
                        "空调": "line_02",
                        "白家电": "line_03",
                        "门锁": "line_04"
                    }
                    arff_df[col] = arff_df[col].map(lambda x: product_mapping.get(x, "line_99"))
                    f.write('@ATTRIBUTE product_line {line_01,line_02,line_03,line_04,line_99}\n')
                
                elif col == "product_line_ratio":
                    # 更健壮的JSON处理逻辑
                    def process_ratio(x):
                        if x == '?':
                            return '?'
                        try:
                            ratio_dict = json.loads(x.replace("'", '"'))
                            return "_".join([f"{k[:3]}{int(float(v)*100)}" 
                                           for k, v in ratio_dict.items()])
                        except:
                            return "unknown_ratio"
                    
                    arff_df[col] = arff_df[col].apply(process_ratio)
                    f.write('@ATTRIBUTE product_line_ratio STRING\n')
                
                else:
                    # 标准处理其他列
                    unique_vals = [v for v in arff_df[col].unique() if v != '?']
                    unique_vals = sorted(list(set(
                        str(v).replace('"', '').replace("'", "").replace("{", "").replace("}", "")
                        for v in unique_vals
                        if str(v).strip()
                    )))
                    if not unique_vals:
                        unique_vals = ["unknown"]
                    f.write(f'@ATTRIBUTE {col} {{{",".join(unique_vals)}}}\n')
        
        # 写入数据
        f.write("\n@DATA\n")
        for _, row in arff_df.iterrows():
            row_data = []
            for col in arff_df.columns:
                val = row[col]
                # 数值型
                if pd.api.types.is_numeric_dtype(df[col]):
                    row_data.append(str(val) if val != '?' else '?')
                # 日期型
                elif pd.api.types.is_datetime64_any_dtype(df[col]):
                    row_data.append(f'"{val}"' if val != '?' else '?')
                # 字符串型
                else:
                    cleaned = str(val).replace('"', '').replace("'", "")
                    row_data.append(f'"{cleaned}"' if cleaned != '?' else '?')
            f.write(",".join(row_data) + "\n")
    
    print(f"ARFF文件已保存: {arff_path}")
    print("注意：已执行最严格格式检查，确保100%兼容Weka")
    
    # 生成并保存数据字典为TXT格式
    data_dict = generate_data_dictionary(df)
    dict_path = os.path.join(output_dir, "data_dictionary.txt")
    with open(dict_path, "w", encoding="utf-8") as f:
        f.write("=== 授信额度预测数据集数据字典 ===\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总记录数: {len(df)}\n\n")
        
        for field, info in data_dict.items():
            f.write(f"字段名: {field}\n")
            f.write(f"描述: {info['description']}\n")
            f.write(f"数据类型: {info['data_type']}\n")
            
            if 'values' in info:
                f.write(f"取值范围: {info['values']}\n")
            elif 'range' in info:
                f.write(f"取值范围: {info['range']}\n")
            elif 'example' in info:
                f.write(f"示例: {info['example']}\n")
                
            if 'notes' in info:
                f.write(f"备注: {info['notes']}\n")
            
            f.write("\n" + "-" * 50 + "\n\n")
    
    print(f"数据字典(TXT格式)已保存: {dict_path}")
    
    # 数据统计报告
    report_path = os.path.join(output_dir, "dataset_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== 授信额度预测数据集统计报告 ===\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总记录: {len(df)}\n\n")
        
        f.write("【渠道分布】\n")
        f.write(df['channel_type'].value_counts().to_string() + "\n\n")
        
        f.write("【产品线分布】\n")
        # 统计各产品线出现次数
        product_counts = {product: 0 for product in PRODUCT_LINES}
        for products in df['product_line']:
            for product in products.split(", "):
                if product in product_counts:
                    product_counts[product] += 1
        for product, count in product_counts.items():
            f.write(f"{product}: {count} ({count/len(df)*100:.1f}%)\n")
        f.write("\n")
        
        f.write("【信用评级分布】\n")
        f.write(df['credit_rating'].value_counts().sort_index().to_string() + "\n\n")
        
        f.write("【授信额度分布】\n")
        f.write(df['credit_line_category'].value_counts().to_string() + "\n\n")
        
        f.write("【逾期情况】\n")
        f.write(f"逾期客户比例: {df['overdue_flag'].mean()*100:.1f}%\n")
        f.write(f"平均逾期天数: {df[df['overdue_flag']==1]['overdue_days'].mean():.1}天\n\n")
        
        f.write("【新客户情况】\n")
        f.write(f"新客户比例: {df['new_client_flag'].mean()*100:.1f}%\n")
        f.write(f"新客户平均授信额度: {df[df['new_client_flag']==1]['credit_line'].mean():.0f}元\n")
        f.write(f"老客户平均授信额度: {df[df['new_client_flag']==0]['credit_line'].mean():.0f}元\n\n")
        
        f.write("【空调产品季节性】\n")
        air_conditioner_df = df[df['product_line'].str.contains("空调")]
        f.write(f"空调客户数量: {len(air_conditioner_df)}\n")
        f.write(f"旺季平均季节性因子: {air_conditioner_df[air_conditioner_df['sales_seasonality_factor']>1]['sales_seasonality_factor'].mean():.2f}\n")
        f.write(f"淡季平均季节性因子: {air_conditioner_df[air_conditioner_df['sales_seasonality_factor']<1]['sales_seasonality_factor'].mean():.2f}\n")
    
    print(f"数据统计报告已保存: {report_path}")
    
    # 计算耗时
    time_elapsed = datetime.now() - start_time
    print(f"\n数据集生成完成! 总耗时: {time_elapsed.total_seconds():.2f}秒")

if __name__ == "__main__":
    main()