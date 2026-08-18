import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
import json
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import joblib
import os
from sklearn.impute import SimpleImputer
from scipy.stats import skew
import math

warnings.filterwarnings('ignore')

# 设置随机种子以确保结果可重现
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# 1. 数据加载与预处理 - 保持不变
def load_and_preprocess_data(filepath):
    # 读取Excel文件
    df = pd.read_excel(filepath, sheet_name='Sheet1')
    
    print(f"原始数据形状: {df.shape}")
    print(f"原始目标变量统计:\n{df['credit_line'].describe()}")
    
    # 绘制目标变量分布
    plt.figure(figsize=(10, 6))
    sns.histplot(df['credit_line'], bins=50, kde=True)
    plt.title('原始信用额度分布')
    plt.savefig('original_target_distribution.png', dpi=300)
    plt.close()
    
    # 解析JSON列（product_line_ratio）
    try:
        df_product_ratio = pd.json_normalize(df['product_line_ratio'].apply(json.loads))
        df_product_ratio.columns = [f'product_ratio_{col}' for col in df_product_ratio.columns]
        df = pd.concat([df.drop('product_line_ratio', axis=1), df_product_ratio], axis=1)
        print("成功解析JSON列")
    except Exception as e:
        print(f"JSON解析错误: {e}")
        # 如果解析失败，尝试其他方法
        try:
            df['product_line_ratio'] = df['product_line_ratio'].apply(lambda x: json.loads(x) if isinstance(x, str) else {})
            df_product_ratio = pd.json_normalize(df['product_line_ratio'])
            df_product_ratio.columns = [f'product_ratio_{col}' for col in df_product_ratio.columns]
            df = pd.concat([df.drop('product_line_ratio', axis=1), df_product_ratio], axis=1)
            print("使用备用方法解析JSON列")
        except:
            print("无法解析JSON列，将删除该列")
            df = df.drop('product_line_ratio', axis=1)
    
    # 处理日期列（提取年月日）
    df['application_date'] = pd.to_datetime(df['application_date'])
    df['app_year'] = df['application_date'].dt.year
    df['app_month'] = df['application_date'].dt.month
    df['app_day'] = df['application_date'].dt.day
    df['app_dayofweek'] = df['application_date'].dt.dayofweek
    df = df.drop('application_date', axis=1)
    
    # 处理多值产品线（转换为独热编码）
    df['product_line'] = df['product_line'].apply(
        lambda x: [p.strip() for p in str(x).split(',')] if isinstance(x, str) else ['Unknown'])
    mlb = pd.get_dummies(df['product_line'].explode()).groupby(level=0).sum()
    df = pd.concat([df.drop('product_line', axis=1), mlb], axis=1)
    
    # 转换布尔列
    bool_cols = ['is_air_conditioner_main', 'new_client_flag', 'is_main_promotion', 'overdue_flag']
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)
    
    # 对分类变量进行独热编码
    cat_cols = ['channel_type', 'region', 'credit_rating', 'reconciliation_status']
    for col in cat_cols:
        if col in df.columns:
            df = pd.get_dummies(df, columns=[col], prefix=col, drop_first=True)
    
    # 检查并处理缺失值
    print(f"缺失值统计:\n{df.isnull().sum().sort_values(ascending=False).head(10)}")
    
    # 填充缺失值 - 使用更智能的方法
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            # 对于偏态分布的数据使用中位数填充
            if abs(skew(df[col].dropna())) > 1.0:
                imputer = SimpleImputer(strategy='median')
            else:
                imputer = SimpleImputer(strategy='mean')
            df[col] = imputer.fit_transform(df[[col]])
    
    # 删除缺失值过多的列
    missing_threshold = 0.3  # 删除缺失值超过30%的列
    cols_to_drop = df.columns[df.isnull().mean() > missing_threshold]
    if len(cols_to_drop) > 0:
        print(f"删除缺失值过多的列: {list(cols_to_drop)}")
        df = df.drop(cols_to_drop, axis=1)
    
    # 处理非数值列 - 修复错误的关键步骤
    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
    if len(non_numeric_cols) > 0:
        print(f"发现非数值列: {list(non_numeric_cols)}")
        # 尝试将非数值列转换为数值或删除
        for col in non_numeric_cols:
            try:
                # 尝试转换为数值
                df[col] = pd.to_numeric(df[col], errors='coerce')
                # 如果转换后仍有NaN，使用众数填充
                if df[col].isnull().sum() > 0:
                    mode_val = df[col].mode()[0] if not df[col].mode().empty else 0
                    df[col] = df[col].fillna(mode_val)
                print(f"已将列 '{col}' 转换为数值类型")
            except:
                # 如果无法转换，使用标签编码
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                print(f"已对列 '{col}' 使用标签编码")
    
    # 检查目标变量的偏度
    target_skew = skew(df['credit_line'])
    print(f"目标变量偏度: {target_skew:.4f}")
    
    # 对目标变量进行对数变换
    df['credit_line_log'] = np.log1p(df['credit_line'])
    
    # 检查变换后的偏度
    log_target_skew = skew(df['credit_line_log'])
    print(f"对数变换后目标变量偏度: {log_target_skew:.4f}")
    
    print(f"预处理后数据形状: {df.shape}")
    return df

# 2. 特征工程与选择 - 改进版本
def feature_engineering_selection(X_train, X_val, y_train, k_features=50):
    """
    改进的特征工程流程
    """
    print(f"特征工程前特征数量: {X_train.shape[1]}")
    
    # 1. 确保所有数据都是数值类型
    X_train = X_train.select_dtypes(include=[np.number])
    X_val = X_val.select_dtypes(include=[np.number])
    
    # 2. 处理高度相关特征
    corr_matrix = X_train.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
    if to_drop:
        print(f"删除高度相关特征: {to_drop}")
        X_train = X_train.drop(to_drop, axis=1)
        X_val = X_val.drop(to_drop, axis=1)
    
    # 3. 特征选择 - 使用互信息而非f_regression
    if X_train.shape[1] > k_features:
        from sklearn.feature_selection import mutual_info_regression
        mi_scores = mutual_info_regression(X_train, y_train)
        mi_scores = pd.Series(mi_scores, index=X_train.columns)
        selected_features = mi_scores.sort_values(ascending=False).head(k_features).index
        X_train = X_train[selected_features]
        X_val = X_val[selected_features]
        print(f"基于互信息选择保留 {k_features} 个特征")
    else:
        print("特征数量未超过设定值，跳过特征选择")
    
    # 4. 数据标准化 - 使用分位数标准化对异常值更鲁棒
    from sklearn.preprocessing import QuantileTransformer
    scaler = QuantileTransformer(output_distribution='normal', random_state=42)
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    return X_train_scaled, X_val_scaled, scaler, X_train.columns

# 3. PyTorch数据集类 - 保持不变
class CreditDataset(Dataset):
    def __init__(self, features, targets, weights=None):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets.values, dtype=torch.float32).view(-1, 1)
        
        # 样本权重
        if weights is not None:
            self.weights = torch.tensor(weights, dtype=torch.float32)
        else:
            self.weights = None
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        if self.weights is not None:
            return self.features[idx], self.targets[idx], self.weights[idx]
        else:
            return self.features[idx], self.targets[idx]
# 4. Transformer模型架构
class TabularTransformer(nn.Module):
    def __init__(self, input_dim, embed_dim=32, num_heads=4, num_layers=3, ff_dim=128, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # 特征嵌入层
        self.feature_embedding = nn.Linear(1, embed_dim)
        
        # 位置编码
        self.position_embedding = nn.Parameter(torch.zeros(1, input_dim+1, embed_dim))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        
        # [CLS] token用于聚合信息
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 回归头
        self.regression_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
    
    def forward(self, x, return_attn=False):
        # x: [batch_size, input_dim]
        x = x.unsqueeze(-1)  # [batch_size, input_dim, 1]
        x_embed = self.feature_embedding(x)  # [batch_size, input_dim, embed_dim]
        
        # 添加[CLS] token
        cls_tokens = self.cls_token.expand(x_embed.size(0), -1, -1)
        x_embed = torch.cat([cls_tokens, x_embed], dim=1)
        x_embed += self.position_embedding
        
        if return_attn:
            # 注册钩子获取所有层的注意力
            attn_weights = []
            hooks = []
            for layer in self.transformer_encoder.layers:
                hook = layer.self_attn.register_forward_hook(
                    lambda module, input, output: attn_weights.append(output[1].detach())
                )
                hooks.append(hook)
            
            # 前向传播
            transformer_out = self.transformer_encoder(x_embed)
            cls_out = transformer_out[:, 0, :]
            output = self.regression_head(cls_out)
            
            # 移除钩子
            for hook in hooks:
                hook.remove()
            
            return output.squeeze(-1), attn_weights[-1]  # 只返回最后一层的注意力
        else:
            transformer_out = self.transformer_encoder(x_embed)
            cls_out = transformer_out[:, 0, :]
            output = self.regression_head(cls_out)
            return output.squeeze(-1)

# 5. 定义Huber损失 - 保持不变
class HuberLoss(nn.Module):
    def __init__(self, delta=1.0):
        super().__init__()
        self.delta = delta

    def forward(self, y_pred, y_true):
        abs_error = torch.abs(y_true - y_pred)
        quadratic = torch.min(abs_error, torch.tensor(self.delta))
        linear = abs_error - quadratic
        return 0.5 * quadratic ** 2 + self.delta * linear

# 6. 样本权重计算函数 - 改进版本
def calculate_sample_weights(y):
    """为高信用额度样本分配更高权重"""
    # 使用对数变换使权重分布更平滑
    weights = np.log1p(y)
    # 归一化到0.5-2.0范围
    min_weight = weights.min()
    max_weight = weights.max()
    weights = 0.5 + 1.5 * (weights - min_weight) / (max_weight - min_weight + 1e-8)
    return weights

# 7. Optuna目标函数 - 修改为Transformer架构
def objective(trial):
    # 加载和预处理数据
    file_path = 'credit_line_dataset/credit_line_data.xlsx'
    df = load_and_preprocess_data(file_path)
    
    # 分割数据
    X = df.drop(['credit_line', 'credit_line_log', 'client_id'], axis=1, errors='ignore')
    y = df['credit_line_log']  # 使用对数变换后的目标变量
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 特征工程与选择
    X_train_scaled, X_val_scaled, scaler, feature_names = feature_engineering_selection(
        X_train, X_val, y_train, k_features=50
    )
    
    # 定义Transformer的超参数搜索空间
    embed_dim = trial.suggest_categorical('embed_dim', [16, 32, 64])
    num_heads = trial.suggest_categorical('num_heads', [2, 4, 8])
    num_layers = trial.suggest_int('num_layers', 1, 4)
    ff_dim = trial.suggest_categorical('ff_dim', [64, 128, 256])
    dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.4)
    learning_rate = trial.suggest_loguniform('learning_rate', 1e-4, 1e-2)
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
    
    # 创建Transformer模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TabularTransformer(
        input_dim=X_train_scaled.shape[1],
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        ff_dim=ff_dim,
        dropout=dropout_rate
    ).to(device)
    
    # 损失函数
    criterion = HuberLoss(delta=1.0)
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    # 计算样本权重
    train_weights = calculate_sample_weights(np.expm1(y_train.values))
    
    # 创建数据集和数据加载器
    train_dataset = CreditDataset(X_train_scaled, y_train, weights=train_weights)
    val_dataset = CreditDataset(X_val_scaled, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 训练模型
    best_val_mae = float('inf')
    patience = 10
    patience_counter = 0
    
    for epoch in range(100):
        # 训练阶段
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            if len(batch) == 3:
                inputs, targets, weights = batch
                inputs, targets, weights = inputs.to(device), targets.to(device), weights.to(device)
            else:
                inputs, targets = batch
                inputs, targets = inputs.to(device), targets.to(device)
                weights = None
            
            optimizer.zero_grad()
            outputs = model(inputs)
            
            # 加权损失
            if weights is not None:
                loss = (criterion(outputs, targets) * weights).mean()
            else:
                loss = criterion(outputs, targets).mean()
                
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
        
        # 验证阶段（计算MAE）
        model.eval()
        val_mae = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                mae = torch.nn.functional.l1_loss(outputs, targets)
                val_mae += mae.item() * inputs.size(0)
        
        # 计算平均MAE
        val_mae = val_mae / len(val_loader.dataset)
        
        # 早停机制
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    # 返回验证MAE
    return best_val_mae

# 8. 构建最终Transformer模型
def build_final_model(best_params, input_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建Transformer模型
    model = TabularTransformer(
        input_dim=input_size,
        embed_dim=best_params['embed_dim'],
        num_heads=best_params['num_heads'],
        num_layers=best_params['num_layers'],
        ff_dim=best_params['ff_dim'],
        dropout=best_params['dropout_rate']
    ).to(device)
    
    return model

# 9. 训练最终模型 - 保持不变
def train_final_model(model, X_train, y_train, X_val, y_val, learning_rate, weights=None):
    device = next(model.parameters()).device
    
    # 损失函数（使用修复后的HuberLoss）
    criterion = HuberLoss(delta=1.0)
    
    # 优化器 - 添加权重衰减
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    # 学习率调度器 - 更激进的调度
    scheduler = ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=5,
    )
    
    # 创建数据集和数据加载器 - 使用最佳批量大小
    batch_size = 64
    train_dataset = CreditDataset(X_train, y_train, weights=weights)
    val_dataset = CreditDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 训练参数
    num_epochs = 200
    best_mae = float('inf')  # 基于MAE进行早停
    patience = 15
    patience_counter = 0
    
    # 记录训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_mae': [],
        'val_mae': [],
        'lr_history': []
    }
    
    for epoch in range(num_epochs):
        # 记录当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        history['lr_history'].append(current_lr)
        
        # 训练阶段
        model.train()
        epoch_train_loss = 0.0
        epoch_train_mae = 0.0
        
        for batch in train_loader:
            if len(batch) == 3:
                inputs, targets, weights_tensor = batch
                inputs, targets, weights_tensor = inputs.to(device), targets.to(device), weights_tensor.to(device)
            else:
                inputs, targets = batch
                inputs, targets = inputs.to(device), targets.to(device)
                weights_tensor = None
            
            optimizer.zero_grad()
            outputs = model(inputs)
            
            # 计算损失（考虑权重）- 确保损失是标量
            loss_value = criterion(outputs, targets)
            
            if weights_tensor is not None:
                # 加权损失
                weighted_loss = loss_value * weights_tensor
                loss = weighted_loss.mean()
            else:
                loss = loss_value.mean()
                
            # 计算MAE
            mae = torch.nn.functional.l1_loss(outputs, targets)
            
            loss.backward()
            
            # 梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            epoch_train_loss += loss.item() * inputs.size(0)
            epoch_train_mae += mae.item() * inputs.size(0)
        
        # 验证阶段
        model.eval()
        epoch_val_loss = 0.0
        epoch_val_mae = 0.0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                outputs = model(inputs)
                
                # 计算损失 - 确保损失是标量
                loss_value = criterion(outputs, targets).mean()
                
                # 计算MAE
                mae_value = torch.nn.functional.l1_loss(outputs, targets)
                
                epoch_val_loss += loss_value.item() * inputs.size(0)
                epoch_val_mae += mae_value.item() * inputs.size(0)
        
        # 计算平均损失和MAE
        epoch_train_loss /= len(train_loader.dataset)
        epoch_train_mae /= len(train_loader.dataset)
        epoch_val_loss /= len(val_loader.dataset)
        epoch_val_mae /= len(val_loader.dataset)
        
        # 记录历史
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_mae'].append(epoch_train_mae)
        history['val_mae'].append(epoch_val_mae)
        
        # 更新学习率（基于验证损失）
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(epoch_val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        
        if new_lr < old_lr:
            print(f"学习率从 {old_lr:.8f} 降低到 {new_lr:.8f}")
       
        # 早停机制（基于验证MAE）
        if epoch_val_mae < best_mae:
            best_mae = epoch_val_mae
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"保存最佳模型在轮次 {epoch+1}, 验证MAE: {epoch_val_mae:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"早停在 {epoch+1} 轮")
                break
        
        # 打印进度（包含学习率信息）
        print(f"Epoch {epoch+1}/{num_epochs}: "
              f"Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, "
              f"Train MAE: {epoch_train_mae:.4f}, Val MAE: {epoch_val_mae:.4f}, "
              f"LR: {current_lr:.8f}")
    
    # 加载最佳模型
    if os.path.exists('best_model.pth'):
        model.load_state_dict(torch.load('best_model.pth'))
        print("已加载最佳模型")
    else:
        print("未找到最佳模型，使用最终模型")
    
    return model, history

# 10. 分析特征重要性 - 修改为Transformer特性
def analyze_feature_importance(model, feature_names, X_test):
    """分析Transformer模型学到的特征重要性"""
    device = next(model.parameters()).device
    X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    
    model.eval()
    with torch.no_grad():
        # 获取预测和注意力权重
        _, attn_weights = model(X_tensor, return_attn=True)
        
        # 计算[CLS] token对其他特征的注意力权重
        # attn_weights形状: (batch_size, num_heads, seq_len, seq_len)
        # 我们关注[CLS] token(位置0)对其他特征的注意力
        cls_attentions = attn_weights[:, :, 0, 1:]  # (batch_size, num_heads, num_features)
        
        # 计算平均注意力（跨头和样本）
        avg_attentions = torch.mean(cls_attentions, dim=(0, 1)).cpu().numpy()
    
    # 创建特征重要性DataFrame
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': avg_attentions
    }).sort_values('Importance', ascending=False)
    
    # 可视化前20个重要特征
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=feature_importance.head(20))
    plt.title('Top 20 Important Features (Transformer Attention)')
    plt.tight_layout()
    plt.savefig('feature_importance_transformer.png', dpi=300)
    plt.close()
    
    return feature_importance

# 11. 可视化函数 - 保持不变
def plot_optimization_history(study):
    fig = optuna.visualization.plot_optimization_history(study)
    fig.write_image("optimization_history.png")
    fig.show()

def plot_parallel_coordinate(study):
    fig = optuna.visualization.plot_parallel_coordinate(study)
    fig.write_image("parallel_coordinate.png")
    fig.show()

def plot_param_importances(study):
    fig = optuna.visualization.plot_param_importances(study)
    fig.write_image("param_importances.png")
    fig.show()

def plot_training_history(history):
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    
    # 绘制损失曲线
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'], label='Validation')
    axes[0].set_title('Model Loss')
    axes[0].set_ylabel('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.7)
    
    # 绘制MAE曲线
    axes[1].plot(history['train_mae'], label='Train')
    axes[1].plot(history['val_mae'], label='Validation')
    axes[1].set_title('Model MAE')
    axes[1].set_ylabel('MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.7)
    
    # 添加学习率曲线
    axes[2].plot(history['lr_history'], label='Learning Rate', color='purple')
    axes[2].set_title('Learning Rate Schedule')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_xlabel('Epoch')
    axes[2].set_yscale('log')  # 对数尺度更好显示变化
    axes[2].legend()
    axes[2].grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300)
    plt.close()

def plot_predictions(y_true, y_pred, model_name):
    plt.figure(figsize=(10, 6))
    
    # 绘制预测值与真实值的散点图
    plt.scatter(y_true, y_pred, alpha=0.5, color='royalblue')
    
    # 绘制理想预测线
    max_val = max(max(y_true), max(y_pred))
    min_val = min(min(y_true), min(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    
    plt.xlabel('True Values', fontsize=12)
    plt.ylabel('Predictions', fontsize=12)
    plt.title(f'{model_name} - True vs Predicted Values', fontsize=14)
    
    # 添加R²和MAE文本
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    plt.text(0.05, 0.95, f'R² = {r2:.3f}\nMAE = {mae:.2f}', 
             transform=plt.gca().transAxes, 
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{model_name}_predictions.png', dpi=300)
    plt.close()
# 主程序
if __name__ == "__main__":
    # 创建Optuna研究
    study = optuna.create_study(direction='minimize')
    
    # 运行优化
    study.optimize(objective, n_trials=5)  # 运行5次试验
    
    # 输出最佳超参数
    print("最佳超参数:")
    for key, value in study.best_params.items():
        print(f"{key}: {value}")
    print(f"最佳MAE值: {study.best_value}")
    
    # 可视化优化过程
    plot_optimization_history(study)
    plot_parallel_coordinate(study)
    plot_param_importances(study)
    
    # 加载和预处理数据
    file_path = 'credit_line_dataset/credit_line_data.xlsx'
    df = load_and_preprocess_data(file_path)
    
    # 分割数据
    X = df.drop(['credit_line', 'credit_line_log', 'client_id'], axis=1, errors='ignore')
    y = df['credit_line_log']  # 使用对数变换后的目标变量
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 特征工程与选择
    X_train_scaled, X_test_scaled, scaler, feature_names = feature_engineering_selection(
        X_train, X_test, y_train, k_features=50
    )
    
    # 保存特征名称
    pd.Series(feature_names).to_csv('feature_names.csv', index=False)
    print("特征名称已保存")
    
    # 使用最佳超参数构建最终Transformer模型
    best_params = study.best_params
    final_model = build_final_model(best_params, X_train_scaled.shape[1])
    
    # 计算样本权重
    train_weights = calculate_sample_weights(np.expm1(y_train.values))
    
    # 训练最终模型
    final_model, history = train_final_model(
        model=final_model,
        X_train=X_train_scaled,
        y_train=y_train,
        X_val=X_test_scaled,
        y_val=y_test,
        learning_rate=best_params['learning_rate'],
        weights=train_weights
    )
    
    # 评估最终模型
    final_model.eval()
    with torch.no_grad():
        device = next(final_model.parameters()).device
        X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
        y_pred_log = final_model(X_test_tensor).cpu().numpy().flatten()
    
    # 将预测结果转换回原始信用额度
    y_pred = np.expm1(y_pred_log)
    y_test_raw = np.expm1(y_test)
    
    # 计算评估指标 - 使用对数尺度评估更合理
    log_mae = mean_absolute_error(y_test, y_pred_log)
    log_mse = mean_squared_error(y_test, y_pred_log)
    log_r2 = r2_score(y_test, y_pred_log)
    
    # 原始尺度指标仅供参考
    raw_mae = mean_absolute_error(y_test_raw, y_pred)
    raw_mse = mean_squared_error(y_test_raw, y_pred)
    raw_rmse = np.sqrt(raw_mse)
    raw_r2 = r2_score(y_test_raw, y_pred)
    
    print("\n对数尺度评估结果:")
    print(f"平均绝对误差 (MAE): {log_mae:.4f}")
    print(f"均方误差 (MSE): {log_mse:.4f}") 
    print(f"R²分数: {log_r2:.4f}")
    
    print("\n原始尺度评估结果:")
    print(f"平均绝对误差 (MAE): {raw_mae:.2f}")
    print(f"均方误差 (MSE): {raw_mse:.2f}")
    print(f"均方根误差 (RMSE): {raw_rmse:.2f}")
    print(f"R²分数: {raw_r2:.4f}")
    
    # 返回对数尺度的R²作为主要指标
    r2 = log_r2
    
    print("\nTransformer模型评估结果:")
    print(f"平均绝对误差 (MAE): {mae:.2f}")
    print(f"均方误差 (MSE): {mse:.2f}")
    print(f"均方根误差 (RMSE): {rmse:.2f}")
    print(f"R²分数: {r2:.4f}")
    
    # 分析特征重要性（使用注意力机制）
    feature_importance = analyze_feature_importance(final_model, feature_names, X_test_scaled[:1000])
    print("基于注意力的特征重要性:\n", feature_importance.head(20))
    
    # 可视化训练过程和预测结果
    plot_training_history(history)
    plot_predictions(y_test_raw, y_pred, "Transformer_Credit_Model")
    
    # 保存模型和缩放器
    torch.save(final_model.state_dict(), 'transformer_credit_line_model.pth')
    joblib.dump(scaler, 'scaler.pkl')
    print("Transformer模型和缩放器已保存")
    
    # 保存最佳超参数
    best_params_df = pd.DataFrame.from_dict(study.best_params, orient='index', columns=['Value'])
    best_params_df.to_csv('best_transformer_hyperparameters.csv')
    print("最佳超参数已保存")

    # 注意力可视化（可选）
    def visualize_attention(model, features, feature_names, sample_idx=0):
        """可视化特定样本的注意力图"""
        device = next(model.parameters()).device
        sample = torch.tensor(features[sample_idx:sample_idx+1], dtype=torch.float32).to(device)
        
        # 获取注意力权重
        attn_weights = []
        hooks = []
        for layer in model.transformer_encoder.layers:
            hook = layer.self_attn.register_forward_hook(
                lambda module, input, output: attn_weights.append(output[1].detach().cpu())
            )
            hooks.append(hook)
        
        # 前向传播
        _ = model(sample)
        
        # 移除钩子
        for hook in hooks:
            hook.remove()
        
        # 可视化最后一层的注意力
        last_layer_attn = attn_weights[-1][0]  # (num_heads, seq_len, seq_len)
        
        # 平均所有头的注意力
        avg_attn = torch.mean(last_layer_attn, dim=0)[0, 1:]  # [CLS] token对其他特征的注意力
        
        # 创建DataFrame
        attn_df = pd.DataFrame({
            'Feature': feature_names,
            'Attention': avg_attn.numpy()
        }).sort_values('Attention', ascending=False)
        
        # 绘制注意力图
        plt.figure(figsize=(10, 8))
        sns.barplot(x='Attention', y='Feature', data=attn_df.head(15))
        plt.title(f'Feature Attention for Sample {sample_idx}')
        plt.tight_layout()
        plt.savefig(f'sample_{sample_idx}_attention.png', dpi=300)
        plt.close()
        
        return attn_df
    
    # 可视化第一个样本的注意力
    sample_attn = visualize_attention(final_model, X_test_scaled, feature_names, sample_idx=0)
    print(f"样本0的注意力分布:\n{sample_attn.head(10)}")