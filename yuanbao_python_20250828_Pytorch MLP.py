import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split, KFold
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

warnings.filterwarnings('ignore')

# 设置随机种子以确保结果可重现
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# 1. 数据加载与预处理
def load_and_preprocess_data(filepath):
    # 读取Excel文件
    df = pd.read_excel(filepath, sheet_name='Sheet1')
    
    print(f"原始数据形状: {df.shape}")
    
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
    
    # 填充缺失值
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    
    # 删除缺失值过多的列
    missing_threshold = 0.3  # 删除缺失值超过30%的列
    cols_to_drop = df.columns[df.isnull().mean() > missing_threshold]
    if len(cols_to_drop) > 0:
        print(f"删除缺失值过多的列: {list(cols_to_drop)}")
        df = df.drop(cols_to_drop, axis=1)
    
    print(f"预处理后数据形状: {df.shape}")
    return df

# 2. 特征工程与选择
def feature_engineering_selection(df, target_col='credit_line', k_features=50):
    # 分离目标变量
    y = df[target_col]
    X = df.drop([target_col, 'client_id'], axis=1, errors='ignore')
    
    # 移除可能存在的类别列
    if 'credit_line_category' in df.columns:
        X = X.drop('credit_line_category', axis=1)
    
    print(f"特征工程前特征数量: {X.shape[1]}")
    
    # 特征选择 - 选择与目标最相关的k个特征
    if X.shape[1] > k_features:
        selector = SelectKBest(score_func=f_regression, k=k_features)
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()]
        X = pd.DataFrame(X_selected, columns=selected_features, index=X.index)
        print(f"特征选择后保留 {k_features} 个特征")
    
    # 数据标准化 - 使用RobustScaler对异常值更鲁棒
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, scaler, X.columns

# 3. PyTorch数据集类
class CreditDataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets.values, dtype=torch.float32).view(-1, 1)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]

# 4. PyTorch模型架构
class CreditModel(nn.Module):
    def __init__(self, input_size, n_layers, layer_sizes, dropout_rate):
        super(CreditModel, self).__init__()
        self.layers = nn.ModuleList()
        
        # 输入层
        self.layers.append(nn.Linear(input_size, layer_sizes[0]))
        self.layers.append(nn.BatchNorm1d(layer_sizes[0]))
        self.layers.append(nn.ReLU())
        self.layers.append(nn.Dropout(dropout_rate))
        
        # 隐藏层
        for i in range(1, n_layers):
            self.layers.append(nn.Linear(layer_sizes[i-1], layer_sizes[i]))
            self.layers.append(nn.BatchNorm1d(layer_sizes[i]))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(dropout_rate))
        
        # 输出层
        self.output_layer = nn.Linear(layer_sizes[-1], 1)
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.output_layer(x)

# 5. Optuna目标函数
def objective(trial):
    # 加载和预处理数据
    file_path = 'credit_line_dataset/credit_line_data.xlsx'
    df = load_and_preprocess_data(file_path)
    X, y, scaler, feature_names = feature_engineering_selection(df, k_features=50)
    
    # 分割数据
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 定义超参数搜索空间
    n_layers = trial.suggest_int('n_layers', 1, 4)
    dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.5)
    learning_rate = trial.suggest_loguniform('learning_rate', 1e-4, 1e-2)
    
    # 层大小配置
    layer_sizes = []
    for i in range(n_layers):
        layer_sizes.append(trial.suggest_categorical(f'units_{i}', [32, 64, 128, 256, 512]))
    
    # 创建模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CreditModel(X_train.shape[1], n_layers, layer_sizes, dropout_rate).to(device)
    
    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 创建数据集和数据加载器
    train_dataset = CreditDataset(X_train, y_train)
    val_dataset = CreditDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # 训练模型
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    for epoch in range(100):
        # 训练阶段
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
        
        # 计算平均损失
        train_loss = train_loss / len(train_loader.dataset)
        val_loss = val_loss / len(val_loader.dataset)
        
        # 早停机制
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    # 返回验证MAE
    return best_val_loss

# 6. 构建最终模型
def build_final_model(best_params, input_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 提取层大小
    layer_sizes = [best_params[f'units_{i}'] for i in range(best_params['n_layers'])]
    
    # 创建模型
    model = CreditModel(
        input_size=input_size,
        n_layers=best_params['n_layers'],
        layer_sizes=layer_sizes,
        dropout_rate=best_params['dropout_rate']
    ).to(device)
    
    return model

# 7. 训练最终模型（修复版本）
def train_final_model(model, X_train, y_train, X_val, y_val, learning_rate):
    device = next(model.parameters()).device
    
    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 移除verbose参数以兼容旧版本
    scheduler = ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=10
    )
    
    # 创建数据集和数据加载器
    train_dataset = CreditDataset(X_train, y_train)
    val_dataset = CreditDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # 训练参数
    num_epochs = 150
    best_loss = float('inf')
    patience = 20
    patience_counter = 0
    
    # 记录训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_mae': [],
        'val_mae': [],
        'lr_history': []  # 添加学习率历史记录
    }
    
    for epoch in range(num_epochs):
        # 记录当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        history['lr_history'].append(current_lr)
        
        # 训练阶段
        model.train()
        epoch_train_loss = 0.0
        epoch_train_mae = 0.0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # 计算MAE
            mae = torch.nn.functional.l1_loss(outputs, targets)
            
            loss.backward()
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
                loss = criterion(outputs, targets)
                mae = torch.nn.functional.l1_loss(outputs, targets)
                
                epoch_val_loss += loss.item() * inputs.size(0)
                epoch_val_mae += mae.item() * inputs.size(0)
        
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
        
        # 更新学习率
        scheduler.step(epoch_val_loss)
        
        # 早停机制
        if epoch_val_loss < best_loss:
            best_loss = epoch_val_loss
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"早停在 {epoch+1} 轮")
                break
        
        # 打印进度（包含学习率信息）
        print(f"Epoch {epoch+1}/{num_epochs}: "
              f"Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, "
              f"Train MAE: {epoch_train_mae:.2f}, Val MAE: {epoch_val_mae:.2f}, "
              f"LR: {current_lr:.8f}")
    
    # 加载最佳模型
    model.load_state_dict(torch.load('best_model.pth'))
    
    return model, history

# 8. 可视化函数（增强版）
def plot_optimization_history(study):
    fig = optuna.visualization.plot_optimization_history(study)
    fig.show()

def plot_parallel_coordinate(study):
    fig = optuna.visualization.plot_parallel_coordinate(study)
    fig.show()

def plot_param_importances(study):
    fig = optuna.visualization.plot_param_importances(study)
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
    plt.show()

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
    plt.show()

# 主程序
if __name__ == "__main__":
    # 创建Optuna研究
    study = optuna.create_study(direction='minimize')
    
    # 运行优化
    study.optimize(objective, n_trials=20)  # 运行20次试验
    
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
    X, y, scaler, feature_names = feature_engineering_selection(df, k_features=50)
    
    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 使用最佳超参数构建最终模型
best_params = study.best_params
final_model = build_final_model(best_params, X_train.shape[1])

# 训练最终模型
final_model, history = train_final_model(
    model=final_model,
    X_train=X_train,
    y_train=y_train,
    X_val=X_test,  # 使用测试集作为验证集
    y_val=y_test,
    learning_rate=best_params['learning_rate']
)

# 评估最终模型
final_model.eval()
with torch.no_grad():
    device = next(final_model.parameters()).device
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_pred_tensor = final_model(X_test_tensor)
    y_pred = y_pred_tensor.cpu().numpy().flatten()

# 计算评估指标
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n最终模型评估结果:")
print(f"平均绝对误差 (MAE): {mae:.2f}")
print(f"均方误差 (MSE): {mse:.2f}")
print(f"均方根误差 (RMSE): {rmse:.2f}")
print(f"R²分数: {r2:.4f}")

# 可视化训练过程和预测结果
plot_training_history(history)
plot_predictions(y_test, y_pred, "Optimized_PyTorch_Model")

# 保存模型和缩放器
torch.save(final_model.state_dict(), 'optimized_credit_line_model.pth')
joblib.dump(scaler, 'scaler.pkl')
print("优化后的模型和缩放器已保存")

# 保存特征名称
pd.Series(feature_names).to_csv('feature_names.csv', index=False)
print("特征名称已保存")

# 保存最佳超参数
best_params_df = pd.DataFrame.from_dict(study.best_params, orient='index', columns=['Value'])
best_params_df.to_csv('best_hyperparameters.csv')
print("最佳超参数已保存")