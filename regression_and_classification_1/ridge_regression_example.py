import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# ==========================================
# 1. 生成一份简单但带有噪声的模拟数据 (m个样本, d个特征)
# ==========================================
np.random.seed(42) # 保证每次运行结果一致
m = 100  # 样本数量 (100套房子)
d = 5    # 特征数量 (面积, 房龄, 卧室数, 楼层, 距离市中心)

# 生成特征矩阵 X
X = np.random.rand(m, d) * 100  # 假设每个特征在 0 到 100 之间

# 生成真实的权重和偏置 (我们假设真实模型是 y = 5*x1 + 3*x2 + ... + 噪声)
true_weights = np.array([5, 3, 0, -2, 1.5])
true_bias = 20

# 生成目标值 y，并加入一些随机噪声
y = X @ true_weights + true_bias + np.random.randn(m) * 15

print(f"数据维度: X = {X.shape}, y = {y.shape}")
print("-" * 50)

#对比归一化前后的数据
#print(X[:5][:5])

# ==========================================
# 2. 划分训练集和测试集
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 3. 数据标准化 (极其重要！)
# ==========================================
# Ridge 回归对特征的尺度非常敏感。如果特征范围差异很大（比如面积是100，楼层是1），
# 惩罚项会失衡。因此必须先标准化（均值为0，方差为1）。
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#standardscalar做的是x = \frac{x-\miu}{\sigma}
# print(X_test_scaled[:5][:5])
# print(X_train_scaled[:5][:5])

# ==========================================
# 4. 训练 Ridge 模型并对比不同 lambda (alpha) 的效果
# ==========================================
# 在 sklearn 中，lambda 对应的参数名是 'alpha'
lambdas = [0, 0.1, 1.0, 10.0, 100.0]

print("不同 Lambda 值下的模型表现：")
print(f"{'Lambda':<10} | {'训练集 MSE':<15} | {'测试集 MSE':<15}")
print("-" * 50)

for lam in lambdas:
    # 初始化 Ridge 模型
    # 如果 lambda=0，其实就等价于普通的最小二乘法 (普通线性回归)
    ridge_model = Ridge(alpha=lam) 
    
    # 训练模型
    ridge_model.fit(X_train_scaled, y_train)
    
    # 预测
    y_train_pred = ridge_model.predict(X_train_scaled)
    y_test_pred = ridge_model.predict(X_test_scaled)
    
    # 计算均方误差 (MSE)
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    
    print(f"{lam:<10} | {train_mse:<15.2f} | {test_mse:<15.2f}")

# ==========================================
# 5. 查看最优模型的权重系数
# ==========================================
best_model = Ridge(alpha=1.0)
best_model.fit(X_train_scaled, y_train)

print("\n最终模型（Alpha=1.0）的权重系数：")
print("截距 (bias):", best_model.intercept_)
print("权重 (w):", best_model.coef_)
print(f"真实的权重 (对比用): {true_weights}")