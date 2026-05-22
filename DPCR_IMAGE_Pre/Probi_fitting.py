import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import norm

# =========================
# 1. 输入数据
# =========================
data = pd.DataFrame({
    'conc': [0, 0.1, 0.2, 0.5, 1, 2, 5],
    'positive': [1, 5, 10, 19, 20, 20, 20],
    'total': [20, 20, 20, 20, 20, 20, 20]
})

# 检出率
data['rate'] = data['positive'] / data['total']

# =========================
# 2. 对数模型数据预处理
# =========================
# 剔除浓度为 0 的数据（因为对数模型无法处理0）
data_log = data[data['conc'] > 0].copy()

# 对浓度取常用对数 (Log10)
data_log['log_conc'] = np.log10(data_log['conc'])

# =========================
# 3. 对数 Probit 回归拟合
# =========================
# 自变量（加入常数项/截距）
X = sm.add_constant(data_log['log_conc'])

# GLM + Binomial + Probit
model = sm.GLM(
    data_log['rate'],
    X,
    family=sm.families.Binomial(
        link=sm.families.links.Probit()
    ),
    freq_weights=data_log['total']
)

result = model.fit()
print("=================== Probit 拟合报告 (对数模型) ===================")
print(result.summary())

# =========================
# 4. 提取参数与计算 LOD95
# =========================
beta0 = result.params['const']
beta1 = result.params['log_conc']

print("\n=================== 参数提取与计算 ===================")
print(f"β0 (截距) = {beta0:.4f}")
print(f"β1 (斜率) = {beta1:.4f}")

# 计算 95% 对应的 Z 值
z95 = norm.ppf(0.95)

# 解方程: z95 = beta0 + beta1 * log10(LOD95)
log10_lod95 = (z95 - beta0) / beta1
lod95 = 10 ** log10_lod95

print(f"对数最低检测限 log10(LOD95) = {log10_lod95:.4f}")
print(f"实际最低检测限 LOD95 = {lod95:.4f}")
print("=====================================================")

# =========================
# 5. 绘图 (以原始浓度 X 轴展示 S 型曲线)
# =========================
# 生成用于画平滑曲线的浓度点（从 0.05 到 5，避免 0）
x_plot_raw = np.linspace(0.05, 5, 300)
x_plot_log = np.log10(x_plot_raw)

# 构造预测矩阵
X_plot = sm.add_constant(x_plot_log)
y_plot = result.predict(X_plot)

plt.figure(figsize=(7, 5))

# 1. 绘制原始实验点 (包含0浓度点，用于直观对比)
plt.scatter(
    data['conc'],
    data['rate'],
    color='red',
    s=80,
    label='Experimental Data',
    zorder=3
)

# 2. 绘制对数模型拟合曲线
plt.plot(
    x_plot_raw,
    y_plot,
    color='dodgerblue',
    linewidth=2,
    label='Log10-Probit Fit Curve'
)

# 3. 绘制 95% 概率水平线
plt.axhline(0.95, color='gray', linestyle='--', alpha=0.7)

# 4. 绘制 LOD95 垂直指示线
plt.axvline(lod95, color='forestgreen', linestyle='--', alpha=0.8,
            label=f'LOD95 = {lod95:.3f}')

# 5. 图表修饰
plt.xlabel('Concentration(copies/μL)')
plt.ylabel('Detection Probability(%)')
plt.xlim(-0.2, 5.2)
plt.ylim(-0.05, 1.05)
plt.title('Log10-Probit Regression for LOD95')
plt.legend(loc='lower right')
plt.grid(axis='both', linestyle=':', alpha=0.5)

plt.show()