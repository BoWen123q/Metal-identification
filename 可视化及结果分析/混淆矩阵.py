import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 设置支持中文显示，并确保后续设置不会覆盖此配置
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体作为默认中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 在设置绘图大小前确认字体家族设定，确保它不会覆盖之前的中文支持设置
fig, ax = plt.subplots(figsize=(10, 8), dpi=300)

# 1. 完整复刻你图片中的数据
# 行代表 True Class, 列代表 Predicted Class
data_matrix = np.array([
    [404, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # 1-1
    [0, 403, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],   # 1-2
    [0, 0, 404, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # 1-3
    [0, 0, 0, 397, 2, 1, 2, 0, 2, 0, 0, 0],   # 1-4 (主要错误源)
    [0, 0, 0, 0, 404, 0, 0, 0, 0, 0, 0, 0],   # 2-1
    [0, 0, 0, 0, 0, 404, 0, 0, 0, 0, 0, 0],   # 2-2
    [1, 0, 0, 0, 0, 0, 403, 0, 0, 0, 0, 0],   # 2-3
    [0, 0, 0, 0, 0, 0, 0, 404, 0, 0, 0, 0],   # 2-4
    [1, 0, 1, 0, 0, 1, 0, 0, 399, 0, 1, 1],   # 3-1 (次要错误源)
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 404, 0, 0],   # 3-2
    [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 402, 0],   # 3-3
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 404]    # 3-4
])

# 标签定义
labels = [f'{i}-{j}' for i in range(1, 4) for j in range(1, 5)]


# 3. 绘制热力图
# mask=data_matrix==0: 这行代码的作用是把0值对应的格子变白
sns.heatmap(data_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels,
            mask=(data_matrix==0), # 关键：隐藏0值
            linewidths=1, linecolor='white', # 格子间距
            cbar_kws={'label': '样本数量'},
            annot_kws={"size": 10, "weight": "bold"}, # 字体加粗
            ax=ax)

# 4. 添加分组线 (视觉辅助)
# 每4个样本是一组材料，画红线隔开
ax.hlines([4, 8], *ax.get_xlim(), colors='#CC0000', linestyles='--', linewidth=1.5)
ax.vlines([4, 8], *ax.get_ylim(), colors='#CC0000', linestyles='--', linewidth=1.5)


# 在图外侧添加材料分组说明 (可选)
# ax.text(-1.5, 2, 'Material 1\n(1Cr17Ni2)', va='center', ha='center', fontsize=10, rotation=90, color='#333333')
# ax.text(-1.5, 6, 'Material 2\n(2Cr13)', va='center', ha='center', fontsize=10, rotation=90, color='#333333')
# ax.text(-1.5, 10, 'Material 3\n(3Cr13)', va='center', ha='center', fontsize=10, rotation=90, color='#333333')

ax.set_xlabel('预测标签', fontsize=14, fontweight='bold')
ax.set_ylabel('真实标签', fontsize=14, fontweight='bold')
ax.set_title('混淆矩阵: 超声金属信号识别', fontsize=16, pad=20)

plt.tight_layout()
plt.savefig('Figure7_Optimized.svg')
plt.show()