import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

# ==================== 关键修改1：统一字体配置 ====================
# 优先设置支持中文的字体，且不再被后续配置覆盖
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial', 'DejaVu Sans']  # 黑体优先，英文备用
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.family'] = 'sans-serif'  # 统一字体家族

# ==========================================
# 1. 数据准备 (已替换为你提供的真实数据)
# ==========================================
# 数据格式：Index | Full | w/o WKTB | w/o AFRB | w/o KANLayer | Dataset Name
raw_data = [
    [0, 0.99, 0.966, 0.97, 0.98, 'ArticularyWordRecognition'],
    [1, 0.6, 0.588, 0.477, 0.577, 'AtrialFibrillation'],
    [2, 1, 1, 0.75, 1, 'BasicMotions'],
    [3, 0.994, 0.991, 0.985, 0.988, 'Cricket'],
    [4, 0.588, 0.4, 0.467, 0.566, 'DuckDuckGeese'],
    [5, 0.948, 0.933, 0.94, 0.938, 'Ering'],
    [6, 0.671, 0.641, 0.4667, 0.667, 'FaceDetection'], # 修正拼写 Dection -> Detection
    [7, 0.573, 0.57, 0.557, 0.566, 'FingerMovements'],
    [8, 0.689, 0.677, 0.667, 0.68, 'HandMovementDirection'],
    [9, 0.78, 0.511, 0.667, 0.74, 'Heartbeat'],
    [10, 0.588, 0.561, 0.55, 0.56, 'LSST'],
    [11, 0.989, 0.977, 0.967, 0.98, 'PenDigits'],
    [12, 0.6, 0.277, 0.467, 0.467, 'StandWalkJump'],
    [13, 0.997, 0.981, 0.977, 0.985, 'UM']
]

# 缩写映射表 (保持X轴整洁)
abbr_map = {
    'ArticularyWordRecognition': 'AWR',
    'AtrialFibrillation': 'AF',
    'BasicMotions': 'BM',
    'Cricket': 'Cricket',
    'DuckDuckGeese': 'DDG',
    'Ering': 'Ering',
    'FaceDetection': 'FD',
    'FingerMovements': 'FM',
    'HandMovementDirection': 'HMD',
    'Heartbeat': 'HB',
    'LSST': 'LSST',
    'PenDigits': 'PD',
    'StandWalkJump': 'SWJ',
    'UM': 'UM'
}

# 转换为 DataFrame
plot_data = []
for row in raw_data:
    name = abbr_map.get(row[5], row[5])
    # 变体数据映射
    # Col 1: Full
    # Col 2: w/o WKTB
    # Col 3: w/o AFRB
    # Col 4: w/o KANLayer
    plot_data.append([name, 'w/o WKTB', row[2]])
    plot_data.append([name, 'w/o AFRB', row[3]])
    plot_data.append([name, 'w/o KANLayer', row[4]])
    plot_data.append([name, 'CFPNet (Full)', row[1]])

df = pd.DataFrame(plot_data, columns=['Dataset', 'Variant', 'Accuracy'])

# ==========================================
# 2. 绘图设置
# ==========================================
# ==================== 关键修改2：删除覆盖字体的代码 ====================
# 原代码中以下两行会覆盖中文字体配置，已删除
# plt.rcParams['font.family'] = 'sans-serif'
# plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

fig, ax = plt.subplots(figsize=(14, 6), dpi=300)

# 定义配色：强调 Full Model (深蓝)，弱化其他
colors = {
    'w/o WKTB': '#8dd3c7',      # 浅绿
    'w/o AFRB': '#fdb462',      # 浅橙 (对应下降最显著的 AFRB)
    'w/o KANLayer': '#fb8072',  # 浅红
    'CFPNet (Full)': '#003366'  # 深海军蓝 (权威感)
}

# 3. 绘制柱状图
sns.barplot(x='Dataset', y='Accuracy', hue='Variant', data=df,
            palette=colors, edgecolor='white', linewidth=0.5, ax=ax)

# ==========================================
# 4. 关键优化：高亮 "Ours" 和 "SWJ"
# ==========================================
# Ours 是第14个数据 (Index 13)
ax.axvspan(12.5, 13.5, color='#E6E6FA', alpha=0.5, zorder=0) # Lavender background
ax.text(13, 1.05, '目标任务\n(金属识别)', ha='center', va='bottom', fontsize=11, fontweight='bold', color='#003366')

# 分割线
ax.axvline(12.5, color='gray', linestyle='--', linewidth=1)

# 5. 细节调整
ax.set_ylim(0, 1.15)
ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax.set_xlabel('')
plt.xticks(rotation=45, ha='right', fontsize=11)

# 网格线
ax.grid(True, axis='y', linestyle='--', alpha=0.5)

# 图例优化
plt.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.08),
           frameon=False, fontsize=12)

plt.tight_layout()
plt.savefig('Figure8_Ablation_Final.svg', dpi=300, bbox_inches='tight')
plt.show()