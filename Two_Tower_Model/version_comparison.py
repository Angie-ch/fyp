"""
可视化所有版本的性能对比
"""
import matplotlib.pyplot as plt
import numpy as np

# 数据
versions = [
    {
        "name": "v1: ResNet50\n(No Pretrain)",
        "train": 97.34,
        "val": 47.41,
        "top5": 80.05,
        "gap": 49.93,
        "color": "#3498db"
    },
    {
        "name": "v2: ResNet18\n(Pretrained)",
        "train": 82.17,
        "val": 40.30,
        "top5": 0,  # 未记录
        "gap": 41.87,
        "color": "#e74c3c"
    },
    {
        "name": "v3: ResNet50\n(Pretrained)",
        "train": 95.42,
        "val": 45.27,
        "top5": 79.10,
        "gap": 50.15,
        "color": "#2ecc71"
    }
]

# 创建图表
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Three-Version Performance Comparison', fontsize=16, fontweight='bold')

# 1. Top-1准确率对比
ax = axes[0, 0]
x = np.arange(len(versions))
width = 0.35
train_vals = [v['train'] for v in versions]
val_vals = [v['val'] for v in versions]

bars1 = ax.bar(x - width/2, train_vals, width, label='Train', alpha=0.8, edgecolor='black')
bars2 = ax.bar(x + width/2, val_vals, width, label='Val', alpha=0.8, edgecolor='black')

# 设置颜色
for bar, v in zip(bars1, versions):
    bar.set_color(v['color'])
    bar.set_alpha(0.6)
for bar, v in zip(bars2, versions):
    bar.set_color(v['color'])
    bar.set_alpha(1.0)

ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Top-1 Accuracy: Train vs Val', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([v['name'] for v in versions], fontsize=10)
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.set_ylim([0, 105])

# 添加数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

# 2. Gap对比
ax = axes[0, 1]
gaps = [v['gap'] for v in versions]
colors = [v['color'] for v in versions]
bars = ax.bar(range(len(versions)), gaps, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Gap (%)', fontsize=12)
ax.set_title('Overfitting Gap (Train - Val)', fontsize=13, fontweight='bold')
ax.set_xticks(range(len(versions)))
ax.set_xticklabels([v['name'] for v in versions], fontsize=10)
ax.grid(axis='y', alpha=0.3)
ax.set_ylim([0, 60])
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 3. Top-5准确率对比
ax = axes[1, 0]
top5_vals = [v['top5'] if v['top5'] > 0 else np.nan for v in versions]
valid_indices = [i for i, v in enumerate(top5_vals) if not np.isnan(v)]
valid_vals = [top5_vals[i] for i in valid_indices]
valid_names = [versions[i]['name'] for i in valid_indices]
valid_colors = [versions[i]['color'] for i in valid_indices]

bars = ax.bar(range(len(valid_vals)), valid_vals, color=valid_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Top-5 Accuracy (%)', fontsize=12)
ax.set_title('Top-5 Validation Accuracy', fontsize=13, fontweight='bold')
ax.set_xticks(range(len(valid_vals)))
ax.set_xticklabels(valid_names, fontsize=10)
ax.grid(axis='y', alpha=0.3)
ax.set_ylim([0, 100])
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 4. 综合评分雷达图
ax = axes[1, 1]
ax.remove()
ax = fig.add_subplot(2, 2, 4, projection='polar')

categories = ['Val Top-1', 'Val Top-5', 'Low Gap', 'Generalization']
N = len(categories)

angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=10)

# 计算综合评分
for i, v in enumerate(versions):
    if v['top5'] == 0:
        continue
    values = [
        v['val'] * 2,  # Val Top-1 (乘2让50%映射到100)
        v['top5'],     # Val Top-5
        100 - v['gap'], # Low Gap (gap越小越好)
        v['val'] * 1.5  # 泛化能力
    ]
    values += values[:1]
    
    ax.plot(angles, values, 'o-', linewidth=2, label=v['name'].replace('\n', ' '), 
            color=v['color'])
    ax.fill(angles, values, alpha=0.15, color=v['color'])

ax.set_ylim(0, 100)
ax.set_title('Overall Performance Radar', fontsize=13, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
ax.grid(True)

plt.tight_layout()

# 保存
import os
os.makedirs('./outputs/figures', exist_ok=True)
save_path = './outputs/figures/version_comparison.png'
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"\n[OK] Version comparison saved to: {save_path}")

plt.show()

