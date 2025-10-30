"""
训练可视化脚本 - 实时显示训练效果
"""
import json
import matplotlib.pyplot as plt
import numpy as np
import os

def visualize_training_progress(history_file='./outputs/training_history.json', 
                                 save_dir='./outputs/figures'):
    """
    可视化训练进度
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 读取训练历史
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    train_loss = history['train']['loss']
    val_loss = history['val']['loss']
    train_acc1 = history['train']['accuracy_top1']
    val_acc1 = history['val']['accuracy_top1']
    train_acc5 = history['train']['accuracy_top5']
    val_acc5 = history['val']['accuracy_top5']
    
    epochs = list(range(1, len(train_loss) + 1))
    
    # 创建大图
    fig = plt.figure(figsize=(20, 12))
    
    # ========== 1. Loss曲线 ==========
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(epochs, train_loss, 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, val_loss, 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # ========== 2. Top-1 准确率曲线 ==========
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(epochs, [x*100 for x in train_acc1], 'b-', label='Train Top-1', linewidth=2)
    ax2.plot(epochs, [x*100 for x in val_acc1], 'r-', label='Val Top-1', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Top-1 Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 105])
    
    # ========== 3. Top-5 准确率曲线 ==========
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(epochs, [x*100 for x in train_acc5], 'b-', label='Train Top-5', linewidth=2)
    ax3.plot(epochs, [x*100 for x in val_acc5], 'r-', label='Val Top-5', linewidth=2)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Accuracy (%)', fontsize=12)
    ax3.set_title('Top-5 Accuracy', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0, 105])
    
    # ========== 4. 过拟合分析 ==========
    ax4 = plt.subplot(2, 3, 4)
    gap = [(t - v)*100 for t, v in zip(train_acc1, val_acc1)]
    ax4.plot(epochs, gap, 'purple', linewidth=2)
    ax4.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax4.fill_between(epochs, gap, 0, alpha=0.3, color='purple')
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Gap (%)', fontsize=12)
    ax4.set_title('Overfitting Gap (Train Top-1 - Val Top-1)', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # ========== 5. 学习曲线平滑版 ==========
    ax5 = plt.subplot(2, 3, 5)
    # 使用移动平均平滑曲线
    window = min(10, len(train_loss) // 10 + 1)
    train_loss_smooth = np.convolve(train_loss, np.ones(window)/window, mode='valid')
    val_loss_smooth = np.convolve(val_loss, np.ones(window)/window, mode='valid')
    epochs_smooth = epochs[:len(train_loss_smooth)]
    
    ax5.plot(epochs_smooth, train_loss_smooth, 'b-', label='Train Loss (smooth)', linewidth=2)
    ax5.plot(epochs_smooth, val_loss_smooth, 'r-', label='Val Loss (smooth)', linewidth=2)
    ax5.set_xlabel('Epoch', fontsize=12)
    ax5.set_ylabel('Loss', fontsize=12)
    ax5.set_title('Smoothed Learning Curves', fontsize=14, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)
    
    # ========== 6. 关键指标汇总 ==========
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    # 计算最佳指标
    best_val_acc1_idx = np.argmax(val_acc1)
    best_val_acc1 = val_acc1[best_val_acc1_idx] * 100
    best_val_acc5 = val_acc5[best_val_acc1_idx] * 100
    final_train_acc1 = train_acc1[-1] * 100
    final_val_acc1 = val_acc1[-1] * 100
    final_gap = final_train_acc1 - final_val_acc1
    
    summary_text = f"""
TRAINING SUMMARY
{'='*50}

FINAL RESULTS (Epoch {len(epochs)}):
  Train Top-1: {final_train_acc1:.2f}%
  Val Top-1:   {final_val_acc1:.2f}%
  Val Top-5:   {val_acc5[-1]*100:.2f}%
  
BEST VALIDATION (Epoch {best_val_acc1_idx + 1}):
  Val Top-1: {best_val_acc1:.2f}%
  Val Top-5: {best_val_acc5:.2f}%
  
OVERFITTING ANALYSIS:
  Final Gap: {final_gap:.2f}%
  Status: {'SEVERE' if final_gap > 50 else 'MODERATE' if final_gap > 30 else 'GOOD' if final_gap > 10 else 'EXCELLENT'}
  
IMPROVEMENT:
  Top-1: {val_acc1[0]*100:.2f}% -> {final_val_acc1:.2f}%
  Delta: {(final_val_acc1 - val_acc1[0]*100):.2f}%
"""
    
    ax6.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
             verticalalignment='center', bbox=dict(boxstyle='round', 
             facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    
    # 保存图片
    save_path = os.path.join(save_dir, 'training_progress.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n[OK] Training visualization saved to: {save_path}")
    
    # 显示图片
    plt.show()
    
    return fig


def visualize_comparison(save_dir='./outputs/figures'):
    """
    对比不同版本模型的性能
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 三个版本的数据
    models = [
        {
            "name": "Year-split\n(ResNet18)",
            "val_top1": 10.55,
            "val_top5": 30.55,
            "train": 97.63,
            "gap": 87.08
        },
        {
            "name": "Random-split\n(ResNet50)",
            "val_top1": 37.82,
            "val_top5": 76.14,
            "train": 97.34,
            "gap": 59.52
        },
        {
            "name": "Pretrained\n(ResNet50)",
            "val_top1": 47.41,
            "val_top5": 80.05,
            "train": 96.98,
            "gap": 49.57
        }
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Val Top-1对比
    ax1 = axes[0, 0]
    names = [m['name'] for m in models]
    val_top1 = [m['val_top1'] for m in models]
    colors = ['#ff6b6b', '#feca57', '#48dbfb']
    bars1 = ax1.bar(names, val_top1, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Val Top-1 Accuracy (%)', fontsize=12)
    ax1.set_title('Validation Top-1 Accuracy Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylim([0, 60])
    ax1.grid(axis='y', alpha=0.3)
    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 2. Val Top-5对比
    ax2 = axes[0, 1]
    val_top5 = [m['val_top5'] for m in models]
    bars2 = ax2.bar(names, val_top5, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Val Top-5 Accuracy (%)', fontsize=12)
    ax2.set_title('Validation Top-5 Accuracy Comparison', fontsize=14, fontweight='bold')
    ax2.set_ylim([0, 100])
    ax2.grid(axis='y', alpha=0.3)
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 3. 过拟合对比
    ax3 = axes[1, 0]
    gaps = [m['gap'] for m in models]
    bars3 = ax3.bar(names, gaps, color=['#ee5a6f', '#f7b731', '#20bf6b'], 
                    alpha=0.8, edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('Overfitting Gap (%)', fontsize=12)
    ax3.set_title('Overfitting Gap (Train - Val)', fontsize=14, fontweight='bold')
    ax3.set_ylim([0, 100])
    ax3.grid(axis='y', alpha=0.3)
    for bar in bars3:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 4. 综合对比雷达图
    ax4 = axes[1, 1]
    ax4.remove()
    ax4 = fig.add_subplot(2, 2, 4, projection='polar')
    
    categories = ['Val Top-1', 'Val Top-5', 'Low Gap', 'Generalization']
    N = len(categories)
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    ax4.set_theta_offset(np.pi / 2)
    ax4.set_theta_direction(-1)
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(categories, fontsize=10)
    
    # 归一化数据到0-100
    for i, model in enumerate(models):
        values = [
            model['val_top1'] * 2,  # 乘2让50%映射到100
            model['val_top5'],
            100 - model['gap'],  # 反转，gap越小越好
            model['val_top1'] * 1.5  # 泛化能力
        ]
        values += values[:1]
        ax4.plot(angles, values, 'o-', linewidth=2, label=model['name'].replace('\n', ' '), 
                color=colors[i])
        ax4.fill(angles, values, alpha=0.15, color=colors[i])
    
    ax4.set_ylim(0, 100)
    ax4.set_title('Overall Performance Radar', fontsize=14, fontweight='bold', pad=20)
    ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax4.grid(True)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'model_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"[OK] Model comparison saved to: {save_path}")
    
    plt.show()
    
    return fig


if __name__ == "__main__":
    print("="*80)
    print("TRAINING VISUALIZATION")
    print("="*80)
    
    # 1. 可视化训练进度
    print("\n1. Generating training progress visualization...")
    visualize_training_progress()
    
    # 2. 可视化模型对比
    print("\n2. Generating model comparison visualization...")
    visualize_comparison()
    
    print("\n" + "="*80)
    print("Visualization completed!")
    print("="*80)

