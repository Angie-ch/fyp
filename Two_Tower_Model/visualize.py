"""
可视化脚本 - 训练曲线和Embedding分布
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

from config import cfg

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 如果没有中文字体,使用英文
try:
    plt.figure()
    plt.text(0.5, 0.5, '测试', fontsize=12)
    plt.close()
except:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']


def plot_training_curves(history_path: str, save_dir: str):
    """
    绘制训练曲线
    
    Args:
        history_path: 训练历史JSON文件路径
        save_dir: 保存目录
    """
    print("Plotting training curves...")
    
    # 加载训练历史
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    train_history = history['train']
    val_history = history['val']
    
    epochs = range(1, len(train_history['loss']) + 1)
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Progress', fontsize=16, fontweight='bold')
    
    # 1. 总损失
    ax = axes[0, 0]
    ax.plot(epochs, train_history['loss'], 'b-', label='Train', linewidth=2)
    ax.plot(epochs, val_history['loss'], 'r-', label='Validation', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Total Loss')
    ax.set_title('Total Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. 对比损失
    ax = axes[0, 1]
    ax.plot(epochs, train_history['contrastive_loss'], 'b-', label='Train', linewidth=2)
    ax.plot(epochs, val_history['contrastive_loss'], 'r-', label='Validation', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Contrastive Loss')
    ax.set_title('Contrastive Loss (InfoNCE)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Top-1准确率
    ax = axes[1, 0]
    ax.plot(epochs, train_history['accuracy_top1'], 'b-', label='Train', linewidth=2)
    ax.plot(epochs, val_history['accuracy_top1'], 'r-', label='Validation', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Top-1 Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    
    # 4. Top-5准确率
    ax = axes[1, 1]
    ax.plot(epochs, train_history['accuracy_top5'], 'b-', label='Train', linewidth=2)
    ax.plot(epochs, val_history['accuracy_top5'], 'r-', label='Validation', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Top-5 Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    # 保存
    save_path = os.path.join(save_dir, 'training_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved to {save_path}")
    plt.close()
    
    # 如果有时序损失,单独绘制
    if len(train_history.get('temporal_loss', [])) > 0:
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, train_history['temporal_loss'], 'b-', label='Train', linewidth=2)
        plt.plot(epochs, val_history['temporal_loss'], 'r-', label='Validation', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Temporal Smoothing Loss')
        plt.title('Temporal Smoothing Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        save_path = os.path.join(save_dir, 'temporal_loss.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved to {save_path}")
        plt.close()


def plot_embedding_distribution_tsne(embeddings: np.ndarray, metadata: list,
                                     save_path: str, title: str = "t-SNE",
                                     sample_size: int = 1000):
    """
    使用t-SNE可视化embedding分布
    
    Args:
        embeddings: embedding数组, shape (N, D)
        metadata: 元数据列表
        save_path: 保存路径
        title: 标题
        sample_size: 采样数量 (t-SNE计算较慢)
    """
    print(f"Plotting t-SNE visualization ({title})...")
    
    # 如果样本太多,随机采样
    if len(embeddings) > sample_size:
        indices = np.random.choice(len(embeddings), sample_size, replace=False)
        embeddings_sample = embeddings[indices]
        metadata_sample = [metadata[i] for i in indices]
    else:
        embeddings_sample = embeddings
        metadata_sample = metadata
    
    # 执行t-SNE
    print("  Computing t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    embeddings_2d = tsne.fit_transform(embeddings_sample)
    
    # 提取年份和台风名称用于着色
    years = np.array([m['year'] for m in metadata_sample])
    typhoon_names = [m['typhoon_name'] for m in metadata_sample]
    
    # 创建图表
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle(f'{title} Visualization', fontsize=16, fontweight='bold')
    
    # 按年份着色
    ax = axes[0]
    scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                        c=years, cmap='viridis', alpha=0.6, s=20)
    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.set_title('Colored by Year')
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Year')
    ax.grid(True, alpha=0.3)
    
    # 按台风着色
    ax = axes[1]
    unique_typhoons = list(set(typhoon_names))
    typhoon_to_id = {name: i for i, name in enumerate(unique_typhoons)}
    typhoon_ids = np.array([typhoon_to_id[name] for name in typhoon_names])
    
    # 如果台风太多,只显示部分
    if len(unique_typhoons) > 20:
        # 显示最常见的20个台风
        from collections import Counter
        typhoon_counts = Counter(typhoon_names)
        top_typhoons = [t[0] for t in typhoon_counts.most_common(20)]
        
        # 过滤数据
        mask = np.array([name in top_typhoons for name in typhoon_names])
        embeddings_2d_filtered = embeddings_2d[mask]
        typhoon_names_filtered = [typhoon_names[i] for i, m in enumerate(mask) if m]
        typhoon_ids_filtered = np.array([typhoon_to_id[name] for name in typhoon_names_filtered])
        
        scatter = ax.scatter(embeddings_2d_filtered[:, 0], embeddings_2d_filtered[:, 1],
                           c=typhoon_ids_filtered, cmap='tab20', alpha=0.6, s=20)
        ax.set_title(f'Colored by Typhoon (Top 20 frequent)')
    else:
        scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1],
                           c=typhoon_ids, cmap='tab20', alpha=0.6, s=20)
        ax.set_title('Colored by Typhoon')
    
    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved to {save_path}")
    plt.close()


def plot_embedding_distribution_pca(embeddings: np.ndarray, metadata: list,
                                   save_path: str, title: str = "PCA"):
    """
    使用PCA可视化embedding分布
    
    Args:
        embeddings: embedding数组, shape (N, D)
        metadata: 元数据列表
        save_path: 保存路径
        title: 标题
    """
    print(f"Plotting PCA visualization ({title})...")
    
    # 执行PCA
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)
    
    print(f"  Explained variance ratio: {pca.explained_variance_ratio_}")
    
    # 提取年份用于着色
    years = np.array([m['year'] for m in metadata])
    
    # 创建图表
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1],
                         c=years, cmap='viridis', alpha=0.6, s=20)
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.title(f'{title} Visualization (Colored by Year)')
    cbar = plt.colorbar(scatter)
    cbar.set_label('Year')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved to {save_path}")
    plt.close()


def plot_embedding_similarity_matrix(image_embeddings: np.ndarray, 
                                    path_embeddings: np.ndarray,
                                    metadata: list, save_path: str,
                                    sample_size: int = 100):
    """
    绘制图像-路径embedding的相似度矩阵
    
    Args:
        image_embeddings: 图像embedding
        path_embeddings: 路径embedding
        metadata: 元数据
        save_path: 保存路径
        sample_size: 采样数量
    """
    print("Plotting similarity matrix...")
    
    # 采样
    if len(image_embeddings) > sample_size:
        indices = np.random.choice(len(image_embeddings), sample_size, replace=False)
        image_embeddings = image_embeddings[indices]
        path_embeddings = path_embeddings[indices]
    
    # 计算相似度矩阵
    # L2归一化
    image_embeddings = image_embeddings / np.linalg.norm(image_embeddings, axis=1, keepdims=True)
    path_embeddings = path_embeddings / np.linalg.norm(path_embeddings, axis=1, keepdims=True)
    
    # 余弦相似度
    similarity_matrix = np.matmul(image_embeddings, path_embeddings.T)
    
    # 绘制
    plt.figure(figsize=(12, 10))
    sns.heatmap(similarity_matrix, cmap='RdYlBu_r', center=0, 
                square=True, linewidths=0, cbar_kws={"shrink": 0.8})
    plt.xlabel('Path Embeddings')
    plt.ylabel('Image Embeddings')
    plt.title('Image-Path Similarity Matrix\n(Diagonal should be high for correct alignment)')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved to {save_path}")
    plt.close()
    
    # 计算对角线和非对角线的平均相似度
    diag_sim = np.diag(similarity_matrix).mean()
    off_diag_sim = (similarity_matrix.sum() - np.diag(similarity_matrix).sum()) / (similarity_matrix.size - len(similarity_matrix))
    
    print(f"  Diagonal similarity (correct pairs): {diag_sim:.4f}")
    print(f"  Off-diagonal similarity (incorrect pairs): {off_diag_sim:.4f}")
    print(f"  Alignment quality: {diag_sim - off_diag_sim:.4f}")


def visualize_embeddings(embedding_dir: str, output_dir: str):
    """
    可视化所有embedding
    
    Args:
        embedding_dir: embedding保存目录
        output_dir: 可视化结果保存目录
    """
    print("\n" + "="*80)
    print("Embedding Visualization")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载embedding和元数据
    print("\nLoading embeddings...")
    
    # 图像embedding
    image_emb_path = os.path.join(embedding_dir, 'image_all_embeddings.npy')
    image_metadata_path = os.path.join(embedding_dir, 'image_all_metadata.json')
    
    image_embeddings = np.load(image_emb_path)
    with open(image_metadata_path, 'r') as f:
        image_metadata = json.load(f)
    
    print(f"  Image embeddings: {image_embeddings.shape}")
    
    # 路径embedding
    path_emb_path = os.path.join(embedding_dir, 'path_all_embeddings.npy')
    path_metadata_path = os.path.join(embedding_dir, 'path_all_metadata.json')
    
    path_embeddings = np.load(path_emb_path)
    with open(path_metadata_path, 'r') as f:
        path_metadata = json.load(f)
    
    print(f"  Path embeddings: {path_embeddings.shape}")
    
    # 可视化
    print("\n" + "-"*80)
    print("Generating visualizations...")
    print("-"*80 + "\n")
    
    # 1. t-SNE可视化
    plot_embedding_distribution_tsne(
        image_embeddings, image_metadata,
        os.path.join(output_dir, 'tsne_image_embeddings.png'),
        title="Image Embeddings t-SNE",
        sample_size=cfg.TSNE_SAMPLE_SIZE
    )
    
    plot_embedding_distribution_tsne(
        path_embeddings, path_metadata,
        os.path.join(output_dir, 'tsne_path_embeddings.png'),
        title="Path Embeddings t-SNE",
        sample_size=cfg.TSNE_SAMPLE_SIZE
    )
    
    # 2. PCA可视化
    plot_embedding_distribution_pca(
        image_embeddings, image_metadata,
        os.path.join(output_dir, 'pca_image_embeddings.png'),
        title="Image Embeddings PCA"
    )
    
    plot_embedding_distribution_pca(
        path_embeddings, path_metadata,
        os.path.join(output_dir, 'pca_path_embeddings.png'),
        title="Path Embeddings PCA"
    )
    
    # 3. 相似度矩阵
    plot_embedding_similarity_matrix(
        image_embeddings, path_embeddings, image_metadata,
        os.path.join(output_dir, 'similarity_matrix.png'),
        sample_size=100
    )
    
    print("\n" + "="*80)
    print("Visualization completed!")
    print(f"  Results saved to: {output_dir}")
    print("="*80)


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize training and embeddings')
    parser.add_argument('--history', type=str, default=None,
                       help='Path to training_history.json')
    parser.add_argument('--embeddings', type=str, default=None,
                       help='Path to embeddings directory')
    parser.add_argument('--output', type=str, default='./visualizations',
                       help='Output directory for visualizations')
    
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    
    # 可视化训练曲线
    if args.history:
        if os.path.exists(args.history):
            print("\n" + "="*80)
            print("Training Curves Visualization")
            print("="*80 + "\n")
            plot_training_curves(args.history, args.output)
        else:
            print(f"Warning: Training history not found at {args.history}")
    else:
        # 尝试从默认位置加载
        default_history = os.path.join(cfg.OUTPUT_DIR, 'training_history.json')
        if os.path.exists(default_history):
            print("\n" + "="*80)
            print("Training Curves Visualization")
            print("="*80 + "\n")
            plot_training_curves(default_history, args.output)
    
    # 可视化embedding
    if args.embeddings:
        if os.path.exists(args.embeddings):
            visualize_embeddings(args.embeddings, args.output)
        else:
            print(f"Warning: Embeddings directory not found at {args.embeddings}")
    else:
        # 尝试从outputs目录找最新的embedding
        if os.path.exists(cfg.OUTPUT_DIR):
            embedding_dirs = [d for d in os.listdir(cfg.OUTPUT_DIR) 
                            if d.startswith('embeddings_') and 
                            os.path.isdir(os.path.join(cfg.OUTPUT_DIR, d))]
            if embedding_dirs:
                latest_dir = sorted(embedding_dirs)[-1]
                embeddings_path = os.path.join(cfg.OUTPUT_DIR, latest_dir)
                visualize_embeddings(embeddings_path, args.output)


if __name__ == "__main__":
    main()

