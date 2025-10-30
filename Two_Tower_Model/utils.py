"""
工具函数
"""
import os
import torch
import numpy as np
import random
from typing import Optional


def set_seed(seed: int):
    """设置所有随机种子以确保可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> dict:
    """
    统计模型参数
    
    Returns:
        dict: 包含总参数数、可训练参数数等信息
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'frozen': frozen_params,
        'trainable_percent': trainable_params / total_params * 100 if total_params > 0 else 0
    }


def get_model_size(model: torch.nn.Module) -> float:
    """
    估算模型大小 (MB)
    
    Returns:
        float: 模型大小 (MB)
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb


def load_checkpoint(checkpoint_path: str, model: torch.nn.Module, 
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                    device: torch.device = None):
    """
    加载检查点
    
    Args:
        checkpoint_path: 检查点路径
        model: 模型
        optimizer: 优化器 (可选)
        scheduler: 学习率调度器 (可选)
        device: 设备
    
    Returns:
        dict: 检查点信息 (epoch, best_loss, best_accuracy等)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 加载优化器状态
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # 加载调度器状态
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    info = {
        'epoch': checkpoint.get('epoch', 0),
        'best_loss': checkpoint.get('best_loss', float('inf')),
        'best_accuracy': checkpoint.get('best_accuracy', 0.0),
        'config': checkpoint.get('config', {})
    }
    
    return info


def save_predictions(image_embeddings: np.ndarray, path_embeddings: np.ndarray,
                    metadata: list, save_path: str):
    """
    保存预测结果和检索结果
    
    Args:
        image_embeddings: 图像embedding
        path_embeddings: 路径embedding
        metadata: 元数据
        save_path: 保存路径
    """
    from sklearn.metrics.pairwise import cosine_similarity
    import json
    
    # 计算相似度矩阵
    similarity_matrix = cosine_similarity(image_embeddings, path_embeddings)
    
    # 对于每个图像,找到最相似的top-k路径
    top_k = 5
    top_k_indices = np.argsort(-similarity_matrix, axis=1)[:, :top_k]
    
    results = []
    for i, top_indices in enumerate(top_k_indices):
        result = {
            'image_index': i,
            'image_metadata': metadata[i],
            'top_matches': []
        }
        
        for rank, j in enumerate(top_indices):
            result['top_matches'].append({
                'rank': rank + 1,
                'path_index': int(j),
                'similarity': float(similarity_matrix[i, j]),
                'path_metadata': metadata[j],
                'is_correct': i == j  # 正确匹配应该是i==j
            })
        
        results.append(result)
    
    # 保存结果
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # 计算准确率统计
    correct_at_1 = sum(1 for r in results if r['top_matches'][0]['is_correct'])
    correct_at_5 = sum(1 for r in results if any(m['is_correct'] for m in r['top_matches']))
    
    stats = {
        'total_samples': len(results),
        'top1_accuracy': correct_at_1 / len(results),
        'top5_accuracy': correct_at_5 / len(results),
        'mean_similarity_correct': float(np.diag(similarity_matrix).mean()),
        'mean_similarity_incorrect': float((similarity_matrix.sum() - np.diag(similarity_matrix).sum()) / 
                                          (similarity_matrix.size - len(similarity_matrix)))
    }
    
    stats_path = save_path.replace('.json', '_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"Saved predictions to {save_path}")
    print(f"Top-1 Accuracy: {stats['top1_accuracy']:.4f}")
    print(f"Top-5 Accuracy: {stats['top5_accuracy']:.4f}")


def estimate_training_time(num_samples: int, batch_size: int, num_epochs: int,
                          seconds_per_batch: float = 1.0) -> dict:
    """
    估算训练时间
    
    Args:
        num_samples: 样本数量
        batch_size: batch size
        num_epochs: epoch数量
        seconds_per_batch: 每个batch的平均时间(秒)
    
    Returns:
        dict: 时间估算信息
    """
    num_batches = num_samples // batch_size
    total_batches = num_batches * num_epochs
    total_seconds = total_batches * seconds_per_batch
    
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)
    
    return {
        'num_batches_per_epoch': num_batches,
        'total_batches': total_batches,
        'estimated_time_seconds': total_seconds,
        'estimated_time_formatted': f"{hours}h {minutes}m {seconds}s"
    }


def check_gpu_memory():
    """检查GPU内存使用情况"""
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"Found {device_count} GPU(s)")
        
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            total_memory = props.total_memory / 1024**3  # GB
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            
            print(f"\nGPU {i}: {props.name}")
            print(f"  Total memory: {total_memory:.2f} GB")
            print(f"  Allocated: {allocated:.2f} GB")
            print(f"  Reserved: {reserved:.2f} GB")
            print(f"  Free: {total_memory - reserved:.2f} GB")
    else:
        print("No GPU available")


def get_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    """获取当前学习率"""
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0


class AverageMeter:
    """计算并存储平均值和当前值"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


if __name__ == "__main__":
    # 测试工具函数
    print("Testing utility functions...\n")
    
    # 测试GPU内存
    print("GPU Memory Status:")
    print("-" * 50)
    check_gpu_memory()
    
    # 测试训练时间估算
    print("\n\nTraining Time Estimation:")
    print("-" * 50)
    time_est = estimate_training_time(
        num_samples=5000,
        batch_size=16,
        num_epochs=100,
        seconds_per_batch=0.5
    )
    print(f"Batches per epoch: {time_est['num_batches_per_epoch']}")
    print(f"Total batches: {time_est['total_batches']}")
    print(f"Estimated time: {time_est['estimated_time_formatted']}")
    
    # 测试参数统计
    print("\n\nModel Parameter Statistics:")
    print("-" * 50)
    from models import build_model
    model = build_model()
    params = count_parameters(model)
    print(f"Total parameters: {params['total']:,}")
    print(f"Trainable parameters: {params['trainable']:,}")
    print(f"Frozen parameters: {params['frozen']:,}")
    print(f"Trainable percentage: {params['trainable_percent']:.2f}%")
    
    model_size = get_model_size(model)
    print(f"Model size: {model_size:.2f} MB")

