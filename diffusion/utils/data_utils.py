"""数据处理工具函数"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional
import pickle
from pathlib import Path


def load_yaml_config(config_path: str) -> dict:
    """加载YAML配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    import yaml
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def save_pickle(data: any, filepath: str) -> None:
    """保存pickle文件
    
    Args:
        data: 要保存的数据
        filepath: 文件路径
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    print(f"数据已保存到: {filepath}")


def load_pickle(filepath: str) -> any:
    """加载pickle文件
    
    Args:
        filepath: 文件路径
        
    Returns:
        加载的数据
    """
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data


def normalize_features(data: np.ndarray, 
                       mean: Optional[np.ndarray] = None,
                       std: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """标准化特征
    
    Args:
        data: 输入数据 (N, D)
        mean: 均值（如果为None则计算）
        std: 标准差（如果为None则计算）
        
    Returns:
        normalized_data, mean, std
    """
    if mean is None:
        mean = np.mean(data, axis=0)
    if std is None:
        std = np.std(data, axis=0)
        std = np.where(std == 0, 1, std)  # 避免除零
    
    normalized_data = (data - mean) / std
    return normalized_data, mean, std


def haversine_distance(lon1: float, lat1: float, 
                       lon2: float, lat2: float) -> float:
    """计算两点间的大圆距离（公里）
    
    Args:
        lon1, lat1: 第一个点的经纬度
        lon2, lat2: 第二个点的经纬度
        
    Returns:
        距离（公里）
    """
    from math import radians, cos, sin, asin, sqrt
    
    # 转换为弧度
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    
    # Haversine公式
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371  # 地球半径（公里）
    
    return c * r


def haversine_distance_vectorized(lon1: np.ndarray, lat1: np.ndarray,
                                   lon2: np.ndarray, lat2: np.ndarray) -> np.ndarray:
    """向量化计算大圆距离
    
    Args:
        lon1, lat1: 第一组点的经纬度数组
        lon2, lat2: 第二组点的经纬度数组
        
    Returns:
        距离数组（公里）
    """
    # 转换为弧度
    lon1, lat1, lon2, lat2 = np.radians(lon1), np.radians(lat1), np.radians(lon2), np.radians(lat2)
    
    # Haversine公式
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    r = 6371  # 地球半径（公里）
    
    return c * r


class EmbeddingSequenceDataset(Dataset):
    """Embedding序列数据集"""
    
    def __init__(self, sequences: List[Dict], 
                 seq_len: int, 
                 pred_len: int,
                 normalize: bool = True):
        """
        Args:
            sequences: embedding序列列表
            seq_len: 输入序列长度
            pred_len: 预测序列长度
            normalize: 是否标准化路径数据
        """
        self.sequences = sequences
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.normalize = normalize
        
        # 计算标准化参数
        if normalize:
            all_paths = []
            for seq in sequences:
                # 兼容不同的键名
                if 'path_data' in seq:
                    all_paths.append(seq['path_data'])
                elif 'target_paths' in seq:
                    all_paths.append(seq['target_paths'])
            all_paths = np.concatenate(all_paths, axis=0)
            self.path_mean = np.mean(all_paths, axis=0)
            self.path_std = np.std(all_paths, axis=0)
            self.path_std = np.where(self.path_std == 0, 1, self.path_std)
        else:
            self.path_mean = np.zeros(3)
            self.path_std = np.ones(3)
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = self.sequences[idx]
        
        # 输入embedding
        input_emb = seq['input_embeddings']  # (seq_len, 1024)
        
        # 目标路径
        target_path = seq['target_paths']  # (pred_len, 3)
        
        # 标准化
        if self.normalize:
            target_path = (target_path - self.path_mean) / self.path_std
        
        return (
            torch.FloatTensor(input_emb),
            torch.FloatTensor(target_path)
        )


class TyphoonDataset(Dataset):
    """台风轨迹数据集（用于Diffusion）"""
    
    def __init__(self, data: List[Dict], normalize: bool = True):
        """
        Args:
            data: 数据列表，每个元素包含 'condition' 和 'target'
            normalize: 是否标准化
        """
        self.data = data
        self.normalize = normalize
        
        # 计算标准化参数
        if normalize:
            all_targets = np.array([d['target'] for d in data])
            self.target_mean = np.mean(all_targets)
            self.target_std = np.std(all_targets)
            if self.target_std == 0:
                self.target_std = 1.0
        else:
            self.target_mean = 0.0
            self.target_std = 1.0
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.data[idx]
        
        condition = item['condition']  # (seq_len * 1024,)
        target = item['target']  # (pred_len * 3,)
        
        # 标准化
        if self.normalize:
            target = (target - self.target_mean) / self.target_std
        
        return (
            torch.FloatTensor(condition),
            torch.FloatTensor(target)
        )


def create_dataloader(dataset: Dataset,
                     batch_size: int,
                     shuffle: bool = True,
                     num_workers: int = 4,
                     pin_memory: bool = True) -> DataLoader:
    """创建DataLoader
    
    Args:
        dataset: 数据集
        batch_size: 批次大小
        shuffle: 是否打乱
        num_workers: 工作线程数
        pin_memory: 是否固定内存
        
    Returns:
        DataLoader对象
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )


def split_dataset(data: List, 
                 train_ratio: float = 0.8,
                 val_ratio: float = 0.1) -> Tuple[List, List, List]:
    """划分数据集
    
    Args:
        data: 完整数据列表
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        
    Returns:
        train_data, val_data, test_data
    """
    n = len(data)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    train_data = data[:n_train]
    val_data = data[n_train:n_train + n_val]
    test_data = data[n_train + n_val:]
    
    return train_data, val_data, test_data


def set_seed(seed: int = 42) -> None:
    """设置随机种子
    
    Args:
        seed: 随机种子
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

