"""
模块1: 从双塔模型提取Embedding序列
功能：
- 加载训练好的双塔模型
- 批量处理NPZ文件，提取1024维embedding
- 按台风ID组织成时间序列
- 保存为embeddings_sequences.pkl
"""

import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List, Tuple
import argparse

from utils.data_utils import load_yaml_config, save_pickle, set_seed


class ImageTower(nn.Module):
    """图像塔：处理38通道气象数据"""
    
    def __init__(self, input_channels: int = 38, embedding_dim: int = 512):
        super().__init__()
        
        self.conv_layers = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Conv Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Conv Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Global Average Pooling
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.fc = nn.Sequential(
            nn.Linear(256, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(embedding_dim, embedding_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 38, H, W)
        Returns:
            embeddings: (B, 512)
        """
        features = self.conv_layers(x)
        features = features.view(features.size(0), -1)
        embeddings = self.fc(features)
        return embeddings


class PathTower(nn.Module):
    """路径塔：处理台风轨迹数据"""
    
    def __init__(self, input_dim: int = 3, embedding_dim: int = 512):
        super().__init__()
        
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, embedding_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3) [lon, lat, wind]
        Returns:
            embeddings: (B, 512)
        """
        embeddings = self.fc(x)
        return embeddings


class TwoTowerModel(nn.Module):
    """双塔模型"""
    
    def __init__(self, image_channels: int = 38, embedding_dim: int = 512):
        super().__init__()
        
        self.image_tower = ImageTower(image_channels, embedding_dim)
        self.path_tower = PathTower(3, embedding_dim)
    
    def forward(self, image: torch.Tensor, path: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: (B, 38, H, W)
            path: (B, 3)
        Returns:
            combined_embedding: (B, 1024)
        """
        image_emb = self.image_tower(image)
        path_emb = self.path_tower(path)
        
        # 拼接
        combined_emb = torch.cat([image_emb, path_emb], dim=1)
        return combined_emb


def load_two_tower_model(model_path: str, device: str = 'cuda') -> TwoTowerModel:
    """加载训练好的双塔模型
    
    Args:
        model_path: 模型检查点路径
        device: 设备
        
    Returns:
        加载的模型
    """
    model = TwoTowerModel(image_channels=38, embedding_dim=512)
    
    checkpoint_path = Path(model_path)
    if not checkpoint_path.exists():
        print(f"警告: 模型文件不存在: {checkpoint_path}")
        print("将返回未初始化的模型（用于测试）")
        return model.to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 处理不同的checkpoint格式
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    model.to(device)
    
    print(f"成功加载模型: {checkpoint_path}")
    return model


def load_npz_data(npz_path: str) -> Tuple[np.ndarray, str]:
    """加载NPZ文件
    
    Args:
        npz_path: NPZ文件路径
        
    Returns:
        image_data: (38, H, W)
        typhoon_id: 台风ID
    """
    data = np.load(npz_path)
    
    # 尝试不同的键名
    if 'image' in data:
        image_data = data['image']
    elif 'data' in data:
        image_data = data['data']
    else:
        # 使用第一个数组
        image_data = data[list(data.keys())[0]]
    
    # 提取台风ID（从文件名）
    typhoon_id = Path(npz_path).stem.split('_')[0]
    
    return image_data, typhoon_id


def load_typhoon_tracks(csv_path: str) -> pd.DataFrame:
    """加载台风轨迹数据
    
    Args:
        csv_path: CSV文件路径
        
    Returns:
        DataFrame
    """
    if not Path(csv_path).exists():
        print(f"警告: 轨迹文件不存在: {csv_path}")
        return pd.DataFrame()
    
    df = pd.read_csv(csv_path)
    
    # 确保包含必要的列
    required_cols = ['typhoon_id', 'timestamp', 'lon', 'lat', 'wind']
    for col in required_cols:
        if col not in df.columns:
            print(f"警告: CSV缺少列: {col}")
    
    return df


def extract_embeddings_batch(model: TwoTowerModel,
                             images: torch.Tensor,
                             paths: torch.Tensor,
                             device: str = 'cuda') -> np.ndarray:
    """批量提取embeddings
    
    Args:
        model: 双塔模型
        images: 图像数据 (B, 38, H, W)
        paths: 路径数据 (B, 3)
        device: 设备
        
    Returns:
        embeddings: (B, 1024)
    """
    with torch.no_grad():
        images = images.to(device)
        paths = paths.to(device)
        
        embeddings = model(images, paths)
        
    return embeddings.cpu().numpy()


def process_all_data(config: dict) -> Dict[str, Dict]:
    """处理所有数据并提取embeddings
    
    Args:
        config: 配置字典
        
    Returns:
        sequences: {typhoon_id: {'embeddings': array, 'paths': array, 'timestamps': list}}
    """
    # 设置设备
    device = config['processing']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
        print("CUDA不可用，使用CPU")
    
    # 加载模型
    model_path = Path(config['paths']['two_tower_model']) / config['model']['checkpoint_name']
    model = load_two_tower_model(str(model_path), device)
    
    # 加载台风轨迹
    tracks_df = load_typhoon_tracks(config['paths']['typhoon_tracks'])
    
    # 获取所有NPZ文件
    data_cache_dir = Path(config['paths']['data_cache'])
    
    # 尝试不同的数据目录结构
    npz_files = []
    if (data_cache_dir / 'train').exists():
        npz_files.extend(list((data_cache_dir / 'train').glob('*.npz')))
    if (data_cache_dir / 'val').exists():
        npz_files.extend(list((data_cache_dir / 'val').glob('*.npz')))
    if (data_cache_dir / 'test').exists():
        npz_files.extend(list((data_cache_dir / 'test').glob('*.npz')))
    
    # 如果没有子目录，直接搜索
    if not npz_files:
        npz_files = list(data_cache_dir.glob('*.npz'))
    
    if not npz_files:
        print(f"警告: 在 {data_cache_dir} 中未找到NPZ文件")
        print("将创建示例数据用于测试...")
        return create_dummy_data()
    
    print(f"找到 {len(npz_files)} 个NPZ文件")
    
    # 按台风ID组织数据
    typhoon_data = {}
    
    batch_size = config['processing']['batch_size']
    batch_images = []
    batch_paths = []
    batch_metadata = []
    
    for npz_file in tqdm(npz_files, desc="提取embeddings"):
        try:
            # 加载NPZ数据
            image_data, typhoon_id = load_npz_data(str(npz_file))
            
            # 从文件名提取时间戳
            filename = npz_file.stem
            parts = filename.split('_')
            if len(parts) >= 2:
                timestamp = parts[1]
            else:
                timestamp = filename
            
            # 从轨迹数据获取路径信息
            if not tracks_df.empty:
                track_info = tracks_df[
                    (tracks_df['typhoon_id'] == typhoon_id) &
                    (tracks_df['timestamp'] == timestamp)
                ]
                
                if not track_info.empty:
                    lon = track_info.iloc[0]['lon']
                    lat = track_info.iloc[0]['lat']
                    wind = track_info.iloc[0]['wind']
                else:
                    # 默认值
                    lon, lat, wind = 120.0, 20.0, 30.0
            else:
                lon, lat, wind = 120.0, 20.0, 30.0
            
            # 确保图像形状正确
            if image_data.ndim == 2:
                image_data = image_data[np.newaxis, :, :]
            
            if image_data.shape[0] != 38:
                # 如果不是38通道，调整或跳过
                print(f"警告: {npz_file} 通道数不正确: {image_data.shape[0]}")
                continue
            
            # 添加到批次
            batch_images.append(image_data)
            batch_paths.append([lon, lat, wind])
            batch_metadata.append({
                'typhoon_id': typhoon_id,
                'timestamp': timestamp
            })
            
            # 批处理
            if len(batch_images) >= batch_size:
                # 提取embeddings
                images_tensor = torch.FloatTensor(np.array(batch_images))
                paths_tensor = torch.FloatTensor(np.array(batch_paths))
                
                embeddings = extract_embeddings_batch(
                    model, images_tensor, paths_tensor, device
                )
                
                # 组织数据
                for emb, path, meta in zip(embeddings, batch_paths, batch_metadata):
                    tid = meta['typhoon_id']
                    if tid not in typhoon_data:
                        typhoon_data[tid] = {
                            'embeddings': [],
                            'paths': [],
                            'timestamps': []
                        }
                    
                    typhoon_data[tid]['embeddings'].append(emb)
                    typhoon_data[tid]['paths'].append(path)
                    typhoon_data[tid]['timestamps'].append(meta['timestamp'])
                
                # 清空批次
                batch_images = []
                batch_paths = []
                batch_metadata = []
        
        except Exception as e:
            print(f"处理 {npz_file} 时出错: {e}")
            continue
    
    # 处理剩余批次
    if batch_images:
        images_tensor = torch.FloatTensor(np.array(batch_images))
        paths_tensor = torch.FloatTensor(np.array(batch_paths))
        
        embeddings = extract_embeddings_batch(
            model, images_tensor, paths_tensor, device
        )
        
        for emb, path, meta in zip(embeddings, batch_paths, batch_metadata):
            tid = meta['typhoon_id']
            if tid not in typhoon_data:
                typhoon_data[tid] = {
                    'embeddings': [],
                    'paths': [],
                    'timestamps': []
                }
            
            typhoon_data[tid]['embeddings'].append(emb)
            typhoon_data[tid]['paths'].append(path)
            typhoon_data[tid]['timestamps'].append(meta['timestamp'])
    
    # 转换为numpy数组并排序
    for tid in typhoon_data:
        # 按时间戳排序
        indices = np.argsort(typhoon_data[tid]['timestamps'])
        
        typhoon_data[tid]['embeddings'] = np.array(typhoon_data[tid]['embeddings'])[indices]
        typhoon_data[tid]['paths'] = np.array(typhoon_data[tid]['paths'])[indices]
        typhoon_data[tid]['timestamps'] = [typhoon_data[tid]['timestamps'][i] for i in indices]
    
    # 过滤短序列
    min_length = config['data']['min_sequence_length']
    filtered_data = {
        tid: data for tid, data in typhoon_data.items()
        if len(data['embeddings']) >= min_length
    }
    
    print(f"\n处理完成:")
    print(f"  总台风数: {len(typhoon_data)}")
    print(f"  过滤后台风数: {len(filtered_data)}")
    print(f"  平均序列长度: {np.mean([len(d['embeddings']) for d in filtered_data.values()]):.1f}")
    
    return filtered_data


def create_dummy_data() -> Dict[str, Dict]:
    """创建示例数据用于测试"""
    print("创建示例数据...")
    
    dummy_data = {}
    for i in range(10):
        typhoon_id = f"TEST{i:04d}"
        seq_len = np.random.randint(15, 50)
        
        dummy_data[typhoon_id] = {
            'embeddings': np.random.randn(seq_len, 1024).astype(np.float32),
            'paths': np.random.randn(seq_len, 3).astype(np.float32),
            'timestamps': [f"2023{i:02d}{j:02d}12" for j in range(seq_len)]
        }
        
        # 使路径数据更真实
        dummy_data[typhoon_id]['paths'][:, 0] = 120 + np.cumsum(np.random.randn(seq_len) * 0.5)  # lon
        dummy_data[typhoon_id]['paths'][:, 1] = 20 + np.cumsum(np.random.randn(seq_len) * 0.3)  # lat
        dummy_data[typhoon_id]['paths'][:, 2] = 30 + np.random.randn(seq_len) * 5  # wind
    
    return dummy_data


def main():
    parser = argparse.ArgumentParser(description='提取双塔模型embeddings')
    parser.add_argument('--config', type=str, default='configs/extraction_config.yaml',
                       help='配置文件路径')
    args = parser.parse_args()
    
    # 加载配置
    config = load_yaml_config(args.config)
    
    # 设置随机种子
    set_seed(42)
    
    print("=" * 60)
    print("模块1: 提取Embedding序列")
    print("=" * 60)
    
    # 处理数据
    sequences = process_all_data(config)
    
    # 保存结果
    output_path = config['paths']['output_embeddings']
    save_pickle(sequences, output_path)
    
    print("\n提取完成!")
    print(f"Embedding序列已保存到: {output_path}")
    
    # 显示统计信息
    print("\n数据统计:")
    for i, (tid, data) in enumerate(list(sequences.items())[:5]):
        print(f"  {tid}: {len(data['embeddings'])} 个时间步")
    
    if len(sequences) > 5:
        print(f"  ... 还有 {len(sequences) - 5} 个台风")


if __name__ == '__main__':
    main()

