"""
数据加载与预处理模块
"""
import os
import numpy as np
import pandas as pd
import xarray as xr
import torch
from torch.utils.data import Dataset, DataLoader
from datetime import datetime
from typing import Dict, Tuple, List, Optional
from config import cfg
import warnings
warnings.filterwarnings('ignore')


class TyphoonDataset(Dataset):
    """台风双塔模型数据集"""
    
    def __init__(self, years: List[int], sequence_length: int = 8, 
                 augmentation: bool = False):
        """
        Args:
            years: 使用的年份列表
            sequence_length: 路径序列长度
            augmentation: 是否使用数据增强
        """
        self.years = years
        self.sequence_length = sequence_length
        self.augmentation = augmentation
        
        # 加载CSV数据
        self.df = pd.read_csv(cfg.CSV_PATH)
        self.df = self.df[self.df['year'].isin(years)]
        
        # 构建时间到文件的映射
        self.time_to_file = self._build_time_to_file_mapping()
        
        # 构建有效样本列表
        self.samples = self._build_samples()
        
        print(f"Dataset initialized for years {years}")
        print(f"Total samples: {len(self.samples)}")
        
    def _build_time_to_file_mapping(self) -> Dict[str, str]:
        """构建时间戳到NC文件的映射"""
        time_to_file = {}
        
        for year in self.years:
            year_dir = os.path.join(cfg.FUSED_DATA_DIR, f"Fused_Data_{year}")
            if not os.path.exists(year_dir):
                print(f"Warning: Directory not found: {year_dir}")
                continue
                
            nc_files = [f for f in os.listdir(year_dir) if f.endswith('.nc')]
            
            for nc_file in nc_files:
                # 解析文件名: era5_merged_20180208_20180208_0600_fused.nc
                parts = nc_file.split('_')
                if len(parts) >= 5:
                    date_str = parts[2]  # 20180208
                    time_str = parts[4]  # 0600
                    
                    # 转换为CSV中的time格式: ddmmhh
                    month = date_str[4:6]
                    day = date_str[6:8]
                    hour = time_str[:2]
                    time_key = f"{day}{month}{hour}"
                    
                    year_key = int(date_str[:4])
                    full_key = f"{year_key}_{time_key}"
                    time_to_file[full_key] = os.path.join(year_dir, nc_file)
        
        print(f"Mapped {len(time_to_file)} time points to NC files")
        return time_to_file
    
    def _build_samples(self) -> List[Dict]:
        """构建有效的训练样本列表"""
        samples = []
        
        # 按台风ID分组
        grouped = self.df.groupby('typhoon_id')
        
        for typhoon_id, group in grouped:
            group = group.sort_values('time').reset_index(drop=True)
            
            # 需要至少sequence_length个时间点
            if len(group) < self.sequence_length:
                continue
            
            # 为每个可能的终点创建样本
            for i in range(self.sequence_length, len(group)):
                # 获取序列
                seq_data = group.iloc[i-self.sequence_length:i+1]
                
                # 检查当前时间点是否有对应的NC文件
                current_row = seq_data.iloc[-1]
                year = int(current_row['year'])
                time_key = f"{year}_{int(current_row['time']):06d}"
                
                if time_key in self.time_to_file:
                    samples.append({
                        'typhoon_id': typhoon_id,
                        'typhoon_name': current_row['typhoon_name'],
                        'nc_file': self.time_to_file[time_key],
                        'sequence': seq_data[['lat', 'lon', 'wind']].values,
                        'year': year,
                        'time': int(current_row['time'])
                    })
        
        return samples
    
    def _load_nc_data(self, nc_file: str) -> np.ndarray:
        """加载NC文件并转换为统一的图像张量"""
        try:
            ds = xr.open_dataset(nc_file)
            
            # 1. 处理ERA5数据 (需要将多层数据展开为通道)
            era5_vars = ['z', 'r', 'q', 't', 'u', 'v', 'vo']  # 4层的变量
            era5_single_vars = ['u10m', 'v10m', 't2m', 'tcwv', 'sp', 'msl']  # 单层变量
            
            era5_channels = []
            
            # 处理多层变量 (4层 x 7个变量 = 28个通道)
            for var in era5_vars:
                data = ds[var].values  # shape: (4, 45, 49)
                for level in range(data.shape[0]):
                    era5_channels.append(data[level])
            
            # 处理单层变量 (6个通道)
            for var in era5_single_vars:
                era5_channels.append(ds[var].values)  # shape: (45, 49)
            
            # Stack ERA5 channels: (34, 45, 49)
            era5_data = np.stack(era5_channels, axis=0)
            
            # 2. 处理Himawari数据
            hima_vars = ['himawari_tbb_13', 'himawari_albedo_03', 
                         'himawari_SAZ', 'himawari_SOZ']
            hima_channels = []
            
            for var in hima_vars:
                hima_channels.append(ds[var].values)  # shape: (221, 241)
            
            # Stack Himawari channels: (4, 221, 241)
            hima_data = np.stack(hima_channels, axis=0)
            
            # 3. 将所有数据统一resize到固定尺寸（使用OpenCV更快且在CPU上优化）
            target_h, target_w = 64, 64
            
            import cv2
            
            # 使用OpenCV resize（比torch和scipy都快）
            era5_resized = np.zeros((era5_data.shape[0], target_h, target_w), dtype=np.float32)
            for i in range(era5_data.shape[0]):
                era5_resized[i] = cv2.resize(era5_data[i], (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            
            hima_resized = np.zeros((hima_data.shape[0], target_h, target_w), dtype=np.float32)
            for i in range(hima_data.shape[0]):
                hima_resized[i] = cv2.resize(hima_data[i], (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            
            # 4. 合并所有通道: (34+4=38, 64, 64)
            combined_data = np.concatenate([era5_resized, hima_resized], axis=0)
            
            # 5. 标准化
            combined_data = self._normalize(combined_data)
            
            ds.close()
            return combined_data.astype(np.float32)
            
        except Exception as e:
            print(f"Error loading {nc_file}: {e}")
            # 返回零数据作为后备 (使用统一的尺寸)
            return np.zeros((38, 64, 64), dtype=np.float32)
    
    def _normalize(self, data: np.ndarray) -> np.ndarray:
        """通道级标准化"""
        normalized = np.zeros_like(data)
        for i in range(data.shape[0]):
            channel = data[i]
            mean = np.nanmean(channel)
            std = np.nanstd(channel)
            if std > 0:
                normalized[i] = (channel - mean) / std
            else:
                normalized[i] = channel - mean
        return normalized
    
    def _augment_image(self, image: np.ndarray) -> np.ndarray:
        """图像数据增强"""
        if not self.augmentation:
            return image
        
        # 随机水平翻转
        if cfg.RANDOM_FLIP and np.random.rand() > 0.5:
            image = np.flip(image, axis=2).copy()
        
        # 随机垂直翻转
        if cfg.RANDOM_FLIP and np.random.rand() > 0.5:
            image = np.flip(image, axis=1).copy()
        
        # 添加噪声
        if cfg.NOISE_LEVEL > 0:
            noise = np.random.randn(*image.shape) * cfg.NOISE_LEVEL
            image = image + noise
        
        return image
    
    def _augment_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """路径序列数据增强"""
        if not self.augmentation:
            return sequence
        
        # 添加微小扰动
        noise = np.random.randn(*sequence.shape) * 0.01
        sequence = sequence + noise
        
        return sequence.astype(np.float32)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Returns:
            image: 融合图像数据, shape (C, H, W)
            sequence: 路径序列数据, shape (seq_len, features)
            metadata: 元数据字典
        """
        sample = self.samples[idx]
        
        # 加载图像数据
        image = self._load_nc_data(sample['nc_file'])
        image = self._augment_image(image)
        
        # 加载路径序列数据
        sequence = sample['sequence'].astype(np.float32)
        sequence = self._augment_sequence(sequence)
        
        # 转换为tensor (确保是float32)
        image_tensor = torch.from_numpy(image).float()
        sequence_tensor = torch.from_numpy(sequence).float()
        
        # 元数据
        metadata = {
            'typhoon_id': sample['typhoon_id'],
            'typhoon_name': sample['typhoon_name'],
            'year': sample['year'],
            'time': sample['time'],
            'nc_file': sample['nc_file']
        }
        
        return image_tensor, sequence_tensor, metadata


def custom_collate_fn(batch):
    """自定义collate函数，正确处理metadata"""
    images = []
    sequences = []
    metadata_list = []
    
    for image, sequence, metadata in batch:
        images.append(image)
        sequences.append(sequence)
        metadata_list.append(metadata)
    
    # Stack tensors
    images = torch.stack(images, dim=0)
    sequences = torch.stack(sequences, dim=0)
    
    return images, sequences, metadata_list


def create_dataloaders(train_years: List[int], test_years: List[int], 
                       batch_size: int = None, num_workers: int = None):
    """创建训练和测试数据加载器"""
    
    if batch_size is None:
        batch_size = cfg.BATCH_SIZE
    if num_workers is None:
        num_workers = cfg.NUM_WORKERS
    
    # 创建数据集
    train_dataset = TyphoonDataset(
        years=train_years,
        sequence_length=cfg.SEQUENCE_LENGTH,
        augmentation=cfg.USE_AUGMENTATION
    )
    
    test_dataset = TyphoonDataset(
        years=test_years,
        sequence_length=cfg.SEQUENCE_LENGTH,
        augmentation=False
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=cfg.PIN_MEMORY,
        drop_last=True,  # 对比学习需要完整的batch
        collate_fn=custom_collate_fn,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=cfg.PREFETCH_FACTOR if num_workers > 0 else None
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=cfg.PIN_MEMORY,
        drop_last=False,
        collate_fn=custom_collate_fn,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=cfg.PREFETCH_FACTOR if num_workers > 0 else None
    )
    
    return train_loader, test_loader


if __name__ == "__main__":
    # 测试数据加载
    print("Testing dataset...")
    dataset = TyphoonDataset(years=[2018], sequence_length=8)
    
    if len(dataset) > 0:
        image, sequence, metadata = dataset[0]
        print(f"\nSample 0:")
        print(f"  Image shape: {image.shape}")
        print(f"  Sequence shape: {sequence.shape}")
        print(f"  Metadata: {metadata}")
        
        # 测试DataLoader
        print("\nTesting DataLoader...")
        loader = DataLoader(dataset, batch_size=4, num_workers=0)
        images, sequences, metadatas = next(iter(loader))
        print(f"  Batch images shape: {images.shape}")
        print(f"  Batch sequences shape: {sequences.shape}")
    else:
        print("No samples found!")

