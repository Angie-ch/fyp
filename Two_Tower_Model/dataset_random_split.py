"""
使用随机划分的预加载数据集
"""
import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, List
from tqdm import tqdm
from config import cfg


class RandomSplitDataset(Dataset):
    """使用随机划分的数据集"""
    
    def __init__(self, split: str = 'train', split_file: str = './data_cache/random_split.json'):
        """
        Args:
            split: 'train' or 'test'
            split_file: 划分文件路径
        """
        assert split in ['train', 'test'], "split must be 'train' or 'test'"
        
        print(f"Loading {split} data with random split...")
        
        # 加载划分信息
        with open(split_file, 'r') as f:
            split_info = json.load(f)
        
        file_list = split_info[split]
        
        # 预加载所有数据到内存
        self.images = []
        self.sequences = []
        self.metadata = []
        
        print(f"  Loading {len(file_list)} samples into memory...")
        for file_path in tqdm(file_list, desc=f"Loading {split}", leave=False):
            data = np.load(file_path)
            
            # 直接加载为tensor
            image = torch.from_numpy(data['image']).float()
            sequence = torch.from_numpy(data['sequence']).float()
            
            self.images.append(image)
            self.sequences.append(sequence)
            self.metadata.append({
                'typhoon_id': str(data['typhoon_id']),
                'typhoon_name': str(data['typhoon_name']),
                'year': int(data['year']),
                'time': int(data['time'])
            })
        
        print(f"Loaded {len(self.images)} {split} samples into memory")
        
        # 估算内存使用
        if len(self.images) > 0:
            memory_mb = (len(self.images) * self.images[0].element_size() * self.images[0].nelement() + 
                         len(self.sequences) * self.sequences[0].element_size() * self.sequences[0].nelement()) / 1024 / 1024
            print(f"Estimated memory usage: {memory_mb:.2f} MB")
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        return self.images[idx], self.sequences[idx], self.metadata[idx]


def custom_collate_fn(batch):
    """自定义collate函数"""
    images = []
    sequences = []
    metadata_list = []
    
    for image, sequence, metadata in batch:
        images.append(image)
        sequences.append(sequence)
        metadata_list.append(metadata)
    
    images = torch.stack(images, dim=0)
    sequences = torch.stack(sequences, dim=0)
    
    return images, sequences, metadata_list


def create_random_split_dataloaders(batch_size: int = None):
    """创建随机划分的数据加载器"""
    
    if batch_size is None:
        batch_size = cfg.BATCH_SIZE
    
    # 创建数据集
    train_dataset = RandomSplitDataset(split='train')
    test_dataset = RandomSplitDataset(split='test')
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=True,
        collate_fn=custom_collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
        collate_fn=custom_collate_fn
    )
    
    return train_loader, test_loader


if __name__ == "__main__":
    print("Testing random split dataset...")
    
    train_loader, test_loader = create_random_split_dataloaders(batch_size=32)
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    images, sequences, metadatas = next(iter(train_loader))
    print(f"\nBatch shapes:")
    print(f"  Images: {images.shape}")
    print(f"  Sequences: {sequences.shape}")
    print("  [OK] Random split dataset works!")

