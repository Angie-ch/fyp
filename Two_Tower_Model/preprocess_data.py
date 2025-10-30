"""
数据预处理脚本 - 将所有NC文件预处理并缓存
"""
import os
import numpy as np
from tqdm import tqdm
import torch
from config import cfg
from dataset import TyphoonDataset


def preprocess_and_cache():
    """预处理所有数据并保存到缓存"""
    
    cache_dir = "./data_cache"
    os.makedirs(cache_dir, exist_ok=True)
    
    print("="*80)
    print("Preprocessing Data for Fast Training")
    print("="*80)
    
    all_years = cfg.TRAIN_YEARS + cfg.TEST_YEARS
    
    for year in all_years:
        print(f"\nProcessing year {year}...")
        year_cache_dir = os.path.join(cache_dir, f"year_{year}")
        os.makedirs(year_cache_dir, exist_ok=True)
        
        # 创建数据集
        dataset = TyphoonDataset(
            years=[year],
            sequence_length=cfg.SEQUENCE_LENGTH,
            augmentation=False  # 预处理时不增强
        )
        
        print(f"  Total samples: {len(dataset)}")
        
        # 处理每个样本
        for idx in tqdm(range(len(dataset)), desc=f"Year {year}"):
            cache_file = os.path.join(year_cache_dir, f"sample_{idx}.npz")
            
            # 如果已存在则跳过
            if os.path.exists(cache_file):
                continue
            
            try:
                image, sequence, metadata = dataset[idx]
                
                # 保存为压缩的numpy文件
                np.savez_compressed(
                    cache_file,
                    image=image.numpy(),
                    sequence=sequence.numpy(),
                    typhoon_id=metadata['typhoon_id'],
                    typhoon_name=metadata['typhoon_name'],
                    year=metadata['year'],
                    time=metadata['time']
                )
            except Exception as e:
                print(f"  Error processing sample {idx}: {e}")
                continue
        
        print(f"  Year {year} completed: {len(dataset)} samples cached")
    
    print("\n" + "="*80)
    print("Preprocessing completed!")
    print(f"Cache directory: {cache_dir}")
    print("="*80)


if __name__ == "__main__":
    preprocess_and_cache()

