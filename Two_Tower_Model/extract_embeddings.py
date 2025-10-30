"""
提取所有样本的embedding并保存为.npy文件
"""
import os
import torch
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime

from config import cfg
from dataset import TyphoonDataset
from torch.utils.data import DataLoader
from models import build_model


class EmbeddingExtractor:
    """Embedding提取器"""
    
    def __init__(self, model_path: str, device: torch.device):
        """
        Args:
            model_path: 模型权重路径
            device: 设备
        """
        self.device = device
        
        # 加载模型
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=device)
        
        # 构建模型
        self.model = build_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(device)
        self.model.eval()
        
        print(f"Model loaded successfully!")
        print(f"  Best accuracy: {checkpoint.get('best_accuracy', 'N/A')}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    
    @torch.no_grad()
    def extract_embeddings(self, data_loader, desc: str = "Extracting"):
        """
        提取embedding
        
        Args:
            data_loader: 数据加载器
            desc: 进度条描述
        
        Returns:
            image_embeddings: 图像embedding数组, shape (N, D)
            path_embeddings: 路径embedding数组, shape (N, D)
            metadata_list: 元数据列表
        """
        image_embeddings_list = []
        path_embeddings_list = []
        metadata_list = []
        
        pbar = tqdm(data_loader, desc=desc)
        
        for images, sequences, metadata_batch in pbar:
            # 移动到设备
            images = images.to(self.device)
            sequences = sequences.to(self.device)
            
            # 提取embedding
            image_emb, path_emb = self.model(images, sequences)
            
            # 转换为CPU numpy
            image_embeddings_list.append(image_emb.cpu().numpy())
            path_embeddings_list.append(path_emb.cpu().numpy())
            metadata_list.extend(metadata_batch)
        
        # 拼接所有batch
        image_embeddings = np.concatenate(image_embeddings_list, axis=0)
        path_embeddings = np.concatenate(path_embeddings_list, axis=0)
        
        return image_embeddings, path_embeddings, metadata_list
    
    def save_embeddings(self, embeddings, metadata, save_path: str, prefix: str):
        """
        保存embedding和元数据
        
        Args:
            embeddings: embedding数组, shape (N, D)
            metadata: 元数据列表
            save_path: 保存目录
            prefix: 文件名前缀
        """
        os.makedirs(save_path, exist_ok=True)
        
        # 保存embedding
        embedding_path = os.path.join(save_path, f"{prefix}_embeddings.npy")
        np.save(embedding_path, embeddings)
        print(f"  Saved embeddings to {embedding_path}")
        print(f"    Shape: {embeddings.shape}")
        
        # 保存元数据
        metadata_path = os.path.join(save_path, f"{prefix}_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"  Saved metadata to {metadata_path}")
    
    def extract_and_save_all(self, years: list, save_dir: str, batch_size: int = 32):
        """
        提取并保存所有年份的embedding
        
        Args:
            years: 年份列表
            save_dir: 保存目录
            batch_size: batch size
        """
        print(f"\nExtracting embeddings for years: {years}")
        
        # 创建数据集
        dataset = TyphoonDataset(
            years=years,
            sequence_length=cfg.SEQUENCE_LENGTH,
            augmentation=False  # 提取embedding时不使用数据增强
        )
        
        # 创建数据加载器
        data_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY
        )
        
        # 提取embedding
        image_embeddings, path_embeddings, metadata_list = self.extract_embeddings(
            data_loader, 
            desc=f"Extracting embeddings ({years})"
        )
        
        # 保存
        year_str = "_".join(map(str, years))
        self.save_embeddings(image_embeddings, metadata_list, save_dir, f"image_{year_str}")
        self.save_embeddings(path_embeddings, metadata_list, save_dir, f"path_{year_str}")
        
        return image_embeddings, path_embeddings, metadata_list


def main():
    """主函数"""
    print("="*80)
    print("Embedding Extraction")
    print("="*80)
    
    # 设置设备
    device = cfg.DEVICE
    print(f"\nDevice: {device}")
    
    # 模型路径 - 使用最佳模型
    model_path = os.path.join(cfg.CHECKPOINT_DIR, 'best_model.pth')
    
    if not os.path.exists(model_path):
        print(f"\nError: Model not found at {model_path}")
        print("Available checkpoints:")
        if os.path.exists(cfg.CHECKPOINT_DIR):
            checkpoints = [f for f in os.listdir(cfg.CHECKPOINT_DIR) if f.endswith('.pth')]
            for ckpt in checkpoints:
                print(f"  - {ckpt}")
            
            if checkpoints:
                # 使用最新的检查点
                model_path = os.path.join(cfg.CHECKPOINT_DIR, checkpoints[-1])
                print(f"\nUsing checkpoint: {model_path}")
            else:
                print("\nNo checkpoints found. Please train the model first.")
                return
        else:
            print(f"\nCheckpoint directory not found: {cfg.CHECKPOINT_DIR}")
            return
    
    # 创建提取器
    extractor = EmbeddingExtractor(model_path, device)
    
    # 输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(cfg.OUTPUT_DIR, f"embeddings_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    
    # 提取训练集embedding
    print("\n" + "-"*80)
    print("Extracting TRAIN set embeddings...")
    print("-"*80)
    train_image_emb, train_path_emb, train_metadata = extractor.extract_and_save_all(
        years=cfg.TRAIN_YEARS,
        save_dir=save_dir,
        batch_size=32
    )
    
    # 提取测试集embedding
    print("\n" + "-"*80)
    print("Extracting TEST set embeddings...")
    print("-"*80)
    test_image_emb, test_path_emb, test_metadata = extractor.extract_and_save_all(
        years=cfg.TEST_YEARS,
        save_dir=save_dir,
        batch_size=32
    )
    
    # 保存所有embedding (合并训练集和测试集)
    print("\n" + "-"*80)
    print("Saving combined embeddings...")
    print("-"*80)
    
    all_image_emb = np.concatenate([train_image_emb, test_image_emb], axis=0)
    all_path_emb = np.concatenate([train_path_emb, test_path_emb], axis=0)
    all_metadata = train_metadata + test_metadata
    
    extractor.save_embeddings(all_image_emb, all_metadata, save_dir, "image_all")
    extractor.save_embeddings(all_path_emb, all_metadata, save_dir, "path_all")
    
    # 保存统计信息
    stats = {
        'total_samples': len(all_metadata),
        'train_samples': len(train_metadata),
        'test_samples': len(test_metadata),
        'embedding_dim': all_image_emb.shape[1],
        'train_years': cfg.TRAIN_YEARS,
        'test_years': cfg.TEST_YEARS,
        'extraction_time': timestamp,
        'model_path': model_path
    }
    
    stats_path = os.path.join(save_dir, 'stats.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n" + "="*80)
    print("Extraction completed!")
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Train samples: {stats['train_samples']}")
    print(f"  Test samples: {stats['test_samples']}")
    print(f"  Embedding dimension: {stats['embedding_dim']}")
    print(f"  Saved to: {save_dir}")
    print("="*80)


if __name__ == "__main__":
    main()

