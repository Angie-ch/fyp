"""
LSTM模型训练脚本
功能：
- 加载序列数据
- 训练Encoder-Decoder LSTM
- 验证和早停
- 保存最佳模型
- TensorBoard可视化
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
import time

from models.lstm_predictor import LSTMPredictor
from utils.data_utils import (
    load_yaml_config, load_pickle, save_pickle,
    EmbeddingSequenceDataset, create_dataloader,
    split_dataset, set_seed
)
from utils.metrics import calculate_metrics, print_metrics
from utils.visualization import plot_training_history


class LSTMTrainer:
    """LSTM训练器"""
    
    def __init__(self, config: dict):
        """
        Args:
            config: 配置字典
        """
        self.config = config
        
        # 设置设备
        self.device = config['device']
        if self.device == 'cuda' and not torch.cuda.is_available():
            self.device = 'cpu'
            print("CUDA不可用，使用CPU")
        
        # 创建目录
        self.checkpoint_dir = Path(config['paths']['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_dir = Path(config['paths']['log_dir'])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        
        # 混合精度
        self.use_amp = config['mixed_precision']
        self.scaler = GradScaler() if self.use_amp else None
        
        # 训练历史
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
    def build_model(self) -> LSTMPredictor:
        """构建模型"""
        model = LSTMPredictor(
            input_dim=self.config['model']['input_dim'],
            hidden_dim=self.config['model']['hidden_dim'],
            num_layers=self.config['model']['num_layers'],
            output_dim=self.config['model']['output_dim'],
            dropout=self.config['model']['dropout'],
            use_attention=self.config['model']['use_attention']
        )
        
        model.to(self.device)
        
        # 统计参数
        num_params = sum(p.numel() for p in model.parameters())
        print(f"模型参数数量: {num_params:,}")
        
        return model
    
    def load_data(self):
        """加载数据"""
        # 加载序列
        sequences_path = self.config['paths']['sequences']
        print(f"加载序列数据: {sequences_path}")
        
        sequences = load_pickle(sequences_path)
        print(f"总序列数: {len(sequences)}")
        
        # 划分数据集
        train_seqs, val_seqs, test_seqs = split_dataset(
            sequences,
            train_ratio=self.config['data']['train_ratio'],
            val_ratio=self.config['data']['val_ratio']
        )
        
        print(f"训练集: {len(train_seqs)}")
        print(f"验证集: {len(val_seqs)}")
        print(f"测试集: {len(test_seqs)}")
        
        # 创建Dataset
        train_dataset = EmbeddingSequenceDataset(
            train_seqs,
            seq_len=self.config['data']['sequence_length'],
            pred_len=self.config['data']['prediction_length'],
            normalize=True
        )
        
        val_dataset = EmbeddingSequenceDataset(
            val_seqs,
            seq_len=self.config['data']['sequence_length'],
            pred_len=self.config['data']['prediction_length'],
            normalize=True
        )
        
        test_dataset = EmbeddingSequenceDataset(
            test_seqs,
            seq_len=self.config['data']['sequence_length'],
            pred_len=self.config['data']['prediction_length'],
            normalize=True
        )
        
        # 保存标准化参数
        self.normalization_params = {
            'path_mean': train_dataset.path_mean,
            'path_std': train_dataset.path_std
        }
        
        # 创建DataLoader (Windows下num_workers=0避免multiprocessing问题)
        train_loader = create_dataloader(
            train_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=True,
            num_workers=0  # Windows兼容性
        )
        
        val_loader = create_dataloader(
            val_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=False,
            num_workers=0
        )
        
        test_loader = create_dataloader(
            test_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=False,
            num_workers=0
        )
        
        return train_loader, val_loader, test_loader
    
    def train_epoch(self, model, train_loader, optimizer, criterion, epoch):
        """训练一个epoch"""
        model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, (input_emb, target_path) in enumerate(pbar):
            input_emb = input_emb.to(self.device)
            target_path = target_path.to(self.device)
            
            optimizer.zero_grad()
            
            # 混合精度训练
            if self.use_amp:
                with autocast():
                    predictions = model(input_emb, target_path, teacher_forcing_ratio=0.5)
                    loss = criterion(predictions, target_path)
                
                self.scaler.scale(loss).backward()
                
                # 梯度裁剪
                if self.config['training']['grad_clip'] > 0:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), self.config['training']['grad_clip']
                    )
                
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                predictions = model(input_emb, target_path, teacher_forcing_ratio=0.5)
                loss = criterion(predictions, target_path)
                
                loss.backward()
                
                # 梯度裁剪
                if self.config['training']['grad_clip'] > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), self.config['training']['grad_clip']
                    )
                
                optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # 更新进度条
            pbar.set_postfix({'loss': loss.item()})
            
            # TensorBoard
            global_step = (epoch - 1) * len(train_loader) + batch_idx
            self.writer.add_scalar('Train/BatchLoss', loss.item(), global_step)
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    @torch.no_grad()
    def validate(self, model, val_loader, criterion):
        """验证"""
        model.eval()
        total_loss = 0
        num_batches = 0
        
        all_predictions = []
        all_targets = []
        
        for input_emb, target_path in tqdm(val_loader, desc="Validating"):
            input_emb = input_emb.to(self.device)
            target_path = target_path.to(self.device)
            
            predictions = model.predict(input_emb, pred_len=target_path.size(1))
            loss = criterion(predictions, target_path)
            
            total_loss += loss.item()
            num_batches += 1
            
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(target_path.cpu().numpy())
        
        avg_loss = total_loss / num_batches
        
        # 计算详细指标
        predictions = np.concatenate(all_predictions, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        
        # 反标准化函数
        def denormalize(x):
            return x * self.normalization_params['path_std'] + self.normalization_params['path_mean']
        
        metrics = calculate_metrics(predictions, targets, denormalize_fn=denormalize)
        
        return avg_loss, metrics
    
    def train(self):
        """完整训练流程"""
        print("=" * 60)
        print("开始训练LSTM模型")
        print("=" * 60)
        
        # 加载数据
        train_loader, val_loader, test_loader = self.load_data()
        
        # 构建模型
        model = self.build_model()
        
        # 优化器
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay']
        )
        
        # 学习率调度器
        if self.config['training']['lr_scheduler']['type'] == 'ReduceLROnPlateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=self.config['training']['lr_scheduler']['factor'],
                patience=self.config['training']['lr_scheduler']['patience'],
                min_lr=self.config['training']['lr_scheduler']['min_lr']
            )
        else:
            scheduler = None
        
        # 损失函数
        criterion = nn.MSELoss()
        
        # 训练循环
        num_epochs = self.config['training']['epochs']
        early_stopping_patience = self.config['training']['early_stopping_patience']
        
        start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            # 训练
            train_loss = self.train_epoch(model, train_loader, optimizer, criterion, epoch)
            
            # 验证
            val_loss, val_metrics = self.validate(model, val_loader, criterion)
            
            # 记录
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            # TensorBoard
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Val', val_loss, epoch)
            self.writer.add_scalar('Metrics/TrackError', val_metrics['track_error_mean'], epoch)
            self.writer.add_scalar('Metrics/WindMAE', val_metrics['wind_mae'], epoch)
            self.writer.add_scalar('LearningRate', optimizer.param_groups[0]['lr'], epoch)
            
            # 打印
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.6f}")
            print(f"  Val Loss: {val_loss:.6f}")
            print(f"  Track Error: {val_metrics['track_error_mean']:.2f} km")
            print(f"  Wind MAE: {val_metrics['wind_mae']:.2f} m/s")
            print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            # 学习率调度
            if scheduler is not None:
                scheduler.step(val_loss)
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'val_metrics': val_metrics,
                    'config': self.config,
                    'normalization_params': self.normalization_params
                }
                
                checkpoint_path = self.checkpoint_dir / 'best_model.pth'
                torch.save(checkpoint, checkpoint_path)
                print(f"  ✓ 保存最佳模型: {checkpoint_path}")
            else:
                self.patience_counter += 1
            
            # 早停
            if self.patience_counter >= early_stopping_patience:
                print(f"\n早停！在epoch {epoch}停止训练")
                break
        
        # 训练完成
        total_time = time.time() - start_time
        print(f"\n训练完成！总时间: {total_time/60:.2f} 分钟")
        
        # 测试集评估
        print("\n" + "=" * 60)
        print("测试集评估")
        print("=" * 60)
        
        # 加载最佳模型
        best_checkpoint = torch.load(self.checkpoint_dir / 'best_model.pth')
        model.load_state_dict(best_checkpoint['model_state_dict'])
        
        test_loss, test_metrics = self.validate(model, test_loader, criterion)
        
        print(f"测试集Loss: {test_loss:.6f}")
        print_metrics(test_metrics, prefix="测试集")
        
        # 保存训练历史
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'test_metrics': test_metrics,
            'best_val_loss': self.best_val_loss
        }
        save_pickle(history, self.checkpoint_dir / 'training_history.pkl')
        
        # 绘制训练曲线
        plot_training_history(
            self.train_losses, self.val_losses,
            save_path=str(self.checkpoint_dir / 'training_history.png')
        )
        
        self.writer.close()
        
        return model, test_metrics


def main():
    parser = argparse.ArgumentParser(description='训练LSTM预测模型')
    parser.add_argument('--config', type=str, default='configs/lstm_config.yaml',
                       help='配置文件路径')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')
    args = parser.parse_args()
    
    # 加载配置
    config = load_yaml_config(args.config)
    
    # 设置随机种子
    set_seed(config['seed'])
    
    # 训练
    trainer = LSTMTrainer(config)
    model, metrics = trainer.train()
    
    print("\n训练完成！")
    print("可以使用inference.py进行预测")


if __name__ == '__main__':
    main()

