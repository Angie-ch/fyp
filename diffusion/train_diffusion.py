"""
Diffusion模型训练脚本
功能：
- 加载序列数据
- 训练条件DDPM
- EMA权重
- 保存最佳模型
- TensorBoard可视化
"""

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
import time
import copy

from models.diffusion_predictor import DiffusionPredictor
from utils.data_utils import (
    load_yaml_config, load_pickle, save_pickle,
    TyphoonDataset, create_dataloader,
    split_dataset, set_seed
)
from utils.metrics import calculate_metrics, print_metrics
from utils.visualization import plot_training_history


class EMA:
    """指数移动平均"""
    
    def __init__(self, model, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # 初始化shadow参数
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """更新EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        """应用EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        """恢复原始参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


class DiffusionTrainer:
    """Diffusion训练器"""
    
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
    
    def build_model(self) -> DiffusionPredictor:
        """构建模型"""
        model = DiffusionPredictor(
            output_dim=self.config['model']['output_dim'],
            condition_dim=self.config['model']['condition_dim'],
            hidden_dim=self.config['model']['hidden_dim'],
            num_layers=self.config['model']['num_layers'],
            time_embed_dim=self.config['model']['time_embed_dim'],
            dropout=self.config['model']['dropout'],
            num_timesteps=self.config['diffusion']['num_timesteps'],
            beta_schedule=self.config['diffusion']['beta_schedule'],
            beta_start=self.config['diffusion']['beta_start'],
            beta_end=self.config['diffusion']['beta_end']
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
        train_dataset = TyphoonDataset(train_seqs, normalize=True)
        val_dataset = TyphoonDataset(val_seqs, normalize=True)
        test_dataset = TyphoonDataset(test_seqs, normalize=True)
        
        # 保存标准化参数
        self.normalization_params = {
            'target_mean': train_dataset.target_mean,
            'target_std': train_dataset.target_std
        }
        
        # 创建DataLoader (Windows下num_workers=0)
        train_loader = create_dataloader(
            train_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=True,
            num_workers=0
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
    
    def train_epoch(self, model, train_loader, optimizer, ema, epoch):
        """训练一个epoch"""
        model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, (condition, target) in enumerate(pbar):
            condition = condition.to(self.device)
            target = target.to(self.device)
            
            optimizer.zero_grad()
            
            # 混合精度训练
            if self.use_amp:
                with autocast():
                    loss = model(target, condition)
                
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
                loss = model(target, condition)
                loss.backward()
                
                # 梯度裁剪
                if self.config['training']['grad_clip'] > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), self.config['training']['grad_clip']
                    )
                
                optimizer.step()
            
            # 更新EMA
            ema.update()
            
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
    def validate(self, model, val_loader):
        """验证"""
        model.eval()
        total_loss = 0
        num_batches = 0
        
        all_samples = []
        all_targets = []
        
        for condition, target in tqdm(val_loader, desc="Validating"):
            condition = condition.to(self.device)
            target = target.to(self.device)
            
            # 计算损失
            loss = model(target, condition)
            total_loss += loss.item()
            num_batches += 1
            
            # 生成样本（用于评估）
            samples = model.sample(
                condition,
                num_samples=self.config['sampling']['num_samples'],
                method=self.config['sampling']['method']
            )
            
            all_samples.append(samples.cpu().numpy())
            all_targets.append(target.cpu().numpy())
        
        avg_loss = total_loss / num_batches
        
        # 计算详细指标
        samples = np.concatenate(all_samples, axis=1)  # (num_samples, N, D)
        targets = np.concatenate(all_targets, axis=0)  # (N, D)
        
        # Reshape为 (num_samples, N, 24, 3)
        samples = samples.reshape(samples.shape[0], samples.shape[1], 24, 3)
        targets = targets.reshape(targets.shape[0], 24, 3)
        
        # 反标准化函数
        def denormalize(x):
            return x * self.normalization_params['target_std'] + self.normalization_params['target_mean']
        
        metrics = calculate_metrics(samples, targets, denormalize_fn=denormalize)
        
        return avg_loss, metrics
    
    def train(self):
        """完整训练流程"""
        print("=" * 60)
        print("开始训练Diffusion模型")
        print("=" * 60)
        
        # 加载数据
        train_loader, val_loader, test_loader = self.load_data()
        
        # 构建模型
        model = self.build_model()
        
        # EMA
        ema = EMA(model, decay=self.config['training']['ema_decay'])
        
        # 优化器
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay']
        )
        
        # 学习率调度器
        if self.config['training']['lr_scheduler']['type'] == 'CosineAnnealingLR':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.config['training']['lr_scheduler']['T_max'],
                eta_min=self.config['training']['lr_scheduler']['eta_min']
            )
        else:
            scheduler = None
        
        # 训练循环
        num_epochs = self.config['training']['epochs']
        early_stopping_patience = self.config['training']['early_stopping_patience']
        
        start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            # 训练
            train_loss = self.train_epoch(model, train_loader, optimizer, ema, epoch)
            
            # 使用EMA权重进行验证
            ema.apply_shadow()
            val_loss, val_metrics = self.validate(model, val_loader)
            ema.restore()
            
            # 记录
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            # TensorBoard
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Val', val_loss, epoch)
            self.writer.add_scalar('Metrics/TrackError', val_metrics['track_error_mean'], epoch)
            self.writer.add_scalar('Metrics/WindMAE', val_metrics['wind_mae'], epoch)
            self.writer.add_scalar('Metrics/CRPS', val_metrics.get('crps', 0), epoch)
            self.writer.add_scalar('LearningRate', optimizer.param_groups[0]['lr'], epoch)
            
            # 打印
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.6f}")
            print(f"  Val Loss: {val_loss:.6f}")
            print(f"  Track Error: {val_metrics['track_error_mean']:.2f} km")
            print(f"  Wind MAE: {val_metrics['wind_mae']:.2f} m/s")
            print(f"  CRPS: {val_metrics.get('crps', 0):.4f}")
            print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            # 学习率调度
            if scheduler is not None:
                scheduler.step()
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                
                # 保存EMA权重
                ema.apply_shadow()
                
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'ema_shadow': ema.shadow,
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
                
                ema.restore()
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
        best_checkpoint = torch.load(self.checkpoint_dir / 'best_model.pth', weights_only=False)
        model.load_state_dict(best_checkpoint['model_state_dict'])
        
        test_loss, test_metrics = self.validate(model, test_loader)
        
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
    parser = argparse.ArgumentParser(description='训练Diffusion预测模型')
    parser.add_argument('--config', type=str, default='configs/diffusion_config.yaml',
                       help='配置文件路径')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')
    args = parser.parse_args()
    
    # 加载配置
    config = load_yaml_config(args.config)
    
    # 设置随机种子
    set_seed(config['seed'])
    
    # 训练
    trainer = DiffusionTrainer(config)
    model, metrics = trainer.train()
    
    print("\n训练完成！")
    print("可以使用inference.py进行预测")


if __name__ == '__main__':
    main()

