"""
双塔模型训练脚本
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
from datetime import datetime
import json

from config import cfg
from dataset_random_split import create_random_split_dataloaders  # 使用随机划分
from models import build_model
from loss import CombinedLoss, compute_accuracy


class Trainer:
    """训练器"""
    
    def __init__(self, model: nn.Module, train_loader, test_loader, 
                 device: torch.device):
        """
        Args:
            model: 双塔模型
            train_loader: 训练数据加载器
            test_loader: 测试数据加载器
            device: 设备
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        
        # 损失函数 (添加Label Smoothing)
        self.criterion = CombinedLoss(
            temperature=cfg.TEMPERATURE,
            temporal_weight=cfg.TEMPORAL_WEIGHT,
            use_temporal=cfg.USE_TEMPORAL_SMOOTHING,
            label_smoothing=cfg.LABEL_SMOOTHING
        )
        
        # 优化器
        if cfg.OPTIMIZER.lower() == "adamw":
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=cfg.LEARNING_RATE,
                weight_decay=cfg.WEIGHT_DECAY
            )
        else:
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=cfg.LEARNING_RATE,
                weight_decay=cfg.WEIGHT_DECAY
            )
        
        # 学习率调度器
        if cfg.SCHEDULER.lower() == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=cfg.NUM_EPOCHS,
                eta_min=1e-6
            )
        elif cfg.SCHEDULER.lower() == "step":
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1
            )
        else:
            self.scheduler = None
        
        # Warmup
        self.warmup_epochs = cfg.WARMUP_EPOCHS
        self.warmup_lr_start = cfg.LEARNING_RATE / 10
        
        # TensorBoard
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = os.path.join(cfg.LOG_DIR, timestamp)
        self.writer = SummaryWriter(log_dir)
        
        # 创建检查点目录
        os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
        
        # 训练状态
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        self.best_accuracy = 0.0
        
        # 混合精度训练
        self.use_amp = cfg.USE_AMP
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        # 训练历史
        self.train_history = {
            'loss': [],
            'contrastive_loss': [],
            'temporal_loss': [],
            'accuracy_top1': [],
            'accuracy_top5': []
        }
        self.val_history = {
            'loss': [],
            'contrastive_loss': [],
            'temporal_loss': [],
            'accuracy_top1': [],
            'accuracy_top5': []
        }
        
        print(f"Trainer initialized")
        print(f"  Device: {device}")
        print(f"  Optimizer: {cfg.OPTIMIZER}")
        print(f"  Scheduler: {cfg.SCHEDULER}")
        print(f"  Learning rate: {cfg.LEARNING_RATE}")
        print(f"  Batch size: {cfg.BATCH_SIZE}")
        print(f"  Num epochs: {cfg.NUM_EPOCHS}")
    
    def warmup_lr(self, epoch: int):
        """学习率warmup"""
        if epoch < self.warmup_epochs:
            lr = self.warmup_lr_start + (cfg.LEARNING_RATE - self.warmup_lr_start) * (epoch / self.warmup_epochs)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            return lr
        return None
    
    def train_epoch(self, epoch: int):
        """训练一个epoch"""
        self.model.train()
        
        # Warmup学习率
        warmup_lr = self.warmup_lr(epoch)
        
        total_loss = 0.0
        total_contrastive_loss = 0.0
        total_temporal_loss = 0.0
        total_acc_top1 = 0.0
        total_acc_top5 = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{cfg.NUM_EPOCHS}")
        
        for batch_idx, (images, sequences, metadata) in enumerate(pbar):
            # 移动数据到设备
            images = images.to(self.device)
            sequences = sequences.to(self.device)
            
            # 提取时间信息用于时序平滑
            temporal_info = None
            if cfg.USE_TEMPORAL_SMOOTHING:
                temporal_info = torch.tensor([m['time'] for m in metadata], 
                                            device=self.device)
            
            # 前向传播（使用混合精度）
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    image_embeddings, path_embeddings = self.model(images, sequences)
                    loss_dict = self.criterion(image_embeddings, path_embeddings, temporal_info)
                    loss = loss_dict['loss']
                
                # 反向传播（混合精度）
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # 标准训练
                image_embeddings, path_embeddings = self.model(images, sequences)
                loss_dict = self.criterion(image_embeddings, path_embeddings, temporal_info)
                loss = loss_dict['loss']
                
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            
            # 计算准确率
            with torch.no_grad():
                acc_top1 = compute_accuracy(image_embeddings, path_embeddings, k=1)
                acc_top5 = compute_accuracy(image_embeddings, path_embeddings, k=5)
            
            # 累积指标
            total_loss += loss_dict['total_loss']
            total_contrastive_loss += loss_dict['contrastive_loss']
            if 'temporal_loss' in loss_dict:
                total_temporal_loss += loss_dict['temporal_loss']
            total_acc_top1 += acc_top1
            total_acc_top5 += acc_top5
            num_batches += 1
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f"{loss_dict['total_loss']:.4f}",
                'acc@1': f"{acc_top1:.3f}",
                'acc@5': f"{acc_top5:.3f}"
            })
            
            # 记录到TensorBoard
            if batch_idx % 10 == 0:
                self.writer.add_scalar('Train/Loss_Batch', loss_dict['total_loss'], self.global_step)
                self.writer.add_scalar('Train/Accuracy_Top1_Batch', acc_top1, self.global_step)
            
            self.global_step += 1
        
        # 计算平均指标
        avg_loss = total_loss / num_batches
        avg_contrastive_loss = total_contrastive_loss / num_batches
        avg_temporal_loss = total_temporal_loss / num_batches if num_batches > 0 else 0.0
        avg_acc_top1 = total_acc_top1 / num_batches
        avg_acc_top5 = total_acc_top5 / num_batches
        
        # 记录历史
        self.train_history['loss'].append(avg_loss)
        self.train_history['contrastive_loss'].append(avg_contrastive_loss)
        self.train_history['temporal_loss'].append(avg_temporal_loss)
        self.train_history['accuracy_top1'].append(avg_acc_top1)
        self.train_history['accuracy_top5'].append(avg_acc_top5)
        
        # 记录到TensorBoard
        self.writer.add_scalar('Train/Loss_Epoch', avg_loss, epoch)
        self.writer.add_scalar('Train/Contrastive_Loss', avg_contrastive_loss, epoch)
        if cfg.USE_TEMPORAL_SMOOTHING:
            self.writer.add_scalar('Train/Temporal_Loss', avg_temporal_loss, epoch)
        self.writer.add_scalar('Train/Accuracy_Top1', avg_acc_top1, epoch)
        self.writer.add_scalar('Train/Accuracy_Top5', avg_acc_top5, epoch)
        
        # 记录学习率
        current_lr = warmup_lr if warmup_lr is not None else self.optimizer.param_groups[0]['lr']
        self.writer.add_scalar('Train/Learning_Rate', current_lr, epoch)
        
        return avg_loss, avg_acc_top1
    
    @torch.no_grad()
    def validate(self, epoch: int):
        """验证"""
        self.model.eval()
        
        total_loss = 0.0
        total_contrastive_loss = 0.0
        total_temporal_loss = 0.0
        total_acc_top1 = 0.0
        total_acc_top5 = 0.0
        num_batches = 0
        
        pbar = tqdm(self.test_loader, desc="Validating")
        
        for images, sequences, metadata in pbar:
            # 移动数据到设备
            images = images.to(self.device)
            sequences = sequences.to(self.device)
            
            # 提取时间信息
            temporal_info = None
            if cfg.USE_TEMPORAL_SMOOTHING:
                temporal_info = torch.tensor([m['time'] for m in metadata], 
                                            device=self.device)
            
            # 前向传播
            image_embeddings, path_embeddings = self.model(images, sequences)
            
            # 计算损失
            loss_dict = self.criterion(image_embeddings, path_embeddings, temporal_info)
            
            # 计算准确率
            acc_top1 = compute_accuracy(image_embeddings, path_embeddings, k=1)
            acc_top5 = compute_accuracy(image_embeddings, path_embeddings, k=5)
            
            # 累积指标
            total_loss += loss_dict['total_loss']
            total_contrastive_loss += loss_dict['contrastive_loss']
            if 'temporal_loss' in loss_dict:
                total_temporal_loss += loss_dict['temporal_loss']
            total_acc_top1 += acc_top1
            total_acc_top5 += acc_top5
            num_batches += 1
            
            pbar.set_postfix({
                'loss': f"{loss_dict['total_loss']:.4f}",
                'acc@1': f"{acc_top1:.3f}"
            })
        
        # 计算平均指标
        avg_loss = total_loss / num_batches
        avg_contrastive_loss = total_contrastive_loss / num_batches
        avg_temporal_loss = total_temporal_loss / num_batches if num_batches > 0 else 0.0
        avg_acc_top1 = total_acc_top1 / num_batches
        avg_acc_top5 = total_acc_top5 / num_batches
        
        # 记录历史
        self.val_history['loss'].append(avg_loss)
        self.val_history['contrastive_loss'].append(avg_contrastive_loss)
        self.val_history['temporal_loss'].append(avg_temporal_loss)
        self.val_history['accuracy_top1'].append(avg_acc_top1)
        self.val_history['accuracy_top5'].append(avg_acc_top5)
        
        # 记录到TensorBoard
        self.writer.add_scalar('Val/Loss', avg_loss, epoch)
        self.writer.add_scalar('Val/Contrastive_Loss', avg_contrastive_loss, epoch)
        if cfg.USE_TEMPORAL_SMOOTHING:
            self.writer.add_scalar('Val/Temporal_Loss', avg_temporal_loss, epoch)
        self.writer.add_scalar('Val/Accuracy_Top1', avg_acc_top1, epoch)
        self.writer.add_scalar('Val/Accuracy_Top5', avg_acc_top5, epoch)
        
        return avg_loss, avg_acc_top1
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_loss': self.best_loss,
            'best_accuracy': self.best_accuracy,
            'train_history': self.train_history,
            'val_history': self.val_history,
            'config': {
                'embedding_dim': cfg.EMBEDDING_DIM,
                'image_tower_type': cfg.IMAGE_TOWER_TYPE,
                'path_tower_type': cfg.PATH_TOWER_TYPE,
                'batch_size': cfg.BATCH_SIZE,
                'learning_rate': cfg.LEARNING_RATE
            }
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # 保存最新的检查点
        latest_path = os.path.join(cfg.CHECKPOINT_DIR, 'latest_checkpoint.pth')
        torch.save(checkpoint, latest_path)
        
        # 保存最佳模型
        if is_best:
            best_path = os.path.join(cfg.CHECKPOINT_DIR, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"  Saved best model to {best_path}")
        
        # 定期保存
        if (epoch + 1) % cfg.SAVE_FREQUENCY == 0:
            epoch_path = os.path.join(cfg.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save(checkpoint, epoch_path)
    
    def train(self):
        """完整训练流程"""
        print("\n" + "="*80)
        print("Starting training...")
        print("="*80 + "\n")
        
        for epoch in range(cfg.NUM_EPOCHS):
            self.current_epoch = epoch
            
            # 训练
            train_loss, train_acc = self.train_epoch(epoch)
            
            # 验证
            val_loss, val_acc = self.validate(epoch)
            
            # 学习率调度
            if self.scheduler is not None and epoch >= self.warmup_epochs:
                self.scheduler.step()
            
            # 打印epoch总结
            print(f"\nEpoch {epoch+1}/{cfg.NUM_EPOCHS} Summary:")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc@1: {train_acc:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc@1: {val_acc:.4f}")
            
            # 检查是否是最佳模型
            is_best = False
            if val_acc > self.best_accuracy:
                self.best_accuracy = val_acc
                self.best_loss = val_loss
                is_best = True
                print(f"  New best model! Accuracy: {val_acc:.4f}")
            
            # 保存检查点
            self.save_checkpoint(epoch, is_best)
            
            print()
        
        # 保存训练历史
        history_path = os.path.join(cfg.OUTPUT_DIR, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump({
                'train': self.train_history,
                'val': self.val_history
            }, f, indent=2)
        
        print("\n" + "="*80)
        print("Training completed!")
        print(f"Best validation accuracy: {self.best_accuracy:.4f}")
        print(f"Best validation loss: {self.best_loss:.4f}")
        print("="*80 + "\n")
        
        self.writer.close()


def main():
    """主函数"""
    # 设置随机种子
    torch.manual_seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.RANDOM_SEED)
    
    print("="*80)
    print("Two-Tower Model for Typhoon Data Cross-Modal Alignment")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Fused data directory: {cfg.FUSED_DATA_DIR}")
    print(f"  CSV path: {cfg.CSV_PATH}")
    print(f"  Train years: {cfg.TRAIN_YEARS}")
    print(f"  Test years: {cfg.TEST_YEARS}")
    print(f"  Image tower: {cfg.IMAGE_TOWER_TYPE}")
    print(f"  Path tower: {cfg.PATH_TOWER_TYPE}")
    print(f"  Embedding dimension: {cfg.EMBEDDING_DIM}")
    print(f"  Batch size: {cfg.BATCH_SIZE}")
    print(f"  Device: {cfg.DEVICE}")
    print()
    
    # 创建数据加载器（使用随机划分）
    print("Creating random split data loaders (80/20 split)...")
    train_loader, test_loader = create_random_split_dataloaders(
        batch_size=cfg.BATCH_SIZE
    )
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    print()
    
    # 构建模型
    print("Building model...")
    print(f"  Using ImageNet pretrained: {cfg.USE_IMAGENET_PRETRAINED}")
    print(f"  Freeze backbone layers: {cfg.FREEZE_BACKBONE}")
    model = build_model(
        use_pretrained=cfg.USE_IMAGENET_PRETRAINED,
        freeze_backbone=cfg.FREEZE_BACKBONE
    )
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Frozen parameters: {frozen_params:,}")
    print()
    
    # 创建训练器
    trainer = Trainer(model, train_loader, test_loader, cfg.DEVICE)
    
    # 开始训练
    trainer.train()
    
    # 训练完成后自动可视化
    print("\n" + "="*80)
    print("Generating visualization...")
    print("="*80)
    try:
        from visualize_training import visualize_training_progress, visualize_comparison
        visualize_training_progress()
        visualize_comparison()
    except Exception as e:
        print(f"Visualization failed: {e}")
        print("You can manually run: python visualize_training.py")


if __name__ == "__main__":
    main()

