"""
Training script for typhoon trajectory prediction
Uses multimodal two-tower model with ERA5 + RAMMB data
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
from dataset_trajectory import create_trajectory_dataloaders
from models_trajectory import build_trajectory_model
from loss_trajectory import TrajectoryLoss, WeightedTrajectoryLoss, compute_trajectory_metrics


class TrajectoryTrainer:
    """Trainer for trajectory prediction"""
    
    def __init__(self, model: nn.Module, 
                 train_loader, val_loader, test_loader,
                 device: torch.device):
        """
        Args:
            model: Trajectory prediction model
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            device: Device to use
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        
        # Loss function
        if cfg.TIME_DECAY < 1.0:
            self.criterion = WeightedTrajectoryLoss(
                position_weight=cfg.POSITION_WEIGHT,
                intensity_weight=cfg.INTENSITY_WEIGHT,
                contrastive_weight=cfg.CONTRASTIVE_WEIGHT,
                temperature=cfg.TEMPERATURE,
                time_decay=cfg.TIME_DECAY,
                use_contrastive=cfg.USE_CONTRASTIVE_IN_TRAJECTORY
            )
        else:
            self.criterion = TrajectoryLoss(
                position_weight=cfg.POSITION_WEIGHT,
                intensity_weight=cfg.INTENSITY_WEIGHT,
                contrastive_weight=cfg.CONTRASTIVE_WEIGHT,
                temperature=cfg.TEMPERATURE,
                use_contrastive=cfg.USE_CONTRASTIVE_IN_TRAJECTORY
            )
        
        # Optimizer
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
        
        # Learning rate scheduler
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
        log_dir = os.path.join(cfg.LOG_DIR, f"trajectory_{timestamp}")
        self.writer = SummaryWriter(log_dir)
        
        # Create directories
        os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.best_val_distance = float('inf')
        
        # Mixed precision training
        self.use_amp = cfg.USE_AMP
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        # Training history
        self.train_history = {
            'total_loss': [],
            'trajectory_loss': [],
            'position_loss': [],
            'intensity_loss': [],
            'contrastive_loss': [],
            'avg_distance_km': []
        }
        self.val_history = {
            'total_loss': [],
            'trajectory_loss': [],
            'position_loss': [],
            'intensity_loss': [],
            'contrastive_loss': [],
            'avg_distance_km': []
        }
        
        print(f"Trajectory Trainer initialized")
        print(f"  Device: {device}")
        print(f"  Optimizer: {cfg.OPTIMIZER}")
        print(f"  Scheduler: {cfg.SCHEDULER}")
        print(f"  Learning rate: {cfg.LEARNING_RATE}")
        print(f"  Batch size: {cfg.BATCH_SIZE}")
        print(f"  Prediction horizon: {cfg.PREDICTION_HORIZON}")
        print(f"  Use Haversine loss: {cfg.USE_HAVERSINE_LOSS}")
        print(f"  Use contrastive: {cfg.USE_CONTRASTIVE_IN_TRAJECTORY}")
    
    def warmup_lr(self, epoch: int):
        """Learning rate warmup"""
        if epoch < self.warmup_epochs:
            lr = self.warmup_lr_start + (cfg.LEARNING_RATE - self.warmup_lr_start) * (epoch / self.warmup_epochs)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            return lr
        return None
    
    def train_epoch(self, epoch: int):
        """Train one epoch"""
        self.model.train()
        
        # Warmup
        warmup_lr = self.warmup_lr(epoch)
        
        total_loss = 0.0
        total_traj_loss = 0.0
        total_pos_loss = 0.0
        total_int_loss = 0.0
        total_contrast_loss = 0.0
        total_distance = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{cfg.NUM_EPOCHS}")
        
        for batch_idx, (images, historical, future, metadata) in enumerate(pbar):
            # Move to device
            images = images.to(self.device)  # (batch, seq_len, C, H, W)
            historical = historical.to(self.device)  # (batch, seq_len, 3)
            future = future.to(self.device)  # (batch, pred_horizon, 3)
            
            # Get masks if available
            masks = None
            if 'mask' in metadata[0]:
                masks = torch.stack([m['mask'] for m in metadata]).to(self.device)
            
            # Forward pass
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    if cfg.USE_CONTRASTIVE_IN_TRAJECTORY:
                        predictions, img_emb, path_emb = self.model(
                            images, historical, masks, return_embeddings=True
                        )
                        loss_dict = self.criterion(
                            predictions, future, img_emb, path_emb,
                            use_haversine=cfg.USE_HAVERSINE_LOSS
                        )
                    else:
                        predictions = self.model(images, historical, masks)
                        loss_dict = self.criterion(
                            predictions, future,
                            use_haversine=cfg.USE_HAVERSINE_LOSS
                        )
                    loss = loss_dict['loss']
                
                # Backward pass (mixed precision)
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=cfg.GRADIENT_CLIP)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard training
                if cfg.USE_CONTRASTIVE_IN_TRAJECTORY:
                    predictions, img_emb, path_emb = self.model(
                        images, historical, masks, return_embeddings=True
                    )
                    loss_dict = self.criterion(
                        predictions, future, img_emb, path_emb,
                        use_haversine=cfg.USE_HAVERSINE_LOSS
                    )
                else:
                    predictions = self.model(images, historical, masks)
                    loss_dict = self.criterion(
                        predictions, future,
                        use_haversine=cfg.USE_HAVERSINE_LOSS
                    )
                loss = loss_dict['loss']
                
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=cfg.GRADIENT_CLIP)
                self.optimizer.step()
            
            # Compute metrics
            with torch.no_grad():
                metrics = compute_trajectory_metrics(predictions, future)
            
            # Accumulate losses
            total_loss += loss_dict['total_loss']
            total_traj_loss += loss_dict['trajectory_loss']
            total_pos_loss += loss_dict['position_loss']
            total_int_loss += loss_dict['intensity_loss']
            if 'contrastive_loss' in loss_dict:
                total_contrast_loss += loss_dict['contrastive_loss']
            total_distance += metrics['avg_distance_km']
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss_dict['total_loss']:.4f}",
                'dist': f"{metrics['avg_distance_km']:.2f}km"
            })
            
            # Log to TensorBoard
            if batch_idx % 10 == 0:
                self.writer.add_scalar('Train/Loss_Batch', loss_dict['total_loss'], self.global_step)
                self.writer.add_scalar('Train/Distance_Batch', metrics['avg_distance_km'], self.global_step)
            
            self.global_step += 1
        
        # Compute averages
        avg_loss = total_loss / num_batches
        avg_traj_loss = total_traj_loss / num_batches
        avg_pos_loss = total_pos_loss / num_batches
        avg_int_loss = total_int_loss / num_batches
        avg_contrast_loss = total_contrast_loss / num_batches if num_batches > 0 else 0.0
        avg_distance = total_distance / num_batches
        
        # Update history
        self.train_history['total_loss'].append(avg_loss)
        self.train_history['trajectory_loss'].append(avg_traj_loss)
        self.train_history['position_loss'].append(avg_pos_loss)
        self.train_history['intensity_loss'].append(avg_int_loss)
        self.train_history['contrastive_loss'].append(avg_contrast_loss)
        self.train_history['avg_distance_km'].append(avg_distance)
        
        # Log to TensorBoard
        self.writer.add_scalar('Train/Loss_Epoch', avg_loss, epoch)
        self.writer.add_scalar('Train/Trajectory_Loss', avg_traj_loss, epoch)
        self.writer.add_scalar('Train/Position_Loss', avg_pos_loss, epoch)
        self.writer.add_scalar('Train/Intensity_Loss', avg_int_loss, epoch)
        if cfg.USE_CONTRASTIVE_IN_TRAJECTORY:
            self.writer.add_scalar('Train/Contrastive_Loss', avg_contrast_loss, epoch)
        self.writer.add_scalar('Train/Avg_Distance_km', avg_distance, epoch)
        
        # Log learning rate
        current_lr = warmup_lr if warmup_lr is not None else self.optimizer.param_groups[0]['lr']
        self.writer.add_scalar('Train/Learning_Rate', current_lr, epoch)
        
        return avg_loss, avg_distance
    
    @torch.no_grad()
    def validate(self, epoch: int, loader=None, prefix="Val"):
        """Validate the model"""
        self.model.eval()
        
        if loader is None:
            loader = self.val_loader
        
        total_loss = 0.0
        total_traj_loss = 0.0
        total_pos_loss = 0.0
        total_int_loss = 0.0
        total_contrast_loss = 0.0
        total_distance = 0.0
        num_batches = 0
        
        all_metrics = []
        
        pbar = tqdm(loader, desc=f"{prefix}")
        
        for images, historical, future, metadata in pbar:
            images = images.to(self.device)
            historical = historical.to(self.device)
            future = future.to(self.device)
            
            # Forward pass
            if cfg.USE_CONTRASTIVE_IN_TRAJECTORY:
                predictions, img_emb, path_emb = self.model(
                    images, historical, return_embeddings=True
                )
                loss_dict = self.criterion(
                    predictions, future, img_emb, path_emb,
                    use_haversine=cfg.USE_HAVERSINE_LOSS
                )
            else:
                predictions = self.model(images, historical)
                loss_dict = self.criterion(
                    predictions, future,
                    use_haversine=cfg.USE_HAVERSINE_LOSS
                )
            
            # Compute metrics
            metrics = compute_trajectory_metrics(predictions, future)
            all_metrics.append(metrics)
            
            # Accumulate
            total_loss += loss_dict['total_loss']
            total_traj_loss += loss_dict['trajectory_loss']
            total_pos_loss += loss_dict['position_loss']
            total_int_loss += loss_dict['intensity_loss']
            if 'contrastive_loss' in loss_dict:
                total_contrast_loss += loss_dict['contrastive_loss']
            total_distance += metrics['avg_distance_km']
            num_batches += 1
            
            pbar.set_postfix({
                'loss': f"{loss_dict['total_loss']:.4f}",
                'dist': f"{metrics['avg_distance_km']:.2f}km"
            })
        
        # Compute averages
        avg_loss = total_loss / num_batches
        avg_traj_loss = total_traj_loss / num_batches
        avg_pos_loss = total_pos_loss / num_batches
        avg_int_loss = total_int_loss / num_batches
        avg_contrast_loss = total_contrast_loss / num_batches if num_batches > 0 else 0.0
        avg_distance = total_distance / num_batches
        
        # Aggregate metrics
        aggregated_metrics = {}
        for key in all_metrics[0].keys():
            aggregated_metrics[key] = np.mean([m[key] for m in all_metrics])
        
        # Update history (only for validation)
        if prefix == "Val":
            self.val_history['total_loss'].append(avg_loss)
            self.val_history['trajectory_loss'].append(avg_traj_loss)
            self.val_history['position_loss'].append(avg_pos_loss)
            self.val_history['intensity_loss'].append(avg_int_loss)
            self.val_history['contrastive_loss'].append(avg_contrast_loss)
            self.val_history['avg_distance_km'].append(avg_distance)
        
        # Log to TensorBoard
        self.writer.add_scalar(f'{prefix}/Loss', avg_loss, epoch)
        self.writer.add_scalar(f'{prefix}/Trajectory_Loss', avg_traj_loss, epoch)
        self.writer.add_scalar(f'{prefix}/Position_Loss', avg_pos_loss, epoch)
        self.writer.add_scalar(f'{prefix}/Intensity_Loss', avg_int_loss, epoch)
        if cfg.USE_CONTRASTIVE_IN_TRAJECTORY:
            self.writer.add_scalar(f'{prefix}/Contrastive_Loss', avg_contrast_loss, epoch)
        self.writer.add_scalar(f'{prefix}/Avg_Distance_km', avg_distance, epoch)
        
        # Log detailed metrics
        self.writer.add_scalar(f'{prefix}/Position_MAE', aggregated_metrics['position_mae'], epoch)
        self.writer.add_scalar(f'{prefix}/Position_RMSE', aggregated_metrics['position_rmse'], epoch)
        self.writer.add_scalar(f'{prefix}/Intensity_MAE', aggregated_metrics['intensity_mae'], epoch)
        self.writer.add_scalar(f'{prefix}/Intensity_RMSE', aggregated_metrics['intensity_rmse'], epoch)
        
        return avg_loss, avg_distance, aggregated_metrics
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_distance': self.best_val_distance,
            'train_history': self.train_history,
            'val_history': self.val_history,
            'config': {
                'embedding_dim': cfg.EMBEDDING_DIM,
                'image_tower_type': cfg.IMAGE_TOWER_TYPE,
                'path_tower_type': cfg.PATH_TOWER_TYPE,
                'prediction_horizon': cfg.PREDICTION_HORIZON,
                'sequence_length': cfg.SEQUENCE_LENGTH
            }
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save latest
        latest_path = os.path.join(cfg.CHECKPOINT_DIR, 'trajectory_latest.pth')
        torch.save(checkpoint, latest_path)
        
        # Save best
        if is_best:
            best_path = os.path.join(cfg.CHECKPOINT_DIR, 'trajectory_best.pth')
            torch.save(checkpoint, best_path)
            print(f"  Saved best model to {best_path}")
        
        # Periodic save
        if (epoch + 1) % cfg.SAVE_FREQUENCY == 0:
            epoch_path = os.path.join(cfg.CHECKPOINT_DIR, f'trajectory_epoch_{epoch+1}.pth')
            torch.save(checkpoint, epoch_path)
    
    def train(self):
        """Full training loop"""
        print("\n" + "="*80)
        print("Starting Trajectory Prediction Training...")
        print("="*80 + "\n")
        
        for epoch in range(cfg.NUM_EPOCHS):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_dist = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_dist, val_metrics = self.validate(epoch)
            
            # Learning rate scheduling
            if self.scheduler is not None and epoch >= self.warmup_epochs:
                self.scheduler.step()
            
            # Print summary
            print(f"\nEpoch {epoch+1}/{cfg.NUM_EPOCHS} Summary:")
            print(f"  Train Loss: {train_loss:.4f}, Train Distance: {train_dist:.2f} km")
            print(f"  Val Loss: {val_loss:.4f}, Val Distance: {val_dist:.2f} km")
            print(f"  Val Position RMSE: {val_metrics['position_rmse']:.4f}")
            print(f"  Val Intensity RMSE: {val_metrics['intensity_rmse']:.4f}")
            
            # Check if best model
            is_best = False
            if val_dist < self.best_val_distance:
                self.best_val_distance = val_dist
                self.best_val_loss = val_loss
                is_best = True
                print(f"  New best model! Distance: {val_dist:.2f} km")
            
            # Save checkpoint
            self.save_checkpoint(epoch, is_best)
            
            print()
        
        # Final test evaluation
        print("\n" + "="*80)
        print("Evaluating on test set...")
        print("="*80 + "\n")
        
        test_loss, test_dist, test_metrics = self.validate(
            cfg.NUM_EPOCHS, self.test_loader, prefix="Test"
        )
        
        print(f"Test Results:")
        print(f"  Test Loss: {test_loss:.4f}")
        print(f"  Test Distance: {test_dist:.2f} km")
        print(f"  Position MAE: {test_metrics['position_mae']:.4f}")
        print(f"  Position RMSE: {test_metrics['position_rmse']:.4f}")
        print(f"  Intensity MAE: {test_metrics['intensity_mae']:.4f}")
        print(f"  Intensity RMSE: {test_metrics['intensity_rmse']:.4f}")
        
        # Save training history
        history_path = os.path.join(cfg.OUTPUT_DIR, 'trajectory_training_history.json')
        with open(history_path, 'w') as f:
            json.dump({
                'train': self.train_history,
                'val': self.val_history,
                'test': test_metrics
            }, f, indent=2)
        
        print("\n" + "="*80)
        print("Training completed!")
        print(f"Best validation distance: {self.best_val_distance:.2f} km")
        print("="*80 + "\n")
        
        self.writer.close()


def main():
    """Main function"""
    # Set random seed
    torch.manual_seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.RANDOM_SEED)
    
    print("="*80)
    print("Typhoon Trajectory Prediction with Two-Tower Model")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Fused data directory: {cfg.FUSED_DATA_DIR}")
    print(f"  CSV path: {cfg.CSV_PATH}")
    print(f"  Split by typhoon ID: {cfg.SPLIT_BY_TYPHOON_ID}")
    print(f"  Sequence length: {cfg.SEQUENCE_LENGTH}")
    print(f"  Prediction horizon: {cfg.PREDICTION_HORIZON}")
    print(f"  Mask ratio: {cfg.MASK_RATIO}")
    print(f"  Image tower: {cfg.IMAGE_TOWER_TYPE}")
    print(f"  Path tower: {cfg.PATH_TOWER_TYPE}")
    print(f"  Embedding dimension: {cfg.EMBEDDING_DIM}")
    print(f"  Batch size: {cfg.BATCH_SIZE}")
    print(f"  Device: {cfg.DEVICE}")
    print()
    
    # Create dataloaders
    print("Creating dataloaders with typhoon ID split...")
    train_loader, val_loader, test_loader = create_trajectory_dataloaders(
        batch_size=cfg.BATCH_SIZE,
        num_workers=cfg.NUM_WORKERS,
        load_existing_split=True
    )
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    print()
    
    # Build model
    print("Building trajectory prediction model...")
    print(f"  Using ImageNet pretrained: {cfg.USE_IMAGENET_PRETRAINED}")
    print(f"  Freeze backbone: {cfg.FREEZE_BACKBONE}")
    model = build_trajectory_model(
        use_pretrained=cfg.USE_IMAGENET_PRETRAINED,
        freeze_backbone=cfg.FREEZE_BACKBONE
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Frozen parameters: {frozen_params:,}")
    print()
    
    # Create trainer
    trainer = TrajectoryTrainer(
        model, train_loader, val_loader, test_loader, cfg.DEVICE
    )
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()

