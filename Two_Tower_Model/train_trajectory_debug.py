"""
Debug version of training script to diagnose the hanging issue
"""
import os
import sys
import torch
import numpy as np
from datetime import datetime

from config import cfg
from dataset_trajectory import create_trajectory_dataloaders
from models_trajectory import build_trajectory_model

def test_data_loading():
    """Test if data loading works"""
    print("\n" + "="*80)
    print("Testing data loading...")
    print("="*80)
    
    try:
        print("\n1. Creating dataloaders...")
        train_loader, val_loader, test_loader = create_trajectory_dataloaders(
            batch_size=cfg.BATCH_SIZE,
            num_workers=cfg.NUM_WORKERS
        )
        print(f"   [OK] Dataloaders created")
        print(f"   Train batches: {len(train_loader)}")
        print(f"   Val batches: {len(val_loader)}")
        print(f"   Test batches: {len(test_loader)}")
        
        print("\n2. Loading first training batch...")
        sys.stdout.flush()
        
        batch_data = next(iter(train_loader))
        images, historical, future, metadata = batch_data
        
        print(f"   [OK] First batch loaded successfully!")
        print(f"   Images shape: {images.shape}")
        print(f"   Historical shape: {historical.shape}")
        print(f"   Future shape: {future.shape}")
        print(f"   Batch size: {len(metadata)}")
        
        print("\n3. Moving data to GPU...")
        sys.stdout.flush()
        
        images = images.to(cfg.DEVICE)
        historical = historical.to(cfg.DEVICE)
        future = future.to(cfg.DEVICE)
        
        print(f"   [OK] Data moved to {cfg.DEVICE}")
        
        return train_loader, val_loader, test_loader, True
        
    except Exception as e:
        print(f"\n   [FAIL] Error during data loading: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, False

def test_model_forward():
    """Test if model forward pass works"""
    print("\n" + "="*80)
    print("Testing model forward pass...")
    print("="*80)
    
    try:
        print("\n1. Building model...")
        sys.stdout.flush()
        
        model = build_trajectory_model(
            use_pretrained=cfg.USE_IMAGENET_PRETRAINED,
            freeze_backbone=cfg.FREEZE_BACKBONE
        )
        model.to(cfg.DEVICE)
        
        print(f"   [OK] Model built and moved to {cfg.DEVICE}")
        
        print("\n2. Creating dummy input...")
        sys.stdout.flush()
        
        batch_size = 2
        seq_len = cfg.SEQUENCE_LENGTH
        images = torch.randn(batch_size, seq_len, 38, 64, 64).to(cfg.DEVICE)
        paths = torch.randn(batch_size, seq_len, 3).to(cfg.DEVICE)
        
        print(f"   [OK] Dummy input created")
        
        print("\n3. Running forward pass...")
        sys.stdout.flush()
        
        model.eval()
        with torch.no_grad():
            predictions = model(images, paths)
        
        print(f"   [OK] Forward pass successful!")
        print(f"   Output shape: {predictions.shape}")
        
        return model, True
        
    except Exception as e:
        print(f"\n   [FAIL] Error during model forward: {e}")
        import traceback
        traceback.print_exc()
        return None, False

def test_single_training_step():
    """Test a single training step"""
    print("\n" + "="*80)
    print("Testing single training step...")
    print("="*80)
    
    try:
        # Create dataloaders
        print("\n1. Creating dataloaders...")
        sys.stdout.flush()
        
        train_loader, val_loader, test_loader = create_trajectory_dataloaders(
            batch_size=4,  # Use smaller batch for testing
            num_workers=0
        )
        
        # Build model
        print("\n2. Building model...")
        sys.stdout.flush()
        
        model = build_trajectory_model()
        model.to(cfg.DEVICE)
        model.train()
        
        # Create optimizer and loss
        print("\n3. Creating optimizer and loss...")
        sys.stdout.flush()
        
        from loss_trajectory import TrajectoryLoss
        import torch.optim as optim
        
        criterion = TrajectoryLoss(
            position_weight=cfg.POSITION_WEIGHT,
            intensity_weight=cfg.INTENSITY_WEIGHT,
            contrastive_weight=cfg.CONTRASTIVE_WEIGHT,
            use_contrastive=cfg.USE_CONTRASTIVE_IN_TRAJECTORY
        )
        
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        
        # Load one batch
        print("\n4. Loading one batch...")
        sys.stdout.flush()
        
        images, historical, future, metadata = next(iter(train_loader))
        
        print(f"   [OK] Batch loaded: {images.shape}")
        
        # Move to device
        print("\n5. Moving to device...")
        sys.stdout.flush()
        
        images = images.to(cfg.DEVICE)
        historical = historical.to(cfg.DEVICE)
        future = future.to(cfg.DEVICE)
        
        print(f"   [OK] Data on {cfg.DEVICE}")
        
        # Forward pass
        print("\n6. Forward pass...")
        sys.stdout.flush()
        
        if cfg.USE_CONTRASTIVE_IN_TRAJECTORY:
            predictions, img_emb, path_emb = model(images, historical, return_embeddings=True)
            loss_dict = criterion(predictions, future, img_emb, path_emb, 
                                use_haversine=cfg.USE_HAVERSINE_LOSS)
        else:
            predictions = model(images, historical)
            loss_dict = criterion(predictions, future, 
                                use_haversine=cfg.USE_HAVERSINE_LOSS)
        
        loss = loss_dict['loss']
        
        print(f"   [OK] Forward pass complete")
        print(f"   Loss: {loss_dict['total_loss']:.4f}")
        
        # Backward pass
        print("\n7. Backward pass...")
        sys.stdout.flush()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"   [OK] Backward pass complete!")
        
        print("\n" + "="*80)
        print("SUCCESS! Single training step works correctly.")
        print("="*80)
        
        return True
        
    except Exception as e:
        print(f"\n   [FAIL] Error during training step: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run diagnostics"""
    print("\n" + "="*80)
    print("TRAJECTORY TRAINING DIAGNOSTICS")
    print("="*80)
    print(f"Device: {cfg.DEVICE}")
    print(f"Batch size: {cfg.BATCH_SIZE}")
    print(f"Num workers: {cfg.NUM_WORKERS}")
    
    # Test 1: Data loading
    train_loader, val_loader, test_loader, data_ok = test_data_loading()
    
    if not data_ok:
        print("\n[ERROR] Data loading failed. Cannot proceed.")
        return
    
    # Test 2: Model forward
    model, model_ok = test_model_forward()
    
    if not model_ok:
        print("\n[ERROR] Model forward pass failed. Cannot proceed.")
        return
    
    # Test 3: Single training step
    train_ok = test_single_training_step()
    
    if train_ok:
        print("\n" + "="*80)
        print("ALL DIAGNOSTICS PASSED!")
        print("The training script should work. Try running:")
        print("  python train_trajectory.py")
        print("\nIf it still hangs, the issue might be:")
        print("  1. tqdm progress bar display (try disabling)")
        print("  2. TensorBoard logging (check disk space)")
        print("  3. Multi-GPU issues (try CUDA_VISIBLE_DEVICES=0)")
        print("="*80)
    else:
        print("\n" + "="*80)
        print("DIAGNOSTICS FAILED")
        print("Please fix the errors above before training.")
        print("="*80)

if __name__ == "__main__":
    main()

