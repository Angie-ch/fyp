"""简化训练脚本 - 快速演示"""
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import torch
import numpy as np
from pathlib import Path

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

print("=" * 70)
print("🚀 台风预测系统 - 简化训练演示")
print("=" * 70)

# 1. 生成示例数据
print("\n📦 步骤1: 生成示例数据...")
from utils.data_utils import save_pickle

dummy_sequences = {}
for i in range(5):
    typhoon_id = f"DEMO{i:04d}"
    seq_len = 20
    
    dummy_sequences[typhoon_id] = {
        'embeddings': np.random.randn(seq_len, 1024).astype(np.float32),
        'paths': np.random.randn(seq_len, 3).astype(np.float32),
        'timestamps': [f"2024{i:02d}{j:02d}12" for j in range(seq_len)]
    }
    
    # 使路径数据更真实
    dummy_sequences[typhoon_id]['paths'][:, 0] = 120 + np.cumsum(np.random.randn(seq_len) * 0.5)
    dummy_sequences[typhoon_id]['paths'][:, 1] = 20 + np.cumsum(np.random.randn(seq_len) * 0.3)
    dummy_sequences[typhoon_id]['paths'][:, 2] = np.maximum(20, 30 + np.random.randn(seq_len) * 5)

Path('data').mkdir(exist_ok=True)
save_pickle(dummy_sequences, 'data/embeddings_sequences.pkl')
print(f"   ✓ 生成了 {len(dummy_sequences)} 个台风的示例数据")

# 2. 构建序列
print("\n📊 步骤2: 构建训练序列...")
from build_sequences import build_lstm_sequences, build_diffusion_sequences

lstm_seqs = build_lstm_sequences(dummy_sequences, input_length=6, output_length=6, stride=2)
diff_seqs = build_diffusion_sequences(dummy_sequences, input_length=6, output_length=24, stride=2)

save_pickle(lstm_seqs, 'data/lstm_sequences.pkl')
save_pickle(diff_seqs, 'data/diffusion_sequences.pkl')

print(f"   ✓ LSTM序列: {len(lstm_seqs)} 个")
print(f"   ✓ Diffusion序列: {len(diff_seqs)} 个")

# 3. 训练LSTM (简化版)
print("\n🔥 步骤3: 训练LSTM模型 (3 epochs)...")
from models.lstm_predictor import LSTMPredictor
from utils.data_utils import EmbeddingSequenceDataset, split_dataset
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn as nn

# 划分数据
train_seqs, val_seqs, test_seqs = split_dataset(lstm_seqs, 0.7, 0.2)

# 创建数据集
train_dataset = EmbeddingSequenceDataset(train_seqs, seq_len=6, pred_len=6, normalize=True)
val_dataset = EmbeddingSequenceDataset(val_seqs, seq_len=6, pred_len=6, normalize=True)

# 数据加载器  
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

# 模型
lstm_model = LSTMPredictor(input_dim=1024, hidden_dim=256, num_layers=2, output_dim=3, use_attention=True)
lstm_model = lstm_model.cpu()

optimizer = optim.Adam(lstm_model.parameters(), lr=0.001)
criterion = nn.MSELoss()

# 训练
Path('checkpoints/lstm').mkdir(parents=True, exist_ok=True)
best_val_loss = float('inf')

for epoch in range(1, 4):
    # 训练
    lstm_model.train()
    train_loss = 0
    for input_emb, target_path in train_loader:
        optimizer.zero_grad()
        pred = lstm_model(input_emb, target_path, teacher_forcing_ratio=0.5)
        loss = criterion(pred, target_path)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    
    # 验证
    lstm_model.eval()
    val_loss = 0
    with torch.no_grad():
        for input_emb, target_path in val_loader:
            pred = lstm_model.predict(input_emb, pred_len=6)
            loss = criterion(pred, target_path)
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    
    print(f"   Epoch {epoch}/3 - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    # 保存最佳模型
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'model_state_dict': lstm_model.state_dict(),
            'config': {'model': {'input_dim': 1024, 'hidden_dim': 256, 'num_layers': 2, 'output_dim': 3, 'dropout': 0.2, 'use_attention': True}},
            'normalization_params': {'path_mean': train_dataset.path_mean, 'path_std': train_dataset.path_std}
        }, 'checkpoints/lstm/best_model.pth')

print(f"   ✓ LSTM训练完成！最佳验证损失: {best_val_loss:.4f}")

# 4. 简单测试
print("\n🎯 步骤4: 测试预测...")
from utils.metrics import calculate_metrics

lstm_model.eval()
all_preds = []
all_targets = []

with torch.no_grad():
    for input_emb, target_path in val_loader:
        pred = lstm_model.predict(input_emb, pred_len=6)
        all_preds.append(pred.numpy())
        all_targets.append(target_path.numpy())

preds = np.concatenate(all_preds, axis=0)
targets = np.concatenate(all_targets, axis=0)

# 反标准化
def denorm(x):
    return x * train_dataset.path_std + train_dataset.path_mean

metrics = calculate_metrics(preds, targets, denormalize_fn=denorm)

print(f"\n📈 评估指标:")
print(f"   轨迹误差: {metrics['track_error_mean']:.2f} ± {metrics['track_error_std']:.2f} km")
print(f"   风速MAE: {metrics['wind_mae']:.2f} m/s")
print(f"   经度MAE: {metrics['lon_mae']:.4f}°")
print(f"   纬度MAE: {metrics['lat_mae']:.4f}°")

print("\n" + "=" * 70)
print("✅ 训练演示完成！")
print("=" * 70)
print("\n生成的文件:")
print("  ✓ data/embeddings_sequences.pkl")
print("  ✓ data/lstm_sequences.pkl")
print("  ✓ data/diffusion_sequences.pkl")
print("  ✓ checkpoints/lstm/best_model.pth")
print("\n下一步:")
print("  1. 查看完整训练: python train_lstm.py")
print("  2. 训练Diffusion: python train_diffusion.py")
print("  3. 运行推理: python inference.py")
print("=" * 70)

