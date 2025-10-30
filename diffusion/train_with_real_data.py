"""
使用真实NPZ数据训练预测模型
数据格式: 每个样本包含图像(38,64,64)和序列(9,3)
策略: 使用前6个时间步预测后3个时间步
"""
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from tqdm import tqdm

from utils.data_utils import load_pickle, set_seed
from models.lstm_predictor import LSTMPredictor

print("=" * 70)
print("🚀 使用真实数据训练LSTM预测模型")
print("=" * 70)

set_seed(42)

# 1. 加载数据
print("\n📦 步骤1: 加载真实数据...")
data = load_pickle('data/real_typhoon_sequences.pkl')

print(f"   台风数量: {len(data)}")
total_samples = sum(len(v['sequences']) for v in data.values())
print(f"   总样本数: {total_samples}")

# 2. 准备训练数据
print("\n📊 步骤2: 准备训练数据...")

class RealTyphoonDataset(Dataset):
    def __init__(self, typhoon_data, normalize=True):
        self.samples = []
        
        # 展开所有样本
        for typhoon_id, data in typhoon_data.items():
            sequences = data['sequences']  # (N, 9, 3)
            for seq in sequences:
                # 使用前6步预测后3步
                if len(seq) >= 9:
                    input_seq = seq[:6]  # (6, 3)
                    target_seq = seq[6:9]  # (3, 3)
                    self.samples.append({
                        'input': input_seq,
                        'target': target_seq
                    })
        
        # 标准化
        if normalize:
            all_paths = np.concatenate([s['input'] for s in self.samples] + 
                                      [s['target'] for s in self.samples])
            self.mean = all_paths.mean(axis=0)
            self.std = all_paths.std(axis=0)
            self.std = np.where(self.std == 0, 1, self.std)
        else:
            self.mean = np.zeros(3)
            self.std = np.ones(3)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 标准化
        input_norm = (sample['input'] - self.mean) / self.std
        target_norm = (sample['target'] - self.mean) / self.std
        
        return (
            torch.FloatTensor(input_norm),
            torch.FloatTensor(target_norm)
        )

# 创建数据集
dataset = RealTyphoonDataset(data, normalize=True)
print(f"   准备了 {len(dataset)} 个训练样本")

# 划分train/val/test
n = len(dataset)
n_train = int(n * 0.7)
n_val = int(n * 0.15)

train_data = torch.utils.data.Subset(dataset, range(0, n_train))
val_data = torch.utils.data.Subset(dataset, range(n_train, n_train + n_val))
test_data = torch.utils.data.Subset(dataset, range(n_train + n_val, n))

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

print(f"   训练集: {len(train_data)}")
print(f"   验证集: {len(val_data)}")
print(f"   测试集: {len(test_data)}")

# 3. 构建简化的LSTM模型（直接使用路径数据）
print("\n🔧 步骤3: 构建模型...")

class SimpleLSTMPredictor(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=128, num_layers=2, output_dim=3):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, output_dim)
        )
    
    def forward(self, x):
        # x: (batch, seq_len, 3)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # 使用最后3个时间步的输出来预测3个未来步
        predictions = []
        for t in range(3):
            pred = self.fc(lstm_out[:, -(t+1), :])
            predictions.append(pred.unsqueeze(1))
        
        return torch.cat(predictions[::-1], dim=1)  # (batch, 3, 3)

model = SimpleLSTMPredictor(input_dim=3, hidden_dim=128, num_layers=2, output_dim=3)
model = model.cpu()  # 使用CPU，GPU可能更快

print(f"   模型参数: {sum(p.numel() for p in model.parameters()):,}")

# 4. 训练
print("\n🔥 步骤4: 训练模型...")

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

num_epochs = 10
best_val_loss = float('inf')

Path('checkpoints/real_lstm').mkdir(parents=True, exist_ok=True)

for epoch in range(1, num_epochs + 1):
    # 训练
    model.train()
    train_loss = 0
    for input_seq, target_seq in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}"):
        optimizer.zero_grad()
        pred = model(input_seq)
        loss = criterion(pred, target_seq)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    
    # 验证
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for input_seq, target_seq in val_loader:
            pred = model(input_seq)
            loss = criterion(pred, target_seq)
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    
    print(f"   Epoch {epoch}/{num_epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    # 保存最佳模型
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'model_state_dict': model.state_dict(),
            'epoch': epoch,
            'val_loss': val_loss,
            'mean': dataset.mean,
            'std': dataset.std
        }, 'checkpoints/real_lstm/best_model.pth')
        print(f"      ✓ 保存最佳模型 (val_loss: {val_loss:.4f})")

# 5. 测试
print("\n🎯 步骤5: 测试模型...")

# 加载最佳模型
checkpoint = torch.load('checkpoints/real_lstm/best_model.pth', weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])

model.eval()
test_loss = 0
all_preds = []
all_targets = []

with torch.no_grad():
    for input_seq, target_seq in test_loader:
        pred = model(input_seq)
        loss = criterion(pred, target_seq)
        test_loss += loss.item()
        
        all_preds.append(pred.numpy())
        all_targets.append(target_seq.numpy())

test_loss /= len(test_loader)

preds = np.concatenate(all_preds)
targets = np.concatenate(all_targets)

# 反标准化
preds = preds * checkpoint['std'] + checkpoint['mean']
targets = targets * checkpoint['std'] + checkpoint['mean']

# 计算指标
from utils.metrics import calculate_track_error, calculate_wind_mae

track_errors = calculate_track_error(
    preds[:, :, 0], preds[:, :, 1],
    targets[:, :, 0], targets[:, :, 1]
)

wind_mae = calculate_wind_mae(preds[:, :, 2], targets[:, :, 2])

print(f"\n📈 测试集结果:")
print(f"   测试损失: {test_loss:.4f}")
print(f"   平均轨迹误差: {track_errors.mean():.2f} ± {track_errors.std():.2f} km")
print(f"   风速MAE: {wind_mae:.2f} m/s")

# 分时间步误差
print(f"\n   各时间步轨迹误差:")
for t in range(3):
    t_error = track_errors[:, t].mean()
    print(f"      步骤{t+1}: {t_error:.2f} km")

print("\n" + "=" * 70)
print("✅ 训练完成！")
print("=" * 70)
print(f"\n模型保存在: checkpoints/real_lstm/best_model.pth")
print(f"最佳验证损失: {best_val_loss:.4f}")
print(f"轨迹误差: {track_errors.mean():.2f} km")
print(f"风速MAE: {wind_mae:.2f} m/s")

