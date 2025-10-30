"""
测试脚本 - 验证所有模块功能
"""

import torch
import numpy as np
import sys
from pathlib import Path

print("=" * 70)
print("台风预测系统 - 模块测试")
print("=" * 70)

# 测试结果
test_results = []

def test_result(name: str, passed: bool):
    """记录测试结果"""
    status = "✓ 通过" if passed else "✗ 失败"
    test_results.append((name, passed))
    print(f"\n{status}: {name}")


# ============================================================================
# 测试1: 导入模块
# ============================================================================
print("\n" + "-" * 70)
print("测试1: 导入所有模块")
print("-" * 70)

try:
    from models.lstm_predictor import LSTMPredictor
    from models.diffusion_predictor import DiffusionPredictor
    from models.unet1d import UNet1D
    from utils.data_utils import *
    from utils.metrics import *
    from utils.visualization import *
    test_result("导入模块", True)
except Exception as e:
    print(f"导入失败: {e}")
    test_result("导入模块", False)


# ============================================================================
# 测试2: LSTM模型
# ============================================================================
print("\n" + "-" * 70)
print("测试2: LSTM预测器")
print("-" * 70)

try:
    batch_size = 4
    seq_len = 6
    pred_len = 6
    input_dim = 1024
    
    lstm_model = LSTMPredictor(
        input_dim=input_dim,
        hidden_dim=256,
        num_layers=2,
        output_dim=3,
        use_attention=True
    )
    
    # 测试数据
    input_emb = torch.randn(batch_size, seq_len, input_dim)
    target = torch.randn(batch_size, pred_len, 3)
    
    # 前向传播
    pred = lstm_model(input_emb, target, teacher_forcing_ratio=0.5)
    
    # 验证
    assert pred.shape == (batch_size, pred_len, 3), f"输出形状错误: {pred.shape}"
    
    # 预测模式
    pred_eval = lstm_model.predict(input_emb, pred_len=6)
    assert pred_eval.shape == (batch_size, pred_len, 3), f"预测形状错误: {pred_eval.shape}"
    
    num_params = sum(p.numel() for p in lstm_model.parameters())
    print(f"  模型参数数量: {num_params:,}")
    print(f"  输入形状: {input_emb.shape}")
    print(f"  输出形状: {pred.shape}")
    
    test_result("LSTM模型", True)
except Exception as e:
    print(f"错误: {e}")
    test_result("LSTM模型", False)


# ============================================================================
# 测试3: UNet1D
# ============================================================================
print("\n" + "-" * 70)
print("测试3: UNet1D去噪网络")
print("-" * 70)

try:
    batch_size = 4
    input_dim = 72
    condition_dim = 6144
    
    unet = UNet1D(
        input_dim=input_dim,
        condition_dim=condition_dim,
        hidden_dim=128,
        num_layers=3,
        time_embed_dim=64
    )
    
    # 测试数据
    x = torch.randn(batch_size, input_dim)
    t = torch.randint(0, 1000, (batch_size,))
    condition = torch.randn(batch_size, condition_dim)
    
    # 前向传播
    noise_pred = unet(x, t, condition)
    
    # 验证
    assert noise_pred.shape == x.shape, f"输出形状错误: {noise_pred.shape}"
    
    num_params = sum(p.numel() for p in unet.parameters())
    print(f"  模型参数数量: {num_params:,}")
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {noise_pred.shape}")
    
    test_result("UNet1D", True)
except Exception as e:
    print(f"错误: {e}")
    test_result("UNet1D", False)


# ============================================================================
# 测试4: Diffusion模型
# ============================================================================
print("\n" + "-" * 70)
print("测试4: Diffusion预测器")
print("-" * 70)

try:
    batch_size = 4
    output_dim = 72
    condition_dim = 6144
    
    diffusion_model = DiffusionPredictor(
        output_dim=output_dim,
        condition_dim=condition_dim,
        hidden_dim=128,
        num_layers=3,
        num_timesteps=100  # 减少步数加快测试
    )
    
    # 测试数据
    x_start = torch.randn(batch_size, output_dim)
    condition = torch.randn(batch_size, condition_dim)
    
    # 训练模式
    diffusion_model.train()
    loss = diffusion_model(x_start, condition)
    print(f"  训练损失: {loss.item():.6f}")
    
    # 采样模式（DDIM，更快）
    diffusion_model.eval()
    samples = diffusion_model.sample(condition, num_samples=2, method='ddim')
    
    # 验证
    assert samples.shape == (2, batch_size, output_dim), f"样本形状错误: {samples.shape}"
    
    num_params = sum(p.numel() for p in diffusion_model.parameters())
    print(f"  模型参数数量: {num_params:,}")
    print(f"  生成样本形状: {samples.shape}")
    
    test_result("Diffusion模型", True)
except Exception as e:
    print(f"错误: {e}")
    test_result("Diffusion模型", False)


# ============================================================================
# 测试5: 数据处理工具
# ============================================================================
print("\n" + "-" * 70)
print("测试5: 数据处理工具")
print("-" * 70)

try:
    # Haversine距离
    lon1, lat1 = 120.0, 20.0
    lon2, lat2 = 121.0, 21.0
    dist = haversine_distance(lon1, lat1, lon2, lat2)
    print(f"  Haversine距离: {dist:.2f} km")
    assert dist > 0, "距离应为正数"
    
    # 向量化距离
    lon1_arr = np.array([120.0, 121.0, 122.0])
    lat1_arr = np.array([20.0, 21.0, 22.0])
    lon2_arr = np.array([121.0, 122.0, 123.0])
    lat2_arr = np.array([21.0, 22.0, 23.0])
    
    dists = haversine_distance_vectorized(lon1_arr, lat1_arr, lon2_arr, lat2_arr)
    print(f"  向量化距离: {dists}")
    assert len(dists) == 3, "距离数组长度错误"
    
    # 标准化
    data = np.random.randn(100, 3)
    norm_data, mean, std = normalize_features(data)
    assert np.abs(norm_data.mean()) < 1e-6, "标准化后均值应接近0"
    assert np.abs(norm_data.std() - 1.0) < 0.1, "标准化后标准差应接近1"
    print(f"  标准化: mean={norm_data.mean():.6f}, std={norm_data.std():.6f}")
    
    test_result("数据处理工具", True)
except Exception as e:
    print(f"错误: {e}")
    test_result("数据处理工具", False)


# ============================================================================
# 测试6: 评估指标
# ============================================================================
print("\n" + "-" * 70)
print("测试6: 评估指标")
print("-" * 70)

try:
    # 轨迹误差
    pred_lon = np.array([[120.0, 121.0], [122.0, 123.0]])
    pred_lat = np.array([[20.0, 21.0], [22.0, 23.0]])
    true_lon = np.array([[120.1, 121.1], [122.1, 123.1]])
    true_lat = np.array([[20.1, 21.1], [22.1, 23.1]])
    
    track_errors = calculate_track_error(pred_lon, pred_lat, true_lon, true_lat)
    print(f"  轨迹误差: {track_errors.mean():.2f} km")
    assert track_errors.shape == pred_lon.shape, "误差形状错误"
    
    # 风速MAE
    pred_wind = np.array([30.0, 35.0, 40.0])
    true_wind = np.array([32.0, 36.0, 38.0])
    wind_mae = calculate_wind_mae(pred_wind, true_wind)
    print(f"  风速MAE: {wind_mae:.2f} m/s")
    assert wind_mae >= 0, "MAE应为非负"
    
    # CRPS
    predictions = np.random.randn(10, 5)  # 10个样本，5个特征
    ground_truth = np.random.randn(5)
    crps = calculate_crps(predictions, ground_truth)
    print(f"  CRPS: {crps:.4f}")
    
    # RMSE和MAE
    pred = np.random.randn(100, 3)
    target = pred + np.random.randn(100, 3) * 0.1
    rmse = calculate_rmse(pred, target)
    mae = calculate_mae(pred, target)
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    
    test_result("评估指标", True)
except Exception as e:
    print(f"错误: {e}")
    test_result("评估指标", False)


# ============================================================================
# 测试7: 序列构建
# ============================================================================
print("\n" + "-" * 70)
print("测试7: 序列构建")
print("-" * 70)

try:
    # 模拟embedding序列
    seq_len = 20
    embeddings = np.random.randn(seq_len, 1024).astype(np.float32)
    paths = np.random.randn(seq_len, 3).astype(np.float32)
    
    # 滑动窗口
    from build_sequences import sliding_window_sequences
    
    sequences = sliding_window_sequences(
        embeddings, paths,
        input_length=6,
        output_length=6,
        stride=1
    )
    
    print(f"  生成序列数: {len(sequences)}")
    print(f"  每个序列包含键: {list(sequences[0].keys())}")
    print(f"  输入embedding形状: {sequences[0]['input_embeddings'].shape}")
    print(f"  目标路径形状: {sequences[0]['target_paths'].shape}")
    
    assert len(sequences) > 0, "应该生成至少一个序列"
    assert sequences[0]['input_embeddings'].shape == (6, 1024), "输入形状错误"
    assert sequences[0]['target_paths'].shape == (6, 3), "目标形状错误"
    
    test_result("序列构建", True)
except Exception as e:
    print(f"错误: {e}")
    test_result("序列构建", False)


# ============================================================================
# 测试8: Dataset类
# ============================================================================
print("\n" + "-" * 70)
print("测试8: Dataset类")
print("-" * 70)

try:
    # 创建测试数据
    test_seqs = []
    for i in range(10):
        test_seqs.append({
            'input_embeddings': np.random.randn(6, 1024).astype(np.float32),
            'target_paths': np.random.randn(6, 3).astype(np.float32),
            'typhoon_id': f'TEST{i:04d}'
        })
    
    # 创建Dataset
    dataset = EmbeddingSequenceDataset(test_seqs, seq_len=6, pred_len=6, normalize=True)
    
    print(f"  数据集大小: {len(dataset)}")
    
    # 获取样本
    input_emb, target_path = dataset[0]
    print(f"  输入形状: {input_emb.shape}")
    print(f"  目标形状: {target_path.shape}")
    
    assert len(dataset) == 10, "数据集大小错误"
    assert input_emb.shape == (6, 1024), "输入形状错误"
    assert target_path.shape == (6, 3), "目标形状错误"
    
    # DataLoader
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    batch_input, batch_target = next(iter(loader))
    print(f"  批次输入形状: {batch_input.shape}")
    print(f"  批次目标形状: {batch_target.shape}")
    
    assert batch_input.shape == (4, 6, 1024), "批次输入形状错误"
    assert batch_target.shape == (4, 6, 3), "批次目标形状错误"
    
    test_result("Dataset类", True)
except Exception as e:
    print(f"错误: {e}")
    test_result("Dataset类", False)


# ============================================================================
# 测试总结
# ============================================================================
print("\n" + "=" * 70)
print("测试总结")
print("=" * 70)

passed = sum(1 for _, p in test_results if p)
total = len(test_results)

print(f"\n总测试数: {total}")
print(f"通过: {passed}")
print(f"失败: {total - passed}")
print(f"通过率: {passed/total*100:.1f}%")

print("\n详细结果:")
for name, result in test_results:
    status = "✓" if result else "✗"
    print(f"  {status} {name}")

if passed == total:
    print("\n" + "=" * 70)
    print("🎉 所有测试通过！系统可以正常使用。")
    print("=" * 70)
    print("\n下一步:")
    print("  1. 准备数据: 确保双塔模型和数据文件存在")
    print("  2. 提取embedding: python extract_embeddings.py")
    print("  3. 构建序列: python build_sequences.py")
    print("  4. 训练模型: python train_lstm.py && python train_diffusion.py")
    print("  5. 推理预测: python inference.py")
    print("  6. 评估模型: python evaluate.py")
else:
    print("\n" + "=" * 70)
    print("⚠️  部分测试失败，请检查上述错误信息")
    print("=" * 70)

print("\n" + "=" * 70)
print("测试完成")
print("=" * 70)

