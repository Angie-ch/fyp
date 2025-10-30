"""
快速启动脚本 - 使用示例数据演示完整流程
用于验证系统功能（不需要真实数据）
"""

import os
import sys
import subprocess
from pathlib import Path
import numpy as np
import torch

print("=" * 70)
print("台风预测系统 - 快速启动演示")
print("=" * 70)
print("\n这个脚本将使用示例数据演示完整流程")
print("不需要真实的双塔模型和台风数据")
print()

# 创建必要的目录
print("1. 创建目录结构...")
dirs = ['data', 'checkpoints/lstm', 'checkpoints/diffusion', 
        'logs/lstm', 'logs/diffusion', 'outputs']
for d in dirs:
    Path(d).mkdir(parents=True, exist_ok=True)
print("   ✓ 目录创建完成")

# 生成示例embedding序列
print("\n2. 生成示例embedding序列...")
from utils.data_utils import save_pickle

# 创建10个台风的示例数据
dummy_sequences = {}
for i in range(10):
    typhoon_id = f"DEMO{i:04d}"
    seq_len = np.random.randint(20, 40)
    
    dummy_sequences[typhoon_id] = {
        'embeddings': np.random.randn(seq_len, 1024).astype(np.float32),
        'paths': np.random.randn(seq_len, 3).astype(np.float32),
        'timestamps': [f"2024{i:02d}{j:02d}12" for j in range(seq_len)]
    }
    
    # 使路径数据更真实
    dummy_sequences[typhoon_id]['paths'][:, 0] = 120 + np.cumsum(np.random.randn(seq_len) * 0.5)  # lon
    dummy_sequences[typhoon_id]['paths'][:, 1] = 20 + np.cumsum(np.random.randn(seq_len) * 0.3)  # lat
    dummy_sequences[typhoon_id]['paths'][:, 2] = np.maximum(20, 30 + np.random.randn(seq_len) * 5)  # wind

save_pickle(dummy_sequences, 'data/embeddings_sequences.pkl')
print(f"   ✓ 已生成 {len(dummy_sequences)} 个台风的示例embedding序列")

# 构建训练序列
print("\n3. 构建训练序列...")
try:
    from build_sequences import build_lstm_sequences, build_diffusion_sequences
    
    lstm_seqs = build_lstm_sequences(dummy_sequences, input_length=6, output_length=6, stride=2)
    diff_seqs = build_diffusion_sequences(dummy_sequences, input_length=6, output_length=24, stride=2)
    
    save_pickle(lstm_seqs, 'data/lstm_sequences.pkl')
    save_pickle(diff_seqs, 'data/diffusion_sequences.pkl')
    
    print(f"   ✓ LSTM序列: {len(lstm_seqs)} 个")
    print(f"   ✓ Diffusion序列: {len(diff_seqs)} 个")
except Exception as e:
    print(f"   ✗ 构建序列失败: {e}")
    sys.exit(1)

# 训练LSTM模型（少量epoch用于演示）
print("\n4. 训练LSTM模型（演示模式：5 epochs）...")
try:
    from train_lstm import LSTMTrainer
    from utils.data_utils import load_yaml_config, set_seed
    
    # 加载并修改配置
    config = load_yaml_config('configs/lstm_config.yaml')
    config['training']['epochs'] = 5  # 减少epoch
    config['data']['batch_size'] = 8
    config['training']['early_stopping_patience'] = 3
    
    set_seed(42)
    trainer = LSTMTrainer(config)
    lstm_model, lstm_metrics = trainer.train()
    
    print(f"   ✓ LSTM训练完成")
    print(f"      轨迹误差: {lstm_metrics['track_error_mean']:.2f} km")
    print(f"      风速MAE: {lstm_metrics['wind_mae']:.2f} m/s")
except Exception as e:
    print(f"   ✗ LSTM训练失败: {e}")
    import traceback
    traceback.print_exc()
    print("   继续下一步...")

# 训练Diffusion模型（少量epoch用于演示）
print("\n5. 训练Diffusion模型（演示模式：5 epochs）...")
try:
    from train_diffusion import DiffusionTrainer
    
    # 加载并修改配置
    config = load_yaml_config('configs/diffusion_config.yaml')
    config['training']['epochs'] = 5  # 减少epoch
    config['data']['batch_size'] = 4
    config['diffusion']['num_timesteps'] = 100  # 减少扩散步数
    config['sampling']['num_steps'] = 20  # 减少采样步数
    config['sampling']['num_samples'] = 3  # 减少ensemble数量
    config['training']['early_stopping_patience'] = 3
    
    set_seed(42)
    trainer = DiffusionTrainer(config)
    diff_model, diff_metrics = trainer.train()
    
    print(f"   ✓ Diffusion训练完成")
    print(f"      轨迹误差: {diff_metrics['track_error_mean']:.2f} km")
    print(f"      风速MAE: {diff_metrics['wind_mae']:.2f} m/s")
    if 'crps' in diff_metrics:
        print(f"      CRPS: {diff_metrics['crps']:.4f}")
except Exception as e:
    print(f"   ✗ Diffusion训练失败: {e}")
    import traceback
    traceback.print_exc()
    print("   继续下一步...")

# 推理预测
print("\n6. 生成预测...")
try:
    from inference import TyphoonPredictor
    from utils.data_utils import load_pickle
    from utils.visualization import plot_track_prediction
    
    if Path('checkpoints/lstm/best_model.pth').exists() and \
       Path('checkpoints/diffusion/best_model.pth').exists():
        
        predictor = TyphoonPredictor(
            lstm_checkpoint='checkpoints/lstm/best_model.pth',
            diffusion_checkpoint='checkpoints/diffusion/best_model.pth',
            device='cpu'  # 使用CPU以确保兼容性
        )
        
        # 加载测试数据
        lstm_seqs = load_pickle('data/lstm_sequences.pkl')
        
        # 选择一个样本
        sample = lstm_seqs[0]
        input_emb = sample['input_embeddings']
        
        # 构造假的历史路径
        history_paths = np.random.randn(6, 3)
        history_paths[:, 0] = 120 + np.cumsum(np.random.randn(6) * 0.2)
        history_paths[:, 1] = 20 + np.cumsum(np.random.randn(6) * 0.1)
        history_paths[:, 2] = 30 + np.random.randn(6) * 2
        
        # 预测
        results = predictor.predict_hybrid(
            input_emb,
            history_paths,
            num_ensemble=3
        )
        
        print(f"   ✓ 预测完成")
        print(f"      LSTM预测形状: {results['lstm_prediction'].shape}")
        print(f"      Diffusion预测形状: {results['diffusion_predictions'].shape}")
        
        # 保存可视化
        from inference import visualize_prediction
        visualize_prediction(
            results,
            ground_truth=sample['target_paths'],
            save_dir='outputs/demo',
            typhoon_id='DEMO_SAMPLE'
        )
        print(f"   ✓ 可视化已保存到: outputs/demo/")
    else:
        print("   ⚠ 模型文件不存在，跳过推理")
        
except Exception as e:
    print(f"   ✗ 推理失败: {e}")
    import traceback
    traceback.print_exc()

# 评估
print("\n7. 模型评估...")
try:
    from evaluate import ModelEvaluator
    
    if Path('checkpoints/lstm/best_model.pth').exists():
        evaluator = ModelEvaluator(
            'checkpoints/lstm/best_model.pth',
            'lstm',
            device='cpu'
        )
        
        lstm_seqs = load_pickle('data/lstm_sequences.pkl')
        test_seqs = lstm_seqs[-20:]  # 使用最后20个作为测试
        
        metrics = evaluator.evaluate_lstm(test_seqs)
        
        print(f"   ✓ LSTM评估完成")
        print(f"      平均轨迹误差: {metrics['track_error_mean']:.2f} km")
        print(f"      风速MAE: {metrics['wind_mae']:.2f} m/s")
    
    if Path('checkpoints/diffusion/best_model.pth').exists():
        evaluator = ModelEvaluator(
            'checkpoints/diffusion/best_model.pth',
            'diffusion',
            device='cpu'
        )
        
        diff_seqs = load_pickle('data/diffusion_sequences.pkl')
        test_seqs = diff_seqs[-20:]
        
        metrics = evaluator.evaluate_diffusion(test_seqs, num_samples=3)
        
        print(f"   ✓ Diffusion评估完成")
        print(f"      平均轨迹误差: {metrics['track_error_mean']:.2f} km")
        print(f"      风速MAE: {metrics['wind_mae']:.2f} m/s")
        
except Exception as e:
    print(f"   ✗ 评估失败: {e}")

# 完成
print("\n" + "=" * 70)
print("🎉 快速启动演示完成！")
print("=" * 70)
print("\n生成的文件:")
print("  - data/embeddings_sequences.pkl")
print("  - data/lstm_sequences.pkl")
print("  - data/diffusion_sequences.pkl")
print("  - checkpoints/lstm/best_model.pth")
print("  - checkpoints/diffusion/best_model.pth")
print("  - outputs/demo/*.png (预测可视化)")
print("\n查看训练日志:")
print("  tensorboard --logdir logs")
print("\n注意: 这是使用示例数据的演示")
print("实际使用时请替换为真实的双塔模型和台风数据")
print("=" * 70)

