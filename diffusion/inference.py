"""
推理脚本
功能：
- 混合预测：6-12h用LSTM，24h用Diffusion
- 生成Ensemble预测
- 可视化预测结果
"""

import torch
import numpy as np
import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional
import matplotlib.pyplot as plt

from models.lstm_predictor import LSTMPredictor
from models.diffusion_predictor import DiffusionPredictor
from utils.data_utils import load_yaml_config, load_pickle
from utils.visualization import plot_track_prediction, plot_ensemble_prediction, plot_wind_comparison
from utils.metrics import calculate_metrics, print_metrics


class TyphoonPredictor:
    """台风预测器（混合LSTM和Diffusion）"""
    
    def __init__(self,
                 lstm_checkpoint: str,
                 diffusion_checkpoint: str,
                 device: str = 'cuda'):
        """
        Args:
            lstm_checkpoint: LSTM模型检查点路径
            diffusion_checkpoint: Diffusion模型检查点路径
            device: 设备
        """
        self.device = device
        if device == 'cuda' and not torch.cuda.is_available():
            self.device = 'cpu'
            print("CUDA不可用，使用CPU")
        
        # 加载LSTM模型
        print("加载LSTM模型...")
        lstm_ckpt = torch.load(lstm_checkpoint, map_location=self.device)
        lstm_config = lstm_ckpt['config']
        
        self.lstm_model = LSTMPredictor(
            input_dim=lstm_config['model']['input_dim'],
            hidden_dim=lstm_config['model']['hidden_dim'],
            num_layers=lstm_config['model']['num_layers'],
            output_dim=lstm_config['model']['output_dim'],
            dropout=lstm_config['model']['dropout'],
            use_attention=lstm_config['model']['use_attention']
        )
        self.lstm_model.load_state_dict(lstm_ckpt['model_state_dict'])
        self.lstm_model.to(self.device)
        self.lstm_model.eval()
        
        self.lstm_norm_params = lstm_ckpt['normalization_params']
        
        print("LSTM模型加载完成 ✓")
        
        # 加载Diffusion模型
        print("加载Diffusion模型...")
        diff_ckpt = torch.load(diffusion_checkpoint, map_location=self.device)
        diff_config = diff_ckpt['config']
        
        self.diffusion_model = DiffusionPredictor(
            output_dim=diff_config['model']['output_dim'],
            condition_dim=diff_config['model']['condition_dim'],
            hidden_dim=diff_config['model']['hidden_dim'],
            num_layers=diff_config['model']['num_layers'],
            time_embed_dim=diff_config['model']['time_embed_dim'],
            dropout=diff_config['model']['dropout'],
            num_timesteps=diff_config['diffusion']['num_timesteps'],
            beta_schedule=diff_config['diffusion']['beta_schedule'],
            beta_start=diff_config['diffusion']['beta_start'],
            beta_end=diff_config['diffusion']['beta_end']
        )
        self.diffusion_model.load_state_dict(diff_ckpt['model_state_dict'])
        self.diffusion_model.to(self.device)
        self.diffusion_model.eval()
        
        self.diffusion_norm_params = diff_ckpt['normalization_params']
        self.diffusion_config = diff_config
        
        print("Diffusion模型加载完成 ✓")
    
    def predict_lstm(self, input_embeddings: np.ndarray, pred_len: int = 6) -> np.ndarray:
        """LSTM预测（短期6-12小时）
        
        Args:
            input_embeddings: (seq_len, 1024) 历史embedding
            pred_len: 预测长度
            
        Returns:
            predictions: (pred_len, 3) [lon, lat, wind]
        """
        # 转换为tensor
        input_tensor = torch.FloatTensor(input_embeddings).unsqueeze(0).to(self.device)
        
        # 预测
        with torch.no_grad():
            pred = self.lstm_model.predict(input_tensor, pred_len=pred_len)
        
        pred = pred.cpu().numpy()[0]
        
        # 反标准化
        pred = pred * self.lstm_norm_params['path_std'] + self.lstm_norm_params['path_mean']
        
        return pred
    
    def predict_diffusion(self, input_embeddings: np.ndarray, num_samples: int = 10) -> np.ndarray:
        """Diffusion预测（长期24小时，ensemble）
        
        Args:
            input_embeddings: (seq_len, 1024) 历史embedding
            num_samples: 生成样本数
            
        Returns:
            predictions: (num_samples, 24, 3) [lon, lat, wind]
        """
        # 展平条件
        condition = input_embeddings.flatten()
        condition_tensor = torch.FloatTensor(condition).unsqueeze(0).to(self.device)
        
        # 采样
        with torch.no_grad():
            samples = self.diffusion_model.sample(
                condition_tensor,
                num_samples=num_samples,
                method=self.diffusion_config['sampling']['method']
            )
        
        samples = samples.cpu().numpy()  # (num_samples, 1, 72)
        samples = samples[:, 0, :]  # (num_samples, 72)
        
        # 反标准化
        samples = samples * self.diffusion_norm_params['target_std'] + self.diffusion_norm_params['target_mean']
        
        # Reshape
        samples = samples.reshape(num_samples, 24, 3)
        
        return samples
    
    def predict_hybrid(self,
                      input_embeddings: np.ndarray,
                      history_paths: np.ndarray,
                      num_ensemble: int = 10) -> Dict:
        """混合预测（LSTM短期 + Diffusion长期）
        
        Args:
            input_embeddings: (seq_len, 1024) 历史embedding
            history_paths: (seq_len, 3) 历史路径
            num_ensemble: Ensemble数量
            
        Returns:
            结果字典，包含 'lstm_pred', 'diffusion_pred', 'history'
        """
        # LSTM预测（6-12小时）
        lstm_pred = self.predict_lstm(input_embeddings, pred_len=6)
        
        # Diffusion预测（24小时）
        diffusion_pred = self.predict_diffusion(input_embeddings, num_samples=num_ensemble)
        
        results = {
            'history': history_paths,
            'lstm_prediction': lstm_pred,
            'diffusion_predictions': diffusion_pred,
            'diffusion_mean': np.mean(diffusion_pred, axis=0),
            'diffusion_std': np.std(diffusion_pred, axis=0)
        }
        
        return results


def visualize_prediction(results: Dict,
                        ground_truth: Optional[np.ndarray] = None,
                        save_dir: Optional[str] = None,
                        typhoon_id: str = "Unknown"):
    """可视化预测结果
    
    Args:
        results: 预测结果字典
        ground_truth: 真实路径 (T, 3)
        save_dir: 保存目录
        typhoon_id: 台风ID
    """
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    
    history = results['history']
    lstm_pred = results['lstm_prediction']
    diffusion_mean = results['diffusion_mean']
    diffusion_preds = results['diffusion_predictions']
    
    # 1. LSTM预测图
    if ground_truth is not None and len(ground_truth) >= 6:
        lstm_gt = ground_truth[:6]
        save_path = str(save_dir / f'{typhoon_id}_lstm_prediction.png') if save_dir else None
        
        plot_track_prediction(
            history[:, 0], history[:, 1],
            lstm_pred[:, 0], lstm_pred[:, 1],
            lstm_gt[:, 0], lstm_gt[:, 1],
            save_path=save_path,
            title=f"{typhoon_id} - LSTM短期预测（6小时）"
        )
    
    # 2. Diffusion Ensemble预测图
    if ground_truth is not None and len(ground_truth) >= 24:
        diff_gt = ground_truth[:24]
        save_path = str(save_dir / f'{typhoon_id}_diffusion_ensemble.png') if save_dir else None
        
        plot_ensemble_prediction(
            history[:, 0], history[:, 1],
            diffusion_preds[:, :, 0], diffusion_preds[:, :, 1],
            diff_gt[:, 0], diff_gt[:, 1],
            save_path=save_path,
            title=f"{typhoon_id} - Diffusion长期预测（24小时）"
        )
    
    # 3. 风速预测对比
    if ground_truth is not None:
        save_path = str(save_dir / f'{typhoon_id}_wind_comparison.png') if save_dir else None
        
        plt.figure(figsize=(14, 6))
        
        # LSTM风速
        plt.subplot(1, 2, 1)
        if len(ground_truth) >= 6:
            timesteps = np.arange(1, 7)
            plt.plot(timesteps, ground_truth[:6, 2], 'g-o', label='真实', linewidth=2, markersize=6)
            plt.plot(timesteps, lstm_pred[:, 2], 'r--s', label='LSTM预测', linewidth=2, markersize=6)
            plt.xlabel('时间步（6小时）', fontsize=12)
            plt.ylabel('风速 (m/s)', fontsize=12)
            plt.title('LSTM风速预测', fontsize=14, fontweight='bold')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # Diffusion风速
        plt.subplot(1, 2, 2)
        if len(ground_truth) >= 24:
            timesteps = np.arange(1, 25)
            plt.plot(timesteps, ground_truth[:24, 2], 'g-o', label='真实', linewidth=2, markersize=4)
            
            # Ensemble成员
            for i in range(min(5, len(diffusion_preds))):
                if i == 0:
                    plt.plot(timesteps, diffusion_preds[i, :, 2], 'r--', alpha=0.3, linewidth=1, label='Ensemble成员')
                else:
                    plt.plot(timesteps, diffusion_preds[i, :, 2], 'r--', alpha=0.3, linewidth=1)
            
            # 均值
            plt.plot(timesteps, diffusion_mean[:, 2], 'r-s', label='Ensemble均值', linewidth=2, markersize=4)
            
            plt.xlabel('时间步（6小时）', fontsize=12)
            plt.ylabel('风速 (m/s)', fontsize=12)
            plt.title('Diffusion风速预测', fontsize=14, fontweight='bold')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"风速对比图已保存: {save_path}")
        else:
            plt.show()
        
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='台风路径预测推理')
    parser.add_argument('--lstm-checkpoint', type=str, default='checkpoints/lstm/best_model.pth',
                       help='LSTM模型检查点')
    parser.add_argument('--diffusion-checkpoint', type=str, default='checkpoints/diffusion/best_model.pth',
                       help='Diffusion模型检查点')
    parser.add_argument('--test-data', type=str, default='data/lstm_sequences.pkl',
                       help='测试数据路径')
    parser.add_argument('--num-samples', type=int, default=5,
                       help='测试样本数')
    parser.add_argument('--num-ensemble', type=int, default=10,
                       help='Ensemble数量')
    parser.add_argument('--output-dir', type=str, default='outputs/predictions',
                       help='输出目录')
    parser.add_argument('--device', type=str, default='cuda',
                       help='设备')
    args = parser.parse_args()
    
    print("=" * 60)
    print("台风路径预测推理")
    print("=" * 60)
    
    # 创建预测器
    predictor = TyphoonPredictor(
        lstm_checkpoint=args.lstm_checkpoint,
        diffusion_checkpoint=args.diffusion_checkpoint,
        device=args.device
    )
    
    # 加载测试数据
    print(f"\n加载测试数据: {args.test_data}")
    test_sequences = load_pickle(args.test_data)
    
    # 选择样本
    num_samples = min(args.num_samples, len(test_sequences))
    sample_indices = np.random.choice(len(test_sequences), num_samples, replace=False)
    
    print(f"选择 {num_samples} 个样本进行预测\n")
    
    # 预测
    output_dir = Path(args.output_dir)
    
    for idx in sample_indices:
        sample = test_sequences[idx]
        
        # 提取数据
        input_emb = sample['input_embeddings']  # (6, 1024)
        target_path = sample['target_paths']  # (6, 3) for LSTM or (24, 3) for diffusion
        typhoon_id = sample.get('typhoon_id', f'Sample_{idx}')
        
        # 构造历史路径（这里我们需要从数据中获取，简化起见使用模拟数据）
        # 实际应用中需要保存历史路径
        history_paths = np.random.randn(6, 3)  # 占位符
        
        print(f"预测台风: {typhoon_id}")
        
        # 混合预测
        results = predictor.predict_hybrid(
            input_emb,
            history_paths,
            num_ensemble=args.num_ensemble
        )
        
        # 可视化
        visualize_prediction(
            results,
            ground_truth=target_path,
            save_dir=str(output_dir),
            typhoon_id=typhoon_id
        )
        
        print(f"  ✓ 预测完成，结果已保存到: {output_dir}\n")
    
    print("=" * 60)
    print("推理完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()

