"""
评估脚本
功能：
- 在测试集上评估模型性能
- 计算各种指标（Track Error, Wind MAE, CRPS等）
- 生成评估报告和可视化
"""

import torch
import numpy as np
import pandas as pd
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm

from models.lstm_predictor import LSTMPredictor
from models.diffusion_predictor import DiffusionPredictor
from utils.data_utils import load_yaml_config, load_pickle
from utils.metrics import (
    calculate_metrics, print_metrics,
    calculate_track_error, calculate_wind_mae,
    calculate_crps, calculate_rmse, calculate_mae
)
from utils.visualization import plot_error_curves


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, checkpoint_path: str, model_type: str, device: str = 'cuda'):
        """
        Args:
            checkpoint_path: 模型检查点路径
            model_type: 模型类型 ('lstm' 或 'diffusion')
            device: 设备
        """
        self.model_type = model_type
        self.device = device
        
        if device == 'cuda' and not torch.cuda.is_available():
            self.device = 'cpu'
            print("CUDA不可用，使用CPU")
        
        # 加载检查点
        print(f"加载{model_type.upper()}模型...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.config = checkpoint['config']
        self.norm_params = checkpoint['normalization_params']
        
        # 构建模型
        if model_type == 'lstm':
            self.model = LSTMPredictor(
                input_dim=self.config['model']['input_dim'],
                hidden_dim=self.config['model']['hidden_dim'],
                num_layers=self.config['model']['num_layers'],
                output_dim=self.config['model']['output_dim'],
                dropout=self.config['model']['dropout'],
                use_attention=self.config['model']['use_attention']
            )
        elif model_type == 'diffusion':
            self.model = DiffusionPredictor(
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
        else:
            raise ValueError(f"未知模型类型: {model_type}")
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"{model_type.upper()}模型加载完成 ✓")
    
    def denormalize(self, x: np.ndarray) -> np.ndarray:
        """反标准化"""
        if self.model_type == 'lstm':
            return x * self.norm_params['path_std'] + self.norm_params['path_mean']
        else:
            return x * self.norm_params['target_std'] + self.norm_params['target_mean']
    
    def evaluate_lstm(self, test_sequences: List[Dict]) -> Dict:
        """评估LSTM模型
        
        Args:
            test_sequences: 测试序列列表
            
        Returns:
            评估指标字典
        """
        all_predictions = []
        all_targets = []
        
        print("评估LSTM模型...")
        
        for seq in tqdm(test_sequences):
            input_emb = seq['input_embeddings']
            target_path = seq['target_paths']
            
            # 转换为tensor
            input_tensor = torch.FloatTensor(input_emb).unsqueeze(0).to(self.device)
            
            # 预测
            with torch.no_grad():
                # 标准化target用于计算
                target_normalized = (target_path - self.norm_params['path_mean']) / self.norm_params['path_std']
                target_tensor = torch.FloatTensor(target_normalized).unsqueeze(0).to(self.device)
                
                pred = self.model.predict(input_tensor, pred_len=target_path.shape[0])
            
            all_predictions.append(pred.cpu().numpy()[0])
            all_targets.append(target_normalized)
        
        # 合并
        predictions = np.array(all_predictions)
        targets = np.array(all_targets)
        
        # 计算指标
        metrics = calculate_metrics(predictions, targets, denormalize_fn=self.denormalize)
        
        return metrics
    
    def evaluate_diffusion(self, test_sequences: List[Dict], num_samples: int = 10) -> Dict:
        """评估Diffusion模型
        
        Args:
            test_sequences: 测试序列列表
            num_samples: Ensemble样本数
            
        Returns:
            评估指标字典
        """
        all_predictions = []
        all_targets = []
        
        print(f"评估Diffusion模型（Ensemble: {num_samples}）...")
        
        for seq in tqdm(test_sequences):
            condition = seq['condition']
            target = seq['target']
            
            # 转换为tensor
            condition_tensor = torch.FloatTensor(condition).unsqueeze(0).to(self.device)
            
            # 采样
            with torch.no_grad():
                samples = self.model.sample(
                    condition_tensor,
                    num_samples=num_samples,
                    method=self.config['sampling']['method']
                )
            
            samples = samples.cpu().numpy()[:, 0, :]  # (num_samples, D)
            
            all_predictions.append(samples)
            all_targets.append(target)
        
        # 合并
        predictions = np.array(all_predictions)  # (N, num_samples, D)
        predictions = predictions.transpose(1, 0, 2)  # (num_samples, N, D)
        targets = np.array(all_targets)  # (N, D)
        
        # Reshape
        predictions = predictions.reshape(num_samples, -1, 24, 3)
        targets = targets.reshape(-1, 24, 3)
        
        # 计算指标
        metrics = calculate_metrics(predictions, targets, denormalize_fn=self.denormalize)
        
        return metrics


def compare_models(lstm_metrics: Dict, diffusion_metrics: Dict, save_path: Optional[str] = None):
    """比较两个模型
    
    Args:
        lstm_metrics: LSTM指标
        diffusion_metrics: Diffusion指标
        save_path: 保存路径
    """
    print("\n" + "=" * 60)
    print("模型对比")
    print("=" * 60)
    
    # 创建对比表
    comparison = {
        '指标': [],
        'LSTM': [],
        'Diffusion': []
    }
    
    # 共同指标
    common_metrics = ['track_error_mean', 'track_error_std', 'wind_mae']
    
    for metric in common_metrics:
        if metric in lstm_metrics and metric in diffusion_metrics:
            comparison['指标'].append(metric)
            comparison['LSTM'].append(f"{lstm_metrics[metric]:.4f}")
            comparison['Diffusion'].append(f"{diffusion_metrics[metric]:.4f}")
    
    # Diffusion特有指标
    if 'crps' in diffusion_metrics:
        comparison['指标'].append('crps')
        comparison['LSTM'].append('N/A')
        comparison['Diffusion'].append(f"{diffusion_metrics['crps']:.4f}")
    
    if 'ensemble_spread' in diffusion_metrics:
        comparison['指标'].append('ensemble_spread')
        comparison['LSTM'].append('N/A')
        comparison['Diffusion'].append(f"{diffusion_metrics['ensemble_spread']:.4f}")
    
    # 打印表格
    df = pd.DataFrame(comparison)
    print(df.to_string(index=False))
    
    # 保存
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"\n对比结果已保存到: {save_path}")
    
    # 绘制误差曲线对比
    if 'timestep_errors' in lstm_metrics and 'timestep_errors' in diffusion_metrics:
        # 调整长度（LSTM是6步，Diffusion是24步）
        lstm_errors = lstm_metrics['timestep_errors']
        diff_errors = diffusion_metrics['timestep_errors']
        
        # 只比较前6步
        if len(diff_errors) >= len(lstm_errors):
            plot_errors = np.array([
                lstm_errors,
                diff_errors[:len(lstm_errors)]
            ])
            
            save_path_fig = save_path.replace('.csv', '_errors.png') if save_path else None
            
            plot_error_curves(
                plot_errors,
                save_path=save_path_fig,
                labels=['LSTM (6步)', 'Diffusion (前6步)'],
                title='预测误差对比'
            )


def generate_report(metrics: Dict, model_type: str, output_dir: str):
    """生成评估报告
    
    Args:
        metrics: 评估指标
        model_type: 模型类型
        output_dir: 输出目录
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建报告
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append(f"{model_type.upper()} 模型评估报告")
    report_lines.append("=" * 60)
    report_lines.append("")
    
    # 基本指标
    report_lines.append("基本指标:")
    report_lines.append("-" * 60)
    for key, value in metrics.items():
        if key != 'timestep_errors' and isinstance(value, (int, float, np.number)):
            report_lines.append(f"  {key}: {value:.4f}")
    
    report_lines.append("")
    
    # 时间步误差
    if 'timestep_errors' in metrics:
        report_lines.append("各时间步误差 (km):")
        report_lines.append("-" * 60)
        for i, err in enumerate(metrics['timestep_errors']):
            report_lines.append(f"  步骤 {i+1}: {err:.2f}")
    
    report_lines.append("")
    report_lines.append("=" * 60)
    
    # 保存报告
    report_path = output_dir / f'{model_type}_evaluation_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"\n评估报告已保存到: {report_path}")
    
    # 打印报告
    print('\n'.join(report_lines))


def main():
    parser = argparse.ArgumentParser(description='模型评估')
    parser.add_argument('--model-type', type=str, choices=['lstm', 'diffusion', 'both'], default='both',
                       help='评估的模型类型')
    parser.add_argument('--lstm-checkpoint', type=str, default='checkpoints/lstm/best_model.pth',
                       help='LSTM模型检查点')
    parser.add_argument('--diffusion-checkpoint', type=str, default='checkpoints/diffusion/best_model.pth',
                       help='Diffusion模型检查点')
    parser.add_argument('--lstm-data', type=str, default='data/lstm_sequences.pkl',
                       help='LSTM测试数据')
    parser.add_argument('--diffusion-data', type=str, default='data/diffusion_sequences.pkl',
                       help='Diffusion测试数据')
    parser.add_argument('--num-ensemble', type=int, default=10,
                       help='Diffusion ensemble数量')
    parser.add_argument('--output-dir', type=str, default='outputs/evaluation',
                       help='输出目录')
    parser.add_argument('--device', type=str, default='cuda',
                       help='设备')
    args = parser.parse_args()
    
    print("=" * 60)
    print("模型评估")
    print("=" * 60)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    lstm_metrics = None
    diffusion_metrics = None
    
    # 评估LSTM
    if args.model_type in ['lstm', 'both']:
        if Path(args.lstm_checkpoint).exists() and Path(args.lstm_data).exists():
            evaluator = ModelEvaluator(args.lstm_checkpoint, 'lstm', args.device)
            
            # 加载测试数据
            test_sequences = load_pickle(args.lstm_data)
            
            # 划分测试集（使用后20%）
            n_train = int(len(test_sequences) * 0.8)
            n_val = int(len(test_sequences) * 0.1)
            test_seqs = test_sequences[n_train + n_val:]
            
            print(f"测试集样本数: {len(test_seqs)}")
            
            # 评估
            lstm_metrics = evaluator.evaluate_lstm(test_seqs)
            
            # 生成报告
            generate_report(lstm_metrics, 'lstm', str(output_dir))
        else:
            print(f"警告: LSTM模型或数据不存在，跳过评估")
    
    # 评估Diffusion
    if args.model_type in ['diffusion', 'both']:
        if Path(args.diffusion_checkpoint).exists() and Path(args.diffusion_data).exists():
            evaluator = ModelEvaluator(args.diffusion_checkpoint, 'diffusion', args.device)
            
            # 加载测试数据
            test_sequences = load_pickle(args.diffusion_data)
            
            # 划分测试集
            n_train = int(len(test_sequences) * 0.8)
            n_val = int(len(test_sequences) * 0.1)
            test_seqs = test_sequences[n_train + n_val:]
            
            print(f"测试集样本数: {len(test_seqs)}")
            
            # 评估
            diffusion_metrics = evaluator.evaluate_diffusion(test_seqs, num_samples=args.num_ensemble)
            
            # 生成报告
            generate_report(diffusion_metrics, 'diffusion', str(output_dir))
        else:
            print(f"警告: Diffusion模型或数据不存在，跳过评估")
    
    # 模型对比
    if lstm_metrics and diffusion_metrics:
        compare_models(
            lstm_metrics, diffusion_metrics,
            save_path=str(output_dir / 'model_comparison.csv')
        )
    
    print("\n" + "=" * 60)
    print("评估完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()

