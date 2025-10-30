"""
模块2: 构建训练序列
功能：
- 读取embedding序列
- 使用滑动窗口构建训练样本
  * LSTM: 过去6步 → 未来6步
  * Diffusion: 过去6步 → 未来24步
- 保存为 lstm_sequences.pkl 和 diffusion_sequences.pkl
"""

import numpy as np
import argparse
from typing import List, Dict, Tuple
from pathlib import Path

from utils.data_utils import load_pickle, save_pickle, load_yaml_config, set_seed


def sliding_window_sequences(embeddings: np.ndarray,
                             paths: np.ndarray,
                             input_length: int,
                             output_length: int,
                             stride: int = 1) -> List[Dict]:
    """使用滑动窗口创建序列
    
    Args:
        embeddings: Embedding数组 (T, 1024)
        paths: 路径数组 (T, 3)
        input_length: 输入序列长度
        output_length: 输出序列长度
        stride: 滑动步长
        
    Returns:
        序列列表，每个元素包含 'input_embeddings' 和 'target_paths'
    """
    sequences = []
    total_length = input_length + output_length
    
    for i in range(0, len(embeddings) - total_length + 1, stride):
        # 输入embeddings
        input_emb = embeddings[i:i+input_length]
        
        # 目标路径
        target_path = paths[i+input_length:i+total_length]
        
        sequences.append({
            'input_embeddings': input_emb,
            'target_paths': target_path
        })
    
    return sequences


def build_lstm_sequences(embedding_sequences: Dict[str, Dict],
                        input_length: int = 6,
                        output_length: int = 6,
                        stride: int = 1) -> List[Dict]:
    """构建LSTM训练序列
    
    Args:
        embedding_sequences: 从extract_embeddings.py得到的数据
        input_length: 输入序列长度
        output_length: 输出序列长度  
        stride: 滑动步长
        
    Returns:
        LSTM训练序列列表
    """
    all_sequences = []
    
    for typhoon_id, data in embedding_sequences.items():
        embeddings = data['embeddings']
        paths = data['paths']
        
        # 创建滑动窗口序列
        sequences = sliding_window_sequences(
            embeddings, paths, input_length, output_length, stride
        )
        
        # 添加台风ID信息
        for seq in sequences:
            seq['typhoon_id'] = typhoon_id
        
        all_sequences.extend(sequences)
    
    return all_sequences


def build_diffusion_sequences(embedding_sequences: Dict[str, Dict],
                              input_length: int = 6,
                              output_length: int = 24,
                              stride: int = 1) -> List[Dict]:
    """构建Diffusion训练序列
    
    Args:
        embedding_sequences: 从extract_embeddings.py得到的数据
        input_length: 输入序列长度
        output_length: 输出序列长度
        stride: 滑动步长
        
    Returns:
        Diffusion训练序列列表（展平格式）
    """
    all_sequences = []
    
    for typhoon_id, data in embedding_sequences.items():
        embeddings = data['embeddings']
        paths = data['paths']
        
        # 创建滑动窗口序列
        sequences = sliding_window_sequences(
            embeddings, paths, input_length, output_length, stride
        )
        
        # 转换为Diffusion格式（展平）
        for seq in sequences:
            # 条件：展平历史embeddings (6, 1024) -> (6144,)
            condition = seq['input_embeddings'].flatten()
            
            # 目标：展平未来路径 (24, 3) -> (72,)
            target = seq['target_paths'].flatten()
            
            all_sequences.append({
                'condition': condition,
                'target': target,
                'typhoon_id': typhoon_id
            })
    
    return all_sequences


def analyze_sequences(sequences: List[Dict], name: str = "序列") -> None:
    """分析并打印序列统计信息
    
    Args:
        sequences: 序列列表
        name: 序列名称
    """
    print(f"\n{name}统计:")
    print("-" * 60)
    print(f"  总序列数: {len(sequences)}")
    
    if not sequences:
        return
    
    # 检查第一个序列的键
    first_seq = sequences[0]
    print(f"  序列键: {list(first_seq.keys())}")
    
    # 分析形状
    for key in first_seq.keys():
        if isinstance(first_seq[key], np.ndarray):
            print(f"  {key} 形状: {first_seq[key].shape}")
            print(f"    - 均值: {first_seq[key].mean():.4f}")
            print(f"    - 标准差: {first_seq[key].std():.4f}")
            print(f"    - 范围: [{first_seq[key].min():.4f}, {first_seq[key].max():.4f}]")
    
    # 台风分布
    if 'typhoon_id' in first_seq:
        typhoon_ids = [s['typhoon_id'] for s in sequences]
        unique_typhoons = set(typhoon_ids)
        print(f"  唯一台风数: {len(unique_typhoons)}")
        
        # 每个台风的序列数
        from collections import Counter
        typhoon_counts = Counter(typhoon_ids)
        print(f"  每台风平均序列数: {np.mean(list(typhoon_counts.values())):.1f}")
        print(f"  最多序列台风: {max(typhoon_counts.items(), key=lambda x: x[1])}")
        print(f"  最少序列台风: {min(typhoon_counts.items(), key=lambda x: x[1])}")


def validate_sequences(sequences: List[Dict], sequence_type: str) -> bool:
    """验证序列数据
    
    Args:
        sequences: 序列列表
        sequence_type: 序列类型 ('lstm' 或 'diffusion')
        
    Returns:
        是否有效
    """
    if not sequences:
        print(f"错误: {sequence_type}序列为空")
        return False
    
    if sequence_type == 'lstm':
        required_keys = ['input_embeddings', 'target_paths']
        expected_shapes = {
            'input_embeddings': (6, 1024),
            'target_paths': (6, 3)
        }
    elif sequence_type == 'diffusion':
        required_keys = ['condition', 'target']
        expected_shapes = {
            'condition': (6144,),
            'target': (72,)
        }
    else:
        print(f"未知序列类型: {sequence_type}")
        return False
    
    # 检查第一个序列
    first_seq = sequences[0]
    
    for key in required_keys:
        if key not in first_seq:
            print(f"错误: 缺少键 '{key}'")
            return False
        
        if first_seq[key].shape != expected_shapes[key]:
            print(f"错误: '{key}' 形状不匹配")
            print(f"  期望: {expected_shapes[key]}")
            print(f"  实际: {first_seq[key].shape}")
            return False
    
    # 检查数据有效性
    for key in required_keys:
        data = first_seq[key]
        if np.isnan(data).any():
            print(f"警告: '{key}' 包含NaN值")
        if np.isinf(data).any():
            print(f"警告: '{key}' 包含Inf值")
    
    print(f"{sequence_type.upper()}序列验证通过 ✓")
    return True


def main():
    parser = argparse.ArgumentParser(description='构建训练序列')
    parser.add_argument('--embeddings', type=str, default='data/embeddings_sequences.pkl',
                       help='Embedding序列文件路径')
    parser.add_argument('--lstm-output', type=str, default='data/lstm_sequences.pkl',
                       help='LSTM序列输出路径')
    parser.add_argument('--diffusion-output', type=str, default='data/diffusion_sequences.pkl',
                       help='Diffusion序列输出路径')
    parser.add_argument('--lstm-config', type=str, default='configs/lstm_config.yaml',
                       help='LSTM配置文件')
    parser.add_argument('--diffusion-config', type=str, default='configs/diffusion_config.yaml',
                       help='Diffusion配置文件')
    parser.add_argument('--stride', type=int, default=1,
                       help='滑动窗口步长')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(42)
    
    print("=" * 60)
    print("模块2: 构建训练序列")
    print("=" * 60)
    
    # 加载embedding序列
    print(f"\n加载embedding序列: {args.embeddings}")
    
    if not Path(args.embeddings).exists():
        print(f"错误: 文件不存在: {args.embeddings}")
        print("请先运行 extract_embeddings.py")
        return
    
    embedding_sequences = load_pickle(args.embeddings)
    print(f"加载了 {len(embedding_sequences)} 个台风的embedding序列")
    
    # 加载配置
    lstm_config = load_yaml_config(args.lstm_config)
    diffusion_config = load_yaml_config(args.diffusion_config)
    
    # 构建LSTM序列
    print("\n" + "=" * 60)
    print("构建LSTM序列")
    print("=" * 60)
    
    lstm_input_len = lstm_config['data']['sequence_length']
    lstm_output_len = lstm_config['data']['prediction_length']
    
    print(f"输入长度: {lstm_input_len}, 输出长度: {lstm_output_len}, 步长: {args.stride}")
    
    lstm_sequences = build_lstm_sequences(
        embedding_sequences,
        input_length=lstm_input_len,
        output_length=lstm_output_len,
        stride=args.stride
    )
    
    # 分析和验证
    analyze_sequences(lstm_sequences, "LSTM序列")
    validate_sequences(lstm_sequences, 'lstm')
    
    # 保存
    save_pickle(lstm_sequences, args.lstm_output)
    print(f"\nLSTM序列已保存到: {args.lstm_output}")
    
    # 构建Diffusion序列
    print("\n" + "=" * 60)
    print("构建Diffusion序列")
    print("=" * 60)
    
    diffusion_input_len = diffusion_config['data']['sequence_length']
    diffusion_output_len = diffusion_config['data']['prediction_length']
    
    print(f"输入长度: {diffusion_input_len}, 输出长度: {diffusion_output_len}, 步长: {args.stride}")
    
    diffusion_sequences = build_diffusion_sequences(
        embedding_sequences,
        input_length=diffusion_input_len,
        output_length=diffusion_output_len,
        stride=args.stride
    )
    
    # 分析和验证
    analyze_sequences(diffusion_sequences, "Diffusion序列")
    validate_sequences(diffusion_sequences, 'diffusion')
    
    # 保存
    save_pickle(diffusion_sequences, args.diffusion_output)
    print(f"\nDiffusion序列已保存到: {args.diffusion_output}")
    
    # 总结
    print("\n" + "=" * 60)
    print("构建完成!")
    print("=" * 60)
    print(f"LSTM序列数: {len(lstm_sequences)}")
    print(f"Diffusion序列数: {len(diffusion_sequences)}")
    print("\n可以开始训练了!")
    print("  - 训练LSTM: python train_lstm.py")
    print("  - 训练Diffusion: python train_diffusion.py")


if __name__ == '__main__':
    main()

