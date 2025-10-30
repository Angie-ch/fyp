"""
直接从NPZ文件提取完整数据
NPZ文件已包含: image, sequence, typhoon_id, typhoon_name, year, time
"""
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

from utils.data_utils import save_pickle

print("=" * 70)
print("🚀 从NPZ文件提取台风数据")
print("=" * 70)

# 配置
DATA_CACHE_DIR = Path("C:/Users/fyp/Desktop/FYP/Two_Tower_Model/data_cache")
OUTPUT_PKL = Path("data/real_typhoon_sequences.pkl")

# 获取所有NPZ文件
print("\n📦 步骤1: 扫描NPZ文件...")
npz_files = []
for year_dir in DATA_CACHE_DIR.glob("year_*"):
    npz_files.extend(list(year_dir.glob("*.npz")))

print(f"   找到 {len(npz_files)} 个NPZ文件")

# 按台风ID组织数据
print("\n🔗 步骤2: 加载并组织数据...")

typhoon_samples = defaultdict(list)
total_loaded = 0
failed = 0

for npz_file in tqdm(npz_files, desc="加载NPZ"):
    try:
        data = np.load(npz_file)
        
        # 提取信息
        typhoon_id = str(data['typhoon_id'])
        typhoon_name = str(data['typhoon_name']) if 'typhoon_name' in data else ''
        year = int(data['year']) if 'year' in data else 0
        time_val = int(data['time']) if 'time' in data else 0
        
        image = data['image']  # (38, H, W)
        sequence = data['sequence']  # (seq_len, 3) [lon, lat, wind]
        
        typhoon_samples[typhoon_id].append({
            'image': image,
            'sequence': sequence,
            'typhoon_name': typhoon_name,
            'year': year,
            'time': time_val,
            'file': npz_file.name
        })
        
        total_loaded += 1
        data.close()
        
    except Exception as e:
        failed += 1
        # print(f"  加载失败 {npz_file.name}: {e}")

print(f"\n   成功加载: {total_loaded} 个文件")
print(f"   失败: {failed} 个文件")
print(f"   唯一台风数: {len(typhoon_samples)}")

# 整理为时间序列
print("\n⏰ 步骤3: 构建时间序列...")

final_sequences = {}

for typhoon_id, samples in typhoon_samples.items():
    # 按时间排序
    samples = sorted(samples, key=lambda x: x['time'])
    
    # 每个sample已经包含一个时间序列的sequence
    # 我们可以选择：
    # 1. 使用每个sample的sequence作为独立序列
    # 2. 或者拼接所有sequences（如果它们来自同一台风的不同时间段）
    
    # 这里我们采用方案1：每个NPZ sample就是一个独立的训练样本
    # 因为sequence已经包含了9个时间步的路径数据
    
    all_images = []
    all_sequences = []
    all_times = []
    
    for sample in samples:
        # 对于image，我们只使用第一个时间步的image作为该序列的特征
        # sequence包含9个时间步的[lon, lat, wind]
        all_images.append(sample['image'])
        all_sequences.append(sample['sequence'])
        all_times.append(sample['time'])
    
    if len(all_sequences) > 0:
        final_sequences[typhoon_id] = {
            'images': np.array(all_images),  # (N, 38, H, W)
            'sequences': np.array(all_sequences),  # (N, seq_len, 3)
            'times': all_times,
            'typhoon_name': samples[0]['typhoon_name'],
            'year': samples[0]['year']
        }

print(f"   最终台风数: {len(final_sequences)}")

# 统计信息
if final_sequences:
    total_samples = sum(len(s['sequences']) for s in final_sequences.values())
    seq_lengths = [s['sequences'].shape[1] for s in final_sequences.values() if len(s['sequences']) > 0]
    
    print(f"\n📊 数据统计:")
    print(f"   总样本数: {total_samples}")
    print(f"   序列长度: {seq_lengths[0]} 个时间步" if seq_lengths else "无数据")
    print(f"   图像形状: {list(final_sequences.values())[0]['images'][0].shape}")
    
    # 显示前几个台风
    print(f"\n📝 示例台风:")
    for i, (tid, data) in enumerate(list(final_sequences.items())[:5]):
        n_samples = len(data['sequences'])
        print(f"   {i+1}. {tid} ({data['typhoon_name']}, {data['year']}): {n_samples} 个样本")
        if n_samples > 0:
            seq = data['sequences'][0]
            print(f"      路径范围: lon=[{seq[:, 0].min():.1f}, {seq[:, 0].max():.1f}], "
                  f"lat=[{seq[:, 1].min():.1f}, {seq[:, 1].max():.1f}], "
                  f"wind=[{seq[:, 2].min():.1f}, {seq[:, 2].max():.1f}]")

# 保存
print(f"\n💾 步骤4: 保存数据...")
OUTPUT_PKL.parent.mkdir(parents=True, exist_ok=True)
save_pickle(final_sequences, str(OUTPUT_PKL))

print("\n" + "=" * 70)
print("✅ 数据提取完成！")
print("=" * 70)
print(f"\n保存位置: {OUTPUT_PKL}")
print(f"\n下一步: 使用这些数据训练模型")
print("  注意: 每个NPZ包含图像(38,64,64)和序列(9,3)")
print("  需要根据实际需求决定如何使用这些数据进行训练")

