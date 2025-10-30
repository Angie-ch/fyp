"""
直接从NPZ数据和CSV轨迹构建训练序列
不需要双塔模型，直接使用已有的融合数据
"""
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

from utils.data_utils import save_pickle

print("=" * 70)
print("📦 从真实数据提取序列")
print("=" * 70)

# 配置
DATA_CACHE_DIR = Path("C:/Users/fyp/Desktop/FYP/Two_Tower_Model/data_cache")
TRACKS_CSV = Path("D:/ibtracs/processed_typhoon_tracks.csv")
OUTPUT_PKL = Path("data/real_data_sequences.pkl")

# 1. 加载台风轨迹CSV
print("\n📊 步骤1: 加载台风轨迹数据...")
tracks_df = pd.read_csv(TRACKS_CSV)
print(f"   总记录数: {len(tracks_df)}")
print(f"   列名: {list(tracks_df.columns)}")
print(f"   前3行:")
print(tracks_df.head(3))

# 按台风ID分组
typhoon_groups = tracks_df.groupby('typhoon_id')
print(f"   唯一台风数: {len(typhoon_groups)}")

# 2. 加载NPZ文件并匹配轨迹
print("\n📦 步骤2: 加载NPZ文件...")

# 获取所有NPZ文件
npz_files = []
for year_dir in DATA_CACHE_DIR.glob("year_*"):
    npz_files.extend(list(year_dir.glob("*.npz")))

print(f"   找到 {len(npz_files)} 个NPZ文件")

# 3. 组织数据
print("\n🔗 步骤3: 匹配NPZ和轨迹数据...")

typhoon_data = defaultdict(list)
processed_count = 0
matched_count = 0

for npz_file in tqdm(npz_files[:1000], desc="处理NPZ文件"):  # 先处理前1000个文件测试
    try:
        # 加载NPZ
        data = np.load(npz_file)
        
        # 获取数据
        if 'data' in data:
            image_data = data['data']
        elif 'image' in data:
            image_data = data['image']
        else:
            image_data = data[list(data.keys())[0]]
        
        # 从文件名提取信息
        # 文件名格式: sample_X.npz
        filename = npz_file.stem
        
        # 尝试从数据的metadata获取信息
        metadata_found = False
        typhoon_id = None
        timestamp = None
        
        # 检查NPZ中是否有metadata
        for key in data.files:
            if 'typhoon_id' in key.lower() or 'tid' in key.lower():
                typhoon_id = str(data[key])
                metadata_found = True
            if 'time' in key.lower() or 'timestamp' in key.lower():
                timestamp = str(data[key])
        
        # 如果没有metadata，使用文件索引匹配（这里需要根据实际情况调整）
        if not metadata_found:
            # 先跳过没有metadata的文件
            continue
        
        # 查找对应的轨迹数据
        if typhoon_id and typhoon_id in typhoon_groups.groups:
            typhoon_tracks = typhoon_groups.get_group(typhoon_id)
            
            # 如果有时间戳，精确匹配
            if timestamp:
                match = typhoon_tracks[typhoon_tracks['time'] == timestamp]
                if not match.empty:
                    row = match.iloc[0]
                    typhoon_data[typhoon_id].append({
                        'image': image_data,
                        'lon': float(row['lon']),
                        'lat': float(row['lat']),
                        'wind': float(row['wind']),
                        'time': timestamp
                    })
                    matched_count += 1
            else:
                # 如果没有时间戳，使用索引匹配第一条
                if len(typhoon_tracks) > 0:
                    row = typhoon_tracks.iloc[0]
                    typhoon_data[typhoon_id].append({
                        'image': image_data,
                        'lon': float(row['lon']),
                        'lat': float(row['lat']),
                        'wind': float(row['wind']),
                        'time': str(row['time'])
                    })
                    matched_count += 1
        
        processed_count += 1
        
    except Exception as e:
        # print(f"处理 {npz_file} 时出错: {e}")
        continue

print(f"\n   处理了 {processed_count} 个文件")
print(f"   成功匹配 {matched_count} 条数据")
print(f"   找到 {len(typhoon_data)} 个台风的数据")

# 4. 创建时间序列
print("\n⏰ 步骤4: 构建时间序列...")

sequences = {}
for typhoon_id, data_list in typhoon_data.items():
    if len(data_list) < 10:  # 过滤太短的序列
        continue
    
    # 按时间排序
    data_list = sorted(data_list, key=lambda x: x['time'])
    
    # 提取数据
    images = np.array([d['image'] for d in data_list])
    paths = np.array([[d['lon'], d['lat'], d['wind']] for d in data_list])
    timestamps = [d['time'] for d in data_list]
    
    sequences[typhoon_id] = {
        'images': images.astype(np.float32),
        'paths': paths.astype(np.float32),
        'timestamps': timestamps
    }

print(f"   最终序列数: {len(sequences)}")

# 显示统计
if sequences:
    seq_lengths = [len(s['paths']) for s in sequences.values()]
    print(f"   序列长度: min={min(seq_lengths)}, max={max(seq_lengths)}, mean={np.mean(seq_lengths):.1f}")

# 5. 保存
print("\n💾 步骤5: 保存数据...")
OUTPUT_PKL.parent.mkdir(parents=True, exist_ok=True)
save_pickle(sequences, str(OUTPUT_PKL))

print("\n" + "=" * 70)
print("✅ 数据提取完成！")
print("=" * 70)
print(f"\n保存的文件: {OUTPUT_PKL}")
print(f"台风数量: {len(sequences)}")

if sequences:
    print("\n示例台风:")
    for i, (tid, data) in enumerate(list(sequences.items())[:3]):
        print(f"  {tid}: {len(data['paths'])} 个时间步")
        print(f"    图像形状: {data['images'][0].shape}")
        print(f"    路径范围: lon=[{data['paths'][:, 0].min():.1f}, {data['paths'][:, 0].max():.1f}], "
              f"lat=[{data['paths'][:, 1].min():.1f}, {data['paths'][:, 1].max():.1f}], "
              f"wind=[{data['paths'][:, 2].min():.1f}, {data['paths'][:, 2].max():.1f}]")

print("\n下一步: 由于NPZ文件缺少metadata，我们使用简化方案")
print("建议: 使用示例数据先测试完整流程，或者手动添加NPZ-CSV匹配逻辑")

