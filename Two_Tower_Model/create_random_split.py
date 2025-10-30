"""
创建随机划分的数据集 - 混合所有年份
"""
import os
import json
import numpy as np
from sklearn.model_selection import train_test_split

# 读取所有样本
all_samples = []
for year in [2018, 2019, 2020, 2021]:
    cache_dir = f"./data_cache/year_{year}"
    if os.path.exists(cache_dir):
        files = [f for f in os.listdir(cache_dir) if f.endswith('.npz')]
        for f in files:
            all_samples.append(os.path.join(cache_dir, f))

print(f"Total samples: {len(all_samples)}")

# 80/20随机划分
train_files, test_files = train_test_split(
    all_samples, 
    test_size=0.2, 
    random_state=42,
    shuffle=True
)

print(f"Train: {len(train_files)}, Test: {len(test_files)}")

# 保存划分
split_info = {
    'train': train_files,
    'test': test_files
}

with open('./data_cache/random_split.json', 'w') as f:
    json.dump(split_info, f)

print("Random split created: ./data_cache/random_split.json")
print("\nNow modify dataset_preloaded.py to use this split!")

