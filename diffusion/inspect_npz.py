"""检查NPZ文件内容"""
import numpy as np
from pathlib import Path

# 检查第一个NPZ文件
npz_file = Path("C:/Users/fyp/Desktop/FYP/Two_Tower_Model/data_cache/year_2018/sample_0.npz")

if npz_file.exists():
    print(f"检查文件: {npz_file}")
    print("=" * 60)
    
    data = np.load(npz_file)
    
    print("\n文件中的键:")
    for key in data.files:
        print(f"  {key}: shape={data[key].shape if hasattr(data[key], 'shape') else 'N/A'}, "
              f"dtype={data[key].dtype if hasattr(data[key], 'dtype') else type(data[key])}")
    
    print("\n数据内容:")
    for key in data.files:
        val = data[key]
        if hasattr(val, 'shape'):
            if val.shape == () or (len(val.shape) == 1 and val.shape[0] == 1):
                # 标量或单元素
                print(f"  {key} = {val}")
            else:
                print(f"  {key}: shape={val.shape}, min={val.min():.3f}, max={val.max():.3f}")
        else:
            print(f"  {key} = {val}")
    
    data.close()
else:
    print(f"文件不存在: {npz_file}")

