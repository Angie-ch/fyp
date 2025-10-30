import xarray as xr
import numpy as np
from pathlib import Path
from tqdm import tqdm


def merge_era5_files(pl_file, sl_file, output_file):
    """
    合并气压层和单层 ERA5 数据
    
    Parameters:
    -----------
    pl_file : Path
        气压层文件 (era5_pl_*.nc)
    sl_file : Path
        单层文件 (era5_sl_*.nc)
    output_file : Path
        输出的合并文件
    """
    try:
        # 读取两个数据集
        ds_pl = xr.open_dataset(pl_file)
        ds_sl = xr.open_dataset(sl_file)
        
        # 检查时间维度是否匹配
        if not np.array_equal(ds_pl['valid_time'].values, ds_sl['valid_time'].values):
            print(f"⚠️ 时间维度不匹配: {pl_file.name} vs {sl_file.name}")
            ds_pl.close()
            ds_sl.close()
            return False
        
        # 检查空间维度是否匹配
        if not (np.array_equal(ds_pl['latitude'].values, ds_sl['latitude'].values) and
                np.array_equal(ds_pl['longitude'].values, ds_sl['longitude'].values)):
            print(f"⚠️ 空间维度不匹配: {pl_file.name} vs {sl_file.name}")
            ds_pl.close()
            ds_sl.close()
            return False
        
        # 合并数据集（保留所有变量）
        # 单层数据变量重命名以区分
        ds_sl_renamed = ds_sl.rename({
            'u10': 'u10m',
            'v10': 'v10m', 
            't2m': 't2m',
            'tcwv': 'tcwv',
            'sp': 'sp',
            'msl': 'msl'
        })
        
        # 合并两个数据集
        ds_merged = xr.merge([
            ds_pl,  # 气压层数据 (z, r, q, t, u, v, vo)
            ds_sl_renamed  # 单层数据
        ])
        
        # 添加全局属性
        ds_merged.attrs['description'] = 'Merged ERA5 pressure level and single level data'
        ds_merged.attrs['source_pl'] = pl_file.name
        ds_merged.attrs['source_sl'] = sl_file.name
        
        # 保存合并后的数据
        ds_merged.to_netcdf(output_file, engine='netcdf4')
        
        ds_pl.close()
        ds_sl.close()
        ds_merged.close()
        
        return True
        
    except Exception as e:
        print(f"❌ 合并失败 {pl_file.name}: {e}")
        return False


def batch_merge_era5_data(pl_dir, sl_dir, output_dir):
    """
    批量合并所有匹配的气压层和单层文件
    
    Parameters:
    -----------
    pl_dir : str or Path
        气压层数据目录 (包含 era5_pl_*.nc)
    sl_dir : str or Path  
        单层数据目录 (包含 era5_sl_*.nc)
    output_dir : str or Path
        输出目录
    """
    pl_dir = Path(pl_dir)
    sl_dir = Path(sl_dir)
    output_dir = Path(output_dir)
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 查找所有气压层文件
    pl_files = sorted(pl_dir.glob("era5_pl_*.nc"))
    
    if not pl_files:
        print(f"❌ 在 {pl_dir} 中未找到气压层文件")
        return
    
    print(f"📊 找到 {len(pl_files)} 个气压层文件")
    print(f"📁 输出目录: {output_dir.absolute()}\n")
    
    success_count = 0
    skip_count = 0
    error_count = 0
    
    for pl_file in tqdm(pl_files, desc="合并文件", unit="文件"):
        # 构造对应的单层文件名
        # era5_pl_20180606.nc -> era5_sl_20180606.nc
        sl_filename = pl_file.name.replace("era5_pl_", "era5_sl_")
        sl_file = sl_dir / sl_filename
        
        # 构造输出文件名
        # era5_pl_20180606.nc -> era5_merged_20180606.nc
        output_filename = pl_file.name.replace("era5_pl_", "era5_merged_")
        output_file = output_dir / output_filename
        
        # 检查单层文件是否存在
        if not sl_file.exists():
            tqdm.write(f"⚠️ 找不到对应的单层文件: {sl_filename}")
            error_count += 1
            continue
        
        # 检查输出文件是否已存在
        if output_file.exists():
            tqdm.write(f"⏭️ 已存在，跳过: {output_filename}")
            skip_count += 1
            continue
        
        # 执行合并
        if merge_era5_files(pl_file, sl_file, output_file):
            success_count += 1
            tqdm.write(f"✅ 完成: {output_filename}")
        else:
            error_count += 1
    
    # 输出统计
    print("\n" + "="*60)
    print("📊 合并完成统计:")
    print(f"   ✅ 成功合并: {success_count} 个文件")
    print(f"   ⏭️ 跳过文件: {skip_count} 个文件")
    print(f"   ❌ 合并失败: {error_count} 个文件")
    print(f"   📁 输出目录: {output_dir.absolute()}")
    print("="*60)


def verify_merged_files(output_dir):
    """验证合并后的文件"""
    output_dir = Path(output_dir)
    merged_files = sorted(output_dir.glob("era5_merged_*.nc"))
    
    if not merged_files:
        print(f"❌ 在 {output_dir} 中未找到合并文件")
        return
    
    print(f"\n🔍 验证合并文件: {output_dir}")
    print(f"   共有 {len(merged_files)} 个文件\n")
    
    # 随机抽取文件验证
    import random
    sample_files = random.sample(merged_files, min(3, len(merged_files)))
    
    for file in sample_files:
        try:
            ds = xr.open_dataset(file)
            
            # 检查必要的变量
            pl_vars = ['z', 'r', 'q', 't', 'u', 'v']
            sl_vars = ['u10m', 'v10m', 't2m', 'tcwv', 'sp', 'msl']
            
            has_pl = all(var in ds.variables for var in pl_vars)
            has_sl = all(var in ds.variables for var in sl_vars)
            
            print(f"✅ {file.name}")
            print(f"   气压层变量: {'✓' if has_pl else '✗'} {pl_vars}")
            print(f"   单层变量:   {'✓' if has_sl else '✗'} {sl_vars}")
            print(f"   数据维度: {dict(ds.dims)}\n")
            
            ds.close()
            
        except Exception as e:
            print(f"❌ 验证 {file.name} 时出错: {e}\n")


# ===== 主程序 =====

if __name__ == "__main__":
    # 设置目录路径
    PL_DIR = "D:\\ERA5_26data_updata\\ERA5_2018_26data_updata_humidity"  # 已添加 q 的气压层数据
    SL_DIR = "D:\\ERA5_26data\\ERA5_2018_26data"          # 原始单层数据
    OUTPUT_DIR = "D:\\ERA5_merged\\ERA5_2018_merged"      # 合并后的数据
    
    print("="*60)
    print("🚀 ERA5 数据合并：气压层 + 单层")
    print("="*60)
    print(f"📂 气压层数据: {Path(PL_DIR).absolute()}")
    print(f"📂 单层数据:   {Path(SL_DIR).absolute()}")
    print(f"📂 输出目录:   {Path(OUTPUT_DIR).absolute()}")
    print("="*60 + "\n")
    
    # 批量合并
    batch_merge_era5_data(PL_DIR, SL_DIR, OUTPUT_DIR)
    
    # 验证结果
    verify_merged_files(OUTPUT_DIR)
    
    print("\n✨ 所有合并完成！")
