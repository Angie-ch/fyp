import xarray as xr
import numpy as np
from pathlib import Path
from tqdm import tqdm


def calculate_specific_humidity(temp_K, rh_percent, pressure_hPa):
    """
    根据温度、相对湿度和气压计算比湿
    
    Parameters:
    -----------
    temp_K : xarray.DataArray
        温度 (K)
    rh_percent : xarray.DataArray
        相对湿度 (%)
    pressure_hPa : xarray.DataArray
        气压 (hPa)
    
    Returns:
    --------
    q : xarray.DataArray
        比湿 (kg/kg)
    """
    # 转换温度为摄氏度
    temp_C = temp_K - 273.15
    
    # 使用 Tetens 公式计算饱和水汽压 (hPa)
    es_hPa = 6.112 * np.exp(17.67 * temp_C / (temp_C + 243.5))
    
    # 计算实际水汽压 (hPa)
    e_hPa = es_hPa * (rh_percent / 100.0)
    
    # 计算比湿 (kg/kg)
    q = 0.622 * e_hPa / (pressure_hPa - 0.378 * e_hPa)
    
    return q


def process_single_file(input_file, output_file):
    """
    处理单个 NC 文件：添加比湿变量
    
    Parameters:
    -----------
    input_file : Path
        输入文件路径
    output_file : Path
        输出文件路径
    
    Returns:
    --------
    tuple: (success, q_min, q_max, q_mean) 或 (False, None, None, None, 'skip'/'error')
    """
    try:
        # 读取数据
        ds = xr.open_dataset(input_file)
        
        # 检查是否为气压层数据（包含所需变量）
        required_vars = {'t', 'r', 'pressure_level'}
        if not required_vars.issubset(set(ds.variables.keys())):
            ds.close()
            return (False, None, None, None, 'skip')  # ✅ 返回元组，标记为跳过
        
        # 提取变量
        temp = ds['t']           # 温度 (K)
        rh = ds['r']             # 相对湿度 (%)
        pressure = ds['pressure_level']  # 气压层 (hPa)
        
        # 计算比湿
        q = calculate_specific_humidity(temp, rh, pressure)
        
        # 添加到数据集
        ds['q'] = q
        
        # 添加元数据
        ds['q'].attrs = {
            'long_name': 'Specific humidity',
            'units': 'kg kg**-1',
            'standard_name': 'specific_humidity',
            'description': 'Calculated from temperature and relative humidity using Tetens formula'
        }
        
        # 保存到输出文件
        ds.to_netcdf(output_file, engine='netcdf4')
        
        # 验证数值范围
        q_min = float(q.min())
        q_max = float(q.max())
        q_mean = float(q.mean())
        
        ds.close()
        
        return (True, q_min, q_max, q_mean, 'success')  # ✅ 统一返回元组
        
    except Exception as e:
        return (False, None, None, None, f'error: {str(e)}')  # ✅ 返回元组，包含错误信息


def batch_process_era5_directory(input_dir, output_dir):
    """
    批量处理 ERA5 数据目录
    
    Parameters:
    -----------
    input_dir : str or Path
        输入目录 (例如: 'ERA5_2018_26data')
    output_dir : str or Path
        输出目录 (例如: './ERA5_2018_26data_updata')
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 输出目录: {output_dir.absolute()}\n")
    
    # 查找所有 .nc 文件
    nc_files = sorted(input_dir.glob("*.nc"))
    
    if not nc_files:
        print(f"❌ 在 {input_dir} 中未找到 .nc 文件")
        return
    
    print(f"📊 找到 {len(nc_files)} 个 NC 文件\n")
    
    # 统计信息
    success_count = 0
    skip_count = 0
    error_count = 0
    
    # 使用 tqdm 显示进度条
    for input_file in tqdm(nc_files, desc="处理文件", unit="文件"):
        output_file = output_dir / input_file.name
        
        # 检查输出文件是否已存在
        if output_file.exists():
            tqdm.write(f"⏭️  已存在，跳过: {input_file.name}")
            skip_count += 1
            continue
        
        # 处理文件
        result = process_single_file(input_file, output_file)
        
        # ✅ 修复：统一解包元组
        success, q_min, q_max, q_mean, status = result
        
        if success:
            success_count += 1
            tqdm.write(f"✅ 完成: {input_file.name} | q范围: [{q_min:.6f}, {q_max:.6f}], 均值: {q_mean:.6f}")
        else:
            if status == 'skip':
                skip_count += 1
                tqdm.write(f"⏭️  跳过: {input_file.name} (不是气压层数据)")
            else:
                error_count += 1
                tqdm.write(f"❌ 错误: {input_file.name} - {status}")
    
    # 输出统计信息
    print("\n" + "="*60)
    print("📊 处理完成统计:")
    print(f"   ✅ 成功处理: {success_count} 个文件")
    print(f"   ⏭️  跳过文件: {skip_count} 个文件")
    print(f"   ❌ 处理失败: {error_count} 个文件")
    print(f"   📁 输出目录: {output_dir.absolute()}")
    print("="*60)


def verify_output_directory(output_dir):
    """
    验证输出目录中的文件
    
    Parameters:
    -----------
    output_dir : str or Path
        输出目录路径
    """
    output_dir = Path(output_dir)
    
    if not output_dir.exists():
        print(f"❌ 目录不存在: {output_dir}")
        return
    
    nc_files = sorted(output_dir.glob("*.nc"))
    
    if not nc_files:
        print(f"❌ 在 {output_dir} 中未找到 .nc 文件")
        return
    
    print(f"\n🔍 验证输出目录: {output_dir}")
    print(f"   共有 {len(nc_files)} 个文件\n")
    
    # 随机抽取几个文件验证
    import random
    sample_files = random.sample(nc_files, min(3, len(nc_files)))
    
    for file in sample_files:
        try:
            ds = xr.open_dataset(file)
            
            if 'q' in ds.variables:
                q = ds['q']
                print(f"✅ {file.name}")
                print(f"   变量: {list(ds.data_vars.keys())}")
                print(f"   q 统计: min={float(q.min()):.6f}, max={float(q.max()):.6f}, mean={float(q.mean()):.6f}\n")
            else:
                print(f"⚠️  {file.name} 中未找到 'q' 变量\n")
            
            ds.close()
            
        except Exception as e:
            print(f"❌ 读取 {file.name} 时出错: {e}\n")


# ===== 主程序 =====

if __name__ == "__main__":
    # 设置输入和输出目录
    INPUT_DIR = "D:\\ERA5_26data\\ERA5_2018_26data"
    OUTPUT_DIR = "D:\\ERA5_26data_updata\\ERA5_2018_26data_updata_humidity"
    
    print("="*60)
    print("🚀 ERA5 数据处理：添加比湿变量")
    print("="*60)
    print(f"📂 输入目录: {Path(INPUT_DIR).absolute()}")
    print(f"📂 输出目录: {Path(OUTPUT_DIR).absolute()}")
    print("="*60 + "\n")
    
    # 批量处理
    batch_process_era5_directory(INPUT_DIR, OUTPUT_DIR)
    
    # 验证输出
    print("\n" + "="*60)
    verify_output_directory(OUTPUT_DIR)
    print("="*60)
    
    print("\n✨ 所有处理完成！")
