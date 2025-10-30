import xarray as xr
import yaml
from pathlib import Path
import subprocess
import sys
from omegaconf import OmegaConf

def find_config_file(config_name='config_generate_hrrr_mini.yaml'):
    """智能查找配置文件"""
    possible_paths = [
        Path(f'conf/{config_name}'),
        Path(f'configs/{config_name}'),
        Path(config_name),
        Path(f'../{config_name}'),
    ]
    
    for path in possible_paths:
        if path.exists():
            return path
    
    return None

def check_input_data(input_file):
    """检查输入数据格式"""
    print("\n" + "="*60)
    print("🔍 步骤 1: 检查输入数据")
    print("="*60)
    
    ds = xr.open_dataset(input_file)
    
    print(f"\n📊 输入文件: {input_file}")
    print(f"  维度: {dict(ds.dims)}")
    print(f"  变量数量: {len(ds.data_vars)}")
    
    # 检查必需的输入变量
    required_input_vars = [
        'u10m', 'v10m', 't2m', 'tcwv', 'sp', 'msl',
        'u1000', 'u850', 'u500', 'u250',
        'v1000', 'v850', 'v500', 'v250',
        'z1000', 'z850', 'z500', 'z250',
        't1000', 't850', 't500', 't250',
        'q1000', 'q850', 'q500', 'q250'
    ]
    
    missing_vars = [v for v in required_input_vars if v not in ds.data_vars]
    
    if missing_vars:
        print(f"\n⚠️  缺少 {len(missing_vars)} 个输入变量:")
        for var in missing_vars[:5]:
            print(f"    - {var}")
        if len(missing_vars) > 5:
            print(f"    ... 还有 {len(missing_vars) - 5} 个")
        ds.close()
        return False
    else:
        print(f"\n✅ 所有 {len(required_input_vars)} 个输入变量都存在")
    
    # 检查数据形状
    print(f"\n📏 数据形状示例:")
    for var in ['t2m', 'u1000', 'q1000']:
        if var in ds:
            print(f"  {var}: {ds[var].dims} = {ds[var].shape}")
    
    ds.close()
    return True

def check_config_file(config_name='config_generate_hrrr_mini.yaml'):
    """检查配置文件"""
    print("\n" + "="*60)
    print("🔍 步骤 2: 检查配置文件")
    print("="*60)
    
    config_path = find_config_file(config_name)
    
    if config_path is None:
        print(f"❌ 找不到配置文件: {config_name}")
        print("\n搜索路径:")
        for p in [Path('conf'), Path('configs'), Path('.')]:
            print(f"  - {p.absolute()}")
            if p.exists():
                yaml_files = list(p.glob('*.yaml'))
                if yaml_files:
                    print(f"    可用文件:")
                    for f in yaml_files[:5]:
                        print(f"      • {f.name}")
        return False, None
    
    print(f"\n✅ 找到配置文件: {config_path.absolute()}")
    
    # 使用 OmegaConf 读取 Hydra 配置
    try:
        config = OmegaConf.load(config_path)
        
        print(f"\n📋 配置内容:")
        
        # 检查输出变量配置
        if 'generation' in config and 'io' in config.generation:
            io_config = config.generation.io
            
            # 输出变量
            if 'output_variables' in io_config:
                output_vars = io_config.output_variables
                if output_vars:
                    print(f"\n✅ 输出变量 ({len(output_vars)} 个):")
                    for var in list(output_vars)[:10]:
                        print(f"  - {var}")
                    if len(output_vars) > 10:
                        print(f"  ... 还有 {len(output_vars) - 10} 个")
                else:
                    print("\n⚠️  警告: 输出变量列表为空")
                    return False, config_path
            else:
                print("\n⚠️  警告: 配置中未指定 output_variables")
                return False, config_path
            
            # 其他关键配置
            print(f"\n其他配置:")
            if 'res_ckpt_filename' in io_config:
                print(f"  超分辨率权重: {io_config.res_ckpt_filename}")
            if 'reg_ckpt_filename' in io_config:
                print(f"  回归权重: {io_config.reg_ckpt_filename}")
        else:
            print("\n⚠️  警告: 配置文件中缺少 generation.io 部分")
            return False, config_path
        
        # 检查数据集配置
        if 'dataset' in config:
            dataset_config = config.dataset
            print(f"\n数据集配置:")
            print(f"  类型: {dataset_config.get('type', '未指定')}")
            if 'data_path' in dataset_config:
                print(f"  数据路径: {dataset_config.data_path}")
        
        return True, config_path
        
    except Exception as e:
        print(f"\n❌ 读取配置文件失败: {e}")
        print("\n尝试使用标准 YAML 解析...")
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            print("✅ 使用 YAML 解析成功")
            print(f"\n配置文件内容（部分）:")
            print(yaml.dump(config, default_flow_style=False, allow_unicode=True)[:500])
            return True, config_path
        except Exception as e2:
            print(f"❌ YAML 解析也失败: {e2}")
            return False, config_path

def check_model_checkpoints():
    """检查模型权重文件"""
    print("\n" + "="*60)
    print("🔍 步骤 3: 检查模型权重文件")
    print("="*60)
    
    # 查找可能的权重目录
    checkpoint_dirs = [
        Path('./checkpoints_diffusion'),
        Path('./checkpoints_regression_batch_64'),
        Path('../checkpoints_diffusion'),
        Path('../checkpoints_regression_batch_64'),
    ]
    
    found_checkpoints = {}
    
    for dir_path in checkpoint_dirs:
        if dir_path.exists():
            print(f"\n✅ 找到权重目录: {dir_path.absolute()}")
            mdlus_files = list(dir_path.glob('*.mdlus'))
            if mdlus_files:
                print(f"  包含 {len(mdlus_files)} 个权重文件:")
                for f in mdlus_files:
                    size_mb = f.stat().st_size / (1024 * 1024)
                    print(f"    - {f.name} ({size_mb:.2f} MB)")
                    found_checkpoints[dir_path.name] = f
    
    # 检查特定的权重文件
    specific_checkpoints = {
        '超分辨率模型': './checkpoints_diffusion/EDMPrecondSuperResolution.0.8000000.mdlus',
        '回归模型': './checkpoints_regression_batch_64/UNet.0.1875200.mdlus'
    }
    
    all_exist = True
    print(f"\n检查特定权重文件:")
    for name, path in specific_checkpoints.items():
        path_obj = Path(path)
        if path_obj.exists():
            size_mb = path_obj.stat().st_size / (1024 * 1024)
            print(f"✅ {name}: {path} ({size_mb:.2f} MB)")
        else:
            print(f"⚠️  {name}: {path} (不存在)")
            all_exist = False
    
    return all_exist or len(found_checkpoints) > 0

def run_generation_with_debug(input_file, output_file, config_path):
    """运行生成命令并捕获详细输出"""
    print("\n" + "="*60)
    print("🔍 步骤 4: 运行生成命令（调试模式）")
    print("="*60)
    
    # 使用配置文件的目录作为配置路径
    config_dir = config_path.parent.name
    config_name = config_path.stem  # 不带 .yaml 后缀
    
    command = [
        sys.executable,
        "generate.py",
        f"--config-path={config_dir}",
        f"--config-name={config_name}",
        f"++generation.io.input_data_filename={input_file}",
        f"++generation.io.output_filename={output_file}",
    ]
    
    print("\n执行命令:")
    print(" ".join(command))
    print("\n生成日志:")
    print("-" * 60)
    
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True
    )
    
    # 打印所有输出
    print(result.stdout)
    
    if result.returncode != 0:
        print("-" * 60)
        print(f"❌ 生成失败，返回码: {result.returncode}")
        return False
    
    print("-" * 60)
    print("✅ 生成命令执行完成")
    return True

def check_output_data(output_file):
    """检查输出数据"""
    print("\n" + "="*60)
    print("🔍 步骤 5: 检查输出数据")
    print("="*60)
    
    if not Path(output_file).exists():
        print(f"❌ 输出文件不存在: {output_file}")
        return False
    
    ds = xr.open_dataset(output_file)
    
    print(f"\n📊 输出文件: {output_file}")
    print(f"  文件大小: {Path(output_file).stat().st_size / 1024:.2f} KB")
    print(f"  维度: {dict(ds.dims)}")
    print(f"  坐标: {list(ds.coords.keys())}")
    print(f"  数据变量: {list(ds.data_vars.keys())}")
    
    # 检查是否有数据变量
    data_vars = [v for v in ds.data_vars.keys() if v not in ['lat', 'lon']]
    
    if not data_vars:
        print("\n❌ 输出文件只包含坐标，缺少气象数据变量！")
        
        # 显示完整的数据集信息
        print(f"\n完整数据集信息:")
        print(ds)
        
        print("\n可能的原因:")
        print("1. generate.py 脚本有 bug，未正确写入数据变量")
        print("2. 配置文件中的 output_variables 列表为空或格式不正确")
        print("3. 模型推理失败但没有抛出异常")
        print("4. 输入数据的变量名称与模型期望不匹配")
        
        ds.close()
        return False
    
    print(f"\n✅ 找到 {len(data_vars)} 个数据变量:")
    for var in data_vars:
        var_data = ds[var]
        print(f"  - {var}: {var_data.dims} = {var_data.shape}")
        # 显示数值范围
        if var_data.size > 0:
            print(f"    值域: [{float(var_data.min()):.4f}, {float(var_data.max()):.4f}]")
    
    ds.close()
    return True

def main():
    print("="*60)
    print("🔧 CorrDiff 生成问题诊断工具")
    print("="*60)
    
    input_file = 'era5_input_for_corrdiff.nc'
    output_file = 'generated_hrrr_output.nc'
    
    # 步骤 1: 检查输入数据
    if not check_input_data(input_file):
        print("\n❌ 输入数据检查失败，请先修复输入数据")
        return
    
    # 步骤 2: 检查配置文件
    config_ok, config_path = check_config_file()
    if not config_ok:
        print("\n❌ 配置文件检查失败")
        print("\n建议:")
        print("1. 检查配置文件路径")
        print("2. 确保 generation.io.output_variables 包含所有需要的变量")
        print("3. 参考官方示例: https://github.com/NVIDIA/physicsnemo/tree/main/examples/weather/corrdiff")
        return
    
    # 步骤 3: 检查模型权重
    if not check_model_checkpoints():
        print("\n⚠️  模型权重文件可能缺失或路径不正确")
        print("\n建议:")
        print("1. 下载 CorrDiff-Mini 的预训练权重")
        print("2. 检查配置文件中的权重路径是否正确")
    
    # 步骤 4: 运行生成（如果输出文件不存在）
    if not Path(output_file).exists():
        print(f"\n生成新的输出文件...")
        if config_path and not run_generation_with_debug(input_file, output_file, config_path):
            print("\n❌ 生成失败，请查看上面的详细日志")
            return
    else:
        print(f"\n⏭️  跳过生成步骤（输出文件已存在）")
    
    # 步骤 5: 检查输出数据
    if not check_output_data(output_file):
        print("\n" + "="*60)
        print("❌ 输出数据检查失败")
        print("="*60)
        print("\n下一步建议:")
        print("1. 删除输出文件: rm generated_hrrr_output.nc")
        print("2. 手动运行生成命令并查看详细输出:")
        print(f"   python generate.py --config-path=conf --config-name=config_generate_hrrr_mini \\")
        print(f"     ++generation.io.input_data_filename={input_file} \\")
        print(f"     ++generation.io.output_filename={output_file}")
        print("3. 检查 CorrDiff 官方文档和示例")
        return
    
    print("\n" + "="*60)
    print("✅ 所有检查通过！")
    print("="*60)

if __name__ == "__main__":
    main()
