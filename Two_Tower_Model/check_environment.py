"""
环境检查脚本 - 验证所有依赖和数据路径是否正确
"""
import sys
import os

def check_python_version():
    """检查Python版本"""
    print("Checking Python version...")
    version = sys.version_info
    print(f"  Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("  [!] Warning: Python 3.8+ recommended")
        return False
    else:
        print("  [OK] Python version OK")
        return True

def check_package(package_name, import_name=None):
    """检查包是否安装"""
    if import_name is None:
        import_name = package_name
    
    try:
        module = __import__(import_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"  [OK] {package_name}: {version}")
        return True
    except ImportError:
        print(f"  [X] {package_name}: NOT INSTALLED")
        return False

def check_packages():
    """检查所有必需的包"""
    print("\nChecking required packages...")
    
    packages = {
        'torch': 'torch',
        'torchvision': 'torchvision',
        'numpy': 'numpy',
        'pandas': 'pandas',
        'xarray': 'xarray',
        'netCDF4': 'netCDF4',
        'scipy': 'scipy',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'scikit-learn': 'sklearn',
        'tqdm': 'tqdm',
        'tensorboard': 'tensorboard'
    }
    
    all_installed = True
    for package, import_name in packages.items():
        if not check_package(package, import_name):
            all_installed = False
    
    return all_installed

def check_cuda():
    """检查CUDA是否可用"""
    print("\nChecking CUDA...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  [OK] CUDA available")
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"    GPU {i}: {props.name} ({props.total_memory / 1024**3:.1f} GB)")
            return True
        else:
            print("  [!] CUDA not available. Training will use CPU (very slow)")
            return False
    except Exception as e:
        print(f"  [X] Error checking CUDA: {e}")
        return False

def check_data_paths():
    """检查数据路径"""
    print("\nChecking data paths...")
    
    from config import cfg
    
    # 检查融合数据目录
    if os.path.exists(cfg.FUSED_DATA_DIR):
        year_dirs = [d for d in os.listdir(cfg.FUSED_DATA_DIR) 
                     if os.path.isdir(os.path.join(cfg.FUSED_DATA_DIR, d))]
        print(f"  [OK] Fused data directory exists: {cfg.FUSED_DATA_DIR}")
        print(f"    Found {len(year_dirs)} year directories: {year_dirs}")
    else:
        print(f"  [X] Fused data directory NOT found: {cfg.FUSED_DATA_DIR}")
        return False
    
    # 检查CSV文件
    if os.path.exists(cfg.CSV_PATH):
        import pandas as pd
        df = pd.read_csv(cfg.CSV_PATH)
        print(f"  [OK] CSV file exists: {cfg.CSV_PATH}")
        print(f"    Total records: {len(df)}")
        print(f"    Years: {sorted(df['year'].unique())}")
    else:
        print(f"  [X] CSV file NOT found: {cfg.CSV_PATH}")
        return False
    
    return True

def check_output_directories():
    """检查/创建输出目录"""
    print("\nChecking output directories...")
    
    from config import cfg
    
    directories = {
        'Checkpoints': cfg.CHECKPOINT_DIR,
        'Logs': cfg.LOG_DIR,
        'Outputs': cfg.OUTPUT_DIR
    }
    
    for name, path in directories.items():
        if os.path.exists(path):
            print(f"  [OK] {name} directory exists: {path}")
        else:
            try:
                os.makedirs(path, exist_ok=True)
                print(f"  [OK] {name} directory created: {path}")
            except Exception as e:
                print(f"  [X] Failed to create {name} directory: {e}")
                return False
    
    return True

def check_project_files():
    """检查项目文件是否完整"""
    print("\nChecking project files...")
    
    required_files = [
        'config.py',
        'dataset.py',
        'models.py',
        'loss.py',
        'train.py',
        'extract_embeddings.py',
        'visualize.py',
        'requirements.txt',
        'README.md'
    ]
    
    all_exist = True
    for file in required_files:
        if os.path.exists(file):
            print(f"  [OK] {file}")
        else:
            print(f"  [X] {file} NOT FOUND")
            all_exist = False
    
    return all_exist

def main():
    """主检查流程"""
    print("="*80)
    print("Environment Check for Two-Tower Model")
    print("="*80)
    
    checks = {
        'Python version': check_python_version(),
        'Required packages': check_packages(),
        'CUDA': check_cuda(),
        'Data paths': check_data_paths(),
        'Output directories': check_output_directories(),
        'Project files': check_project_files()
    }
    
    print("\n" + "="*80)
    print("Check Summary")
    print("="*80)
    
    all_passed = True
    for check_name, passed in checks.items():
        status = "[PASSED]" if passed else "[FAILED]"
        print(f"  {check_name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "="*80)
    if all_passed:
        print("All checks passed!")
        print("You can start training with: python train.py")
    else:
        print("Some checks failed. Please fix the issues above.")
        print("\nTo install missing packages:")
        print("  pip install -r requirements.txt")
    print("="*80)

if __name__ == "__main__":
    main()

