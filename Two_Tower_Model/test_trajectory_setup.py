"""
Test script to verify trajectory prediction setup
Updated with specific data paths: D:\typhoon_interpolated and D:\ibtracs@START_HERE.md
"""
import os
import sys
import torch
import numpy as np

# Try to import config, but use fallback paths if not available
try:
    from config import cfg
    USE_CONFIG = True
except ImportError:
    print("[WARNING] config.py not found, using hardcoded paths")
    USE_CONFIG = False
    
    # Fallback configuration
    class Config:
        # Data paths
        FUSED_DATA_DIR = r"D:\typhoon_interpolated"
        CSV_PATH = r"D:\typhoon_interpolated\interpolated_typhoon_tracks.csv"
        
        # Model parameters
        SEQUENCE_LENGTH = 8
        PREDICTION_HORIZON = 18
        IMAGE_HEIGHT = 64
        IMAGE_WIDTH = 64
        MASK_RATIO = 0.15
        RANDOM_SEED = 42
    
    cfg = Config()


def test_imports():
    """Test if all required packages are installed"""
    print("="*80)
    print("Testing imports...")
    print("="*80)
    
    all_passed = True
    
    try:
        import torch
        print(f"[OK] PyTorch {torch.__version__}")
        
        # Check CUDA availability
        if torch.cuda.is_available():
            print(f"[OK] CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"     CUDA version: {torch.version.cuda}")
        else:
            print("[INFO] CUDA not available, will use CPU")
    except ImportError:
        print("[FAIL] PyTorch not found")
        all_passed = False
    
    try:
        import torchvision
        print(f"[OK] torchvision {torchvision.__version__}")
    except ImportError:
        print("[FAIL] torchvision not found")
        all_passed = False
    
    try:
        import xarray
        print(f"[OK] xarray {xarray.__version__}")
    except ImportError:
        print("[FAIL] xarray not found")
        all_passed = False
    
    try:
        import netCDF4
        print(f"[OK] netCDF4 {netCDF4.__version__}")
    except ImportError:
        print("[FAIL] netCDF4 not found")
        all_passed = False
    
    try:
        import pandas
        print(f"[OK] pandas {pandas.__version__}")
    except ImportError:
        print("[FAIL] pandas not found")
        all_passed = False
    
    try:
        import cv2
        print(f"[OK] opencv-python {cv2.__version__}")
    except ImportError:
        print("[FAIL] opencv-python not found")
        all_passed = False
    
    try:
        import tensorboard
        print(f"[OK] tensorboard")
    except ImportError:
        print("[FAIL] tensorboard not found")
        all_passed = False
    
    try:
        import tqdm
        print(f"[OK] tqdm")
    except ImportError:
        print("[FAIL] tqdm not found")
        all_passed = False
    
    if all_passed:
        print("\n[OK] All imports successful!\n")
    else:
        print("\n[FAIL] Some imports failed!\n")
    
    return all_passed


def test_data_availability():
    """Test if data files are available"""
    print("="*80)
    print("Testing data availability...")
    print("="*80)
    
    data_found = True
    
    # Check interpolated data directory
    print(f"\nChecking: {cfg.FUSED_DATA_DIR}")
    if os.path.exists(cfg.FUSED_DATA_DIR):
        print(f"[OK] Interpolated data directory found")
        
        # List contents
        try:
            contents = os.listdir(cfg.FUSED_DATA_DIR)
            print(f"  Found {len(contents)} items in directory")
            
            # Check for NC files
            nc_files = [f for f in contents if f.endswith('.nc')]
            if nc_files:
                print(f"  [OK] Found {len(nc_files)} NC files")
                print(f"       Example files:")
                for f in nc_files[:5]:
                    file_path = os.path.join(cfg.FUSED_DATA_DIR, f)
                    size_mb = os.path.getsize(file_path) / (1024 * 1024)
                    print(f"         - {f} ({size_mb:.2f} MB)")
                if len(nc_files) > 5:
                    print(f"         ... and {len(nc_files) - 5} more")
            else:
                print("  [WARNING] No .nc files found directly in directory")
            
            # Check for subdirectories (year folders)
            subdirs = [d for d in contents if os.path.isdir(os.path.join(cfg.FUSED_DATA_DIR, d))]
            if subdirs:
                print(f"\n  Found {len(subdirs)} subdirectories:")
                total_nc = 0
                for subdir in sorted(subdirs)[:10]:  # Show first 10
                    subdir_path = os.path.join(cfg.FUSED_DATA_DIR, subdir)
                    try:
                        sub_nc = [f for f in os.listdir(subdir_path) if f.endswith('.nc')]
                        total_nc += len(sub_nc)
                        print(f"    - {subdir}: {len(sub_nc)} NC files")
                    except Exception as e:
                        print(f"    - {subdir}: Error reading ({e})")
                
                if len(subdirs) > 10:
                    print(f"    ... and {len(subdirs) - 10} more subdirectories")
                print(f"  Total NC files in subdirectories: {total_nc}")
        
        except Exception as e:
            print(f"  [ERROR] Could not read directory contents: {e}")
            data_found = False
    else:
        print(f"[FAIL] Interpolated data directory not found: {cfg.FUSED_DATA_DIR}")
        print("  Please verify the path is correct")
        data_found = False
    
    # Check CSV/MD file
    print(f"\nChecking: {cfg.CSV_PATH}")
    if os.path.exists(cfg.CSV_PATH):
        file_size = os.path.getsize(cfg.CSV_PATH) / 1024
        print(f"[OK] File found ({file_size:.2f} KB)")
        
        # Determine file type and try to read it
        if cfg.CSV_PATH.endswith('.csv'):
            try:
                import pandas as pd
                df = pd.read_csv(cfg.CSV_PATH)
                print(f"  Total records: {len(df)}")
                print(f"  Columns: {list(df.columns)}")
                if 'typhoon_id' in df.columns:
                    print(f"  Unique typhoons: {df['typhoon_id'].nunique()}")
                if 'year' in df.columns:
                    print(f"  Years: {sorted(df['year'].unique())}")
            except Exception as e:
                print(f"  [WARNING] Could not parse CSV: {e}")
        
        elif cfg.CSV_PATH.endswith('.md'):
            print("  [INFO] This is a Markdown file")
            try:
                with open(cfg.CSV_PATH, 'r', encoding='utf-8') as f:
                    first_lines = [f.readline().strip() for _ in range(10)]
                print("  First few lines:")
                for i, line in enumerate(first_lines, 1):
                    if line:
                        print(f"    {i}: {line[:80]}")
            except Exception as e:
                print(f"  [WARNING] Could not read file: {e}")
            
            print("\n  [NOTE] If this is supposed to be a CSV file, you may need to:")
            print("        1. Rename it to .csv extension")
            print("        2. Update cfg.CSV_PATH in config.py")
    else:
        print(f"[FAIL] File not found: {cfg.CSV_PATH}")
        print("  Please verify the path is correct")
        data_found = False
    
    if data_found:
        print("\n[OK] Data files are accessible!\n")
    else:
        print("\n[FAIL] Some data files are missing!\n")
    
    return data_found


def test_model_creation():
    """Test if model can be created"""
    print("="*80)
    print("Testing model creation...")
    print("="*80)
    
    try:
        from models_trajectory import build_trajectory_model
        
        print("Building model...")
        model = build_trajectory_model(
            use_pretrained=False,
            freeze_backbone=False
        )
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"[OK] Model created successfully")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Model size: ~{total_params * 4 / (1024**2):.2f} MB (FP32)")
        
        # Test forward pass
        batch_size = 2
        seq_len = cfg.SEQUENCE_LENGTH
        
        # Determine number of channels (usually 38 for multi-channel satellite data)
        num_channels = 38  # You may need to adjust this based on your data
        
        print(f"\nTesting forward pass...")
        print(f"  Creating dummy input: batch={batch_size}, seq={seq_len}, channels={num_channels}")
        
        images = torch.randn(batch_size, seq_len, num_channels, cfg.IMAGE_HEIGHT, cfg.IMAGE_WIDTH)
        paths = torch.randn(batch_size, seq_len, 3)
        
        model.eval()
        with torch.no_grad():
            predictions = model(images, paths)
        
        print(f"[OK] Forward pass successful")
        print(f"  Input images: {images.shape}")
        print(f"  Input paths: {paths.shape}")
        print(f"  Output predictions: {predictions.shape}")
        print(f"  Expected output: ({batch_size}, {cfg.PREDICTION_HORIZON}, 3)")
        
        if predictions.shape == (batch_size, cfg.PREDICTION_HORIZON, 3):
            print("[OK] Output shape correct!")
        else:
            print("[FAIL] Output shape incorrect!")
            return False
        
    except ImportError as e:
        print(f"[FAIL] Could not import model: {e}")
        print("  Please ensure models_trajectory.py exists")
        return False
    except Exception as e:
        print(f"[FAIL] Model creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n[OK] Model creation successful!\n")
    return True


def test_dataset_creation():
    """Test if dataset can be created"""
    print("="*80)
    print("Testing dataset creation...")
    print("="*80)
    
    try:
        from dataset_trajectory import split_typhoons_by_id, TyphoonTrajectoryDataset
        
        # Check if we can read the CSV
        csv_path = cfg.CSV_PATH
        
        # If it's a .md file, look for a .csv alternative
        if csv_path.endswith('.md'):
            csv_alternative = csv_path.replace('.md', '.csv')
            if os.path.exists(csv_alternative):
                print(f"[INFO] Using CSV file: {csv_alternative}")
                csv_path = csv_alternative
            else:
                print(f"[WARNING] CSV path is .md file, looking for CSV in same directory...")
                csv_dir = os.path.dirname(csv_path)
                csv_files = [f for f in os.listdir(csv_dir) if f.endswith('.csv')]
                if csv_files:
                    csv_path = os.path.join(csv_dir, csv_files[0])
                    print(f"[INFO] Found CSV file: {csv_path}")
                else:
                    print(f"[FAIL] No CSV file found. Cannot create dataset.")
                    return False
        
        # Detect available years from NC files
        print("Detecting available years from NC files...")
        available_years = []
        if os.path.exists(cfg.FUSED_DATA_DIR):
            for item in os.listdir(cfg.FUSED_DATA_DIR):
                item_path = os.path.join(cfg.FUSED_DATA_DIR, item)
                if os.path.isdir(item_path):
                    # Try to extract year from directory name
                    if 'Fused_Data_' in item:
                        year_str = item.replace('Fused_Data_', '')
                        try:
                            available_years.append(int(year_str))
                        except:
                            pass
                    elif item.isdigit() and len(item) == 4:
                        available_years.append(int(item))
        
        if not available_years:
            print("[WARNING] Could not detect years from directory structure")
            available_years = None
        else:
            available_years = sorted(available_years)
            print(f"  Found NC files for years: {available_years}")
        
        # Create split
        print("Creating typhoon ID split (filtered to available years)...")
        train_ids, val_ids, test_ids = split_typhoons_by_id(
            csv_path,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            random_seed=cfg.RANDOM_SEED,
            filter_years=available_years
        )
        
        print(f"\n[OK] Split created:")
        print(f"  Train: {len(train_ids)} typhoons")
        print(f"  Val: {len(val_ids)} typhoons")
        print(f"  Test: {len(test_ids)} typhoons")
        
        # Create small dataset for testing
        print("\nCreating test dataset with 3 typhoons...")
        test_typhoons = train_ids[:min(3, len(train_ids))]
        print(f"  Using typhoons: {test_typhoons}")
        
        dataset = TyphoonTrajectoryDataset(
            typhoon_ids=test_typhoons,
            sequence_length=cfg.SEQUENCE_LENGTH,
            prediction_horizon=cfg.PREDICTION_HORIZON,
            mask_ratio=cfg.MASK_RATIO,
            augmentation=False
        )
        
        print(f"[OK] Dataset created with {len(dataset)} samples")
        
        if len(dataset) > 0:
            # Test loading one sample
            print("\nLoading first sample...")
            images, historical, future, metadata = dataset[0]
            
            print(f"[OK] Sample loaded successfully")
            print(f"  Images shape: {images.shape}")
            print(f"  Historical path shape: {historical.shape}")
            print(f"  Future path shape: {future.shape}")
            print(f"  Metadata: {metadata}")
            
            # Check shapes
            seq_len = cfg.SEQUENCE_LENGTH
            pred_len = cfg.PREDICTION_HORIZON
            
            if images.ndim == 4:  # (seq, channels, H, W)
                print(f"[OK] Images have correct dimensionality")
            else:
                print(f"[WARNING] Unexpected image dimensions: {images.shape}")
            
            if historical.shape[0] == seq_len:
                print(f"[OK] Historical path length correct")
            else:
                print(f"[WARNING] Historical path length: expected {seq_len}, got {historical.shape[0]}")
            
            if future.shape[0] == pred_len:
                print(f"[OK] Future path length correct")
            else:
                print(f"[WARNING] Future path length: expected {pred_len}, got {future.shape[0]}")
                
        else:
            print("[WARNING] No samples found in dataset.")
            print("  Possible reasons:")
            print("    1. NC files don't match timestamps in CSV")
            print("    2. Not enough consecutive timesteps for sequences")
            print("    3. Data filtering removed all samples")
            print("  This needs to be investigated before training.")
            return False
        
    except ImportError as e:
        print(f"[FAIL] Could not import dataset modules: {e}")
        print("  Please ensure dataset_trajectory.py exists")
        return False
    except Exception as e:
        print(f"[FAIL] Dataset creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n[OK] Dataset creation successful!\n")
    return True


def test_loss_functions():
    """Test if loss functions work"""
    print("="*80)
    print("Testing loss functions...")
    print("="*80)
    
    try:
        from loss_trajectory import TrajectoryLoss, compute_trajectory_metrics
        
        # Create dummy data
        batch_size = 4
        pred_horizon = cfg.PREDICTION_HORIZON
        
        predictions = torch.randn(batch_size, pred_horizon, 3)
        targets = torch.randn(batch_size, pred_horizon, 3)
        
        print("Testing standard loss...")
        criterion = TrajectoryLoss(
            position_weight=1.0,
            intensity_weight=1.0,
            contrastive_weight=0.1,
            use_contrastive=False
        )
        
        loss_dict = criterion(predictions, targets, use_haversine=True)
        
        print(f"[OK] Loss computation successful")
        print(f"  Total loss: {loss_dict['total_loss']:.4f}")
        print(f"  Position loss: {loss_dict['position_loss']:.4f}")
        print(f"  Intensity loss: {loss_dict['intensity_loss']:.4f}")
        
        # Test metrics
        print("\nTesting metrics...")
        metrics = compute_trajectory_metrics(predictions, targets)
        
        print(f"[OK] Metrics computation successful")
        print(f"  Position MAE: {metrics['position_mae']:.4f}")
        print(f"  Average distance: {metrics['avg_distance_km']:.2f} km")
        
        # Test with contrastive loss
        print("\nTesting contrastive loss...")
        criterion_contrastive = TrajectoryLoss(
            position_weight=1.0,
            intensity_weight=1.0,
            contrastive_weight=0.1,
            use_contrastive=True
        )
        
        loss_dict_contrastive = criterion_contrastive(predictions, targets, use_haversine=True)
        print(f"[OK] Contrastive loss computed: {loss_dict_contrastive['total_loss']:.4f}")
        
    except ImportError as e:
        print(f"[FAIL] Could not import loss modules: {e}")
        print("  Please ensure loss_trajectory.py exists")
        return False
    except Exception as e:
        print(f"[FAIL] Loss function test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n[OK] Loss functions working!\n")
    return True


def test_config_file():
    """Test if config file exists and is properly configured"""
    print("="*80)
    print("Testing configuration...")
    print("="*80)
    
    if USE_CONFIG:
        print("[OK] config.py found and loaded")
        print("\nConfiguration values:")
        print(f"  FUSED_DATA_DIR: {cfg.FUSED_DATA_DIR}")
        print(f"  CSV_PATH: {cfg.CSV_PATH}")
        print(f"  SEQUENCE_LENGTH: {cfg.SEQUENCE_LENGTH}")
        print(f"  PREDICTION_HORIZON: {cfg.PREDICTION_HORIZON}")
        print(f"  IMAGE_HEIGHT: {cfg.IMAGE_HEIGHT}")
        print(f"  IMAGE_WIDTH: {cfg.IMAGE_WIDTH}")
    else:
        print("[WARNING] config.py not found, using hardcoded values")
        print("  For production use, please create a config.py file")
    
    print()
    return True


def main():
    """Run all tests"""
    print("\n" + "="*80)
    print("TRAJECTORY PREDICTION SETUP TEST")
    print("Updated for paths:")
    print(f"  Data: {cfg.FUSED_DATA_DIR}")
    print(f"  CSV:  {cfg.CSV_PATH}")
    print("="*80 + "\n")
    
    results = {}
    
    # Test 0: Config
    results['config'] = test_config_file()
    
    # Test 1: Imports
    results['imports'] = test_imports()
    if not results['imports']:
        print("\n⚠ Please install missing packages:")
        print("  pip install torch torchvision xarray pandas opencv-python tensorboard netCDF4 tqdm")
        print()
    
    # Test 2: Data availability
    results['data'] = test_data_availability()
    if not results['data']:
        print("\n⚠ Please check data paths:")
        print(f"  FUSED_DATA_DIR: {cfg.FUSED_DATA_DIR}")
        print(f"  CSV_PATH: {cfg.CSV_PATH}")
        print()
    
    # Test 3: Model creation
    results['model'] = test_model_creation()
    
    # Test 4: Loss functions
    results['loss'] = test_loss_functions()
    
    # Test 5: Dataset creation (may fail if data not available)
    results['dataset'] = test_dataset_creation()
    
    # Final summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, passed in results.items():
        status = "[PASS]" if passed else "[FAIL]"
        print(f"  {test_name.capitalize():15s}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "="*80)
    if all_passed:
        print("[SUCCESS] ALL TESTS PASSED!")
        print("\nYou can now run:")
        print("  python train_trajectory.py")
    else:
        print("[FAIL] SOME TESTS FAILED")
        print("\nPlease fix the issues above before training")
        
        # Provide specific guidance
        if not results['imports']:
            print("\n→ Install missing Python packages first")
        elif not results['data']:
            print("\n→ Check your data paths and file structure")
        elif not results['model'] or not results['loss']:
            print("\n→ Ensure all model/loss code files exist")
        elif not results['dataset']:
            print("\n→ Verify data format matches expected structure")
    
    print("="*80 + "\n")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)