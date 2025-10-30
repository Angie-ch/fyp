"""
Typhoon Trajectory Prediction Dataset
Splits by typhoon ID and masks last few timestamps for prediction
"""
import os
import numpy as np
import pandas as pd
import xarray as xr
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, List, Optional
from config import cfg
import warnings
import json
warnings.filterwarnings('ignore')


class TyphoonTrajectoryDataset(Dataset):
    """Typhoon trajectory prediction dataset with timestamp masking"""
    
    def __init__(self, 
                 typhoon_ids: List[str],
                 sequence_length: int = 8,
                 prediction_horizon: int = 4,
                 mask_ratio: float = 0.5,
                 augmentation: bool = False,
                 mask_last_timesteps_of_typhoon: bool = False):
        """
        Args:
            typhoon_ids: List of typhoon IDs to include
            sequence_length: Number of historical timesteps to use
            prediction_horizon: Number of future timesteps to predict
            mask_ratio: Ratio of last timestamps to mask (for training)
            augmentation: Whether to use data augmentation
            mask_last_timesteps_of_typhoon: If True, masks the last N% of entire typhoon lifecycle
                                           If False, masks last N% within each sliding window
        """
        self.typhoon_ids = typhoon_ids
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.mask_ratio = mask_ratio
        self.augmentation = augmentation
        self.mask_last_timesteps_of_typhoon = mask_last_timesteps_of_typhoon
        
        # Load CSV data
        self.df = pd.read_csv(cfg.CSV_PATH)
        self.df = self.df[self.df['typhoon_id'].isin(typhoon_ids)]
        
        # Build time to file mapping
        self.time_to_file = self._build_time_to_file_mapping()
        
        # Build valid samples
        self.samples = self._build_samples()
        
        print(f"Dataset initialized with {len(typhoon_ids)} typhoons")
        print(f"Total samples: {len(self.samples)}")
        
    def _build_time_to_file_mapping(self) -> Dict[str, str]:
        """Build mapping from timestamp to NC file"""
        time_to_file = {}
        
        # Check data organization pattern
        if not os.path.exists(cfg.FUSED_DATA_DIR):
            print(f"Error: Data directory not found: {cfg.FUSED_DATA_DIR}")
            return time_to_file
        
        items = os.listdir(cfg.FUSED_DATA_DIR)
        subdirs = [d for d in items if os.path.isdir(os.path.join(cfg.FUSED_DATA_DIR, d))]
        
        # Pattern 1: Organized by typhoon ID (e.g., 2018039N08151/)
        if subdirs and any(len(d) > 10 and d[0].isdigit() for d in subdirs[:5]):
            print("Detected typhoon-ID-based organization")
            for typhoon_id in self.typhoon_ids:
                typhoon_dir = os.path.join(cfg.FUSED_DATA_DIR, typhoon_id)
                if not os.path.exists(typhoon_dir):
                    continue
                
                nc_files = [f for f in os.listdir(typhoon_dir) if f.endswith('.nc')]
                for nc_file in nc_files:
                    # Parse filename: era5_merged_20180208_20180208_0600_fused.nc
                    parts = nc_file.split('_')
                    if len(parts) >= 5:
                        date_str = parts[2]  # 20180208
                        time_str = parts[4]  # 0600
                        
                        # Convert to CSV time format: ddmmhh
                        month = date_str[4:6]
                        day = date_str[6:8]
                        hour = time_str[:2]
                        time_key = f"{day}{month}{hour}"
                        
                        year_key = int(date_str[:4])
                        full_key = f"{year_key}_{time_key}"
                        time_to_file[full_key] = os.path.join(typhoon_dir, nc_file)
        
        # Pattern 2: Organized by year (e.g., Fused_Data_2018/)
        else:
            print("Detected year-based organization")
            years = self.df['year'].unique()
            
            for year in years:
                # Try pattern: Fused_Data_YYYY
                year_dir = os.path.join(cfg.FUSED_DATA_DIR, f"Fused_Data_{int(year)}")
                
                # Try pattern: YYYY
                if not os.path.exists(year_dir):
                    year_dir = os.path.join(cfg.FUSED_DATA_DIR, str(int(year)))
                
                if not os.path.exists(year_dir):
                    print(f"Warning: Directory not found for year {year}")
                    continue
                    
                nc_files = [f for f in os.listdir(year_dir) if f.endswith('.nc')]
                
                for nc_file in nc_files:
                    # Parse filename: era5_merged_20180208_20180208_0600_fused.nc
                    parts = nc_file.split('_')
                    if len(parts) >= 5:
                        date_str = parts[2]  # 20180208
                        time_str = parts[4]  # 0600
                        
                        # Convert to CSV time format: ddmmhh
                        month = date_str[4:6]
                        day = date_str[6:8]
                        hour = time_str[:2]
                        time_key = f"{day}{month}{hour}"
                        
                        year_key = int(date_str[:4])
                        full_key = f"{year_key}_{time_key}"
                        time_to_file[full_key] = os.path.join(year_dir, nc_file)
        
        print(f"Mapped {len(time_to_file)} time points to NC files")
        return time_to_file
    
    def _build_samples(self) -> List[Dict]:
        """Build valid training samples with masked timestamps"""
        samples = []
        
        # Group by typhoon ID
        grouped = self.df.groupby('typhoon_id')
        
        for typhoon_id, group in grouped:
            group = group.sort_values('time').reset_index(drop=True)
            
            # Need at least sequence_length + prediction_horizon timesteps
            min_length = self.sequence_length + self.prediction_horizon
            if len(group) < min_length:
                continue
            
            # Calculate cutoff point if masking last timesteps of entire typhoon
            if self.mask_last_timesteps_of_typhoon:
                total_timesteps = len(group)
                cutoff_idx = int(total_timesteps * (1 - self.mask_ratio))
                print(f"  {typhoon_id}: {total_timesteps} timesteps, using first {cutoff_idx} (masking last {total_timesteps - cutoff_idx})")
            else:
                cutoff_idx = len(group) - self.prediction_horizon + 1
            
            # Create samples with sliding window
            for i in range(self.sequence_length, cutoff_idx):
                # Get historical sequence
                hist_data = group.iloc[i-self.sequence_length:i]
                
                # Get future sequence (for prediction)
                future_data = group.iloc[i:i+self.prediction_horizon]
                
                # Check all timesteps have corresponding NC files
                valid = True
                nc_files = []
                
                for _, row in hist_data.iterrows():
                    year = int(row['year'])
                    time_key = f"{year}_{int(row['time']):06d}"
                    if time_key not in self.time_to_file:
                        valid = False
                        break
                    nc_files.append(self.time_to_file[time_key])
                
                if not valid:
                    continue
                
                # Calculate masking within sliding window
                if self.mask_last_timesteps_of_typhoon:
                    # When masking entire typhoon end, still mask within window for robustness
                    num_masked = int(self.sequence_length * 0.3)  # Lighter masking
                else:
                    # Standard masking within window
                    num_masked = int(self.sequence_length * self.mask_ratio)
                
                samples.append({
                    'typhoon_id': typhoon_id,
                    'typhoon_name': hist_data.iloc[-1]['typhoon_name'],
                    'nc_files': nc_files,
                    'historical_sequence': hist_data[['lat', 'lon', 'wind']].values,
                    'future_sequence': future_data[['lat', 'lon', 'wind']].values,
                    'year': int(hist_data.iloc[-1]['year']),
                    'time': int(hist_data.iloc[-1]['time']),
                    'num_masked': num_masked,
                    'is_late_stage': (i > cutoff_idx * 0.8) if self.mask_last_timesteps_of_typhoon else False
                })
        
        return samples
    
    def _load_nc_data(self, nc_file: str) -> np.ndarray:
        """Load NC file and convert to unified image tensor"""
        try:
            ds = xr.open_dataset(nc_file)
            
            # 1. Process ERA5 data
            era5_vars = ['z', 'r', 'q', 't', 'u', 'v', 'vo']  # 4-level variables
            era5_single_vars = ['u10m', 'v10m', 't2m', 'tcwv', 'sp', 'msl']  # single-level
            
            era5_channels = []
            
            # Multi-level variables (4 levels x 7 vars = 28 channels)
            for var in era5_vars:
                if var in ds:
                    data = ds[var].values  # shape: (4, 45, 49)
                    for level in range(data.shape[0]):
                        era5_channels.append(data[level])
            
            # Single-level variables (6 channels)
            for var in era5_single_vars:
                if var in ds:
                    era5_channels.append(ds[var].values)  # shape: (45, 49)
            
            # Stack ERA5 channels
            if len(era5_channels) > 0:
                era5_data = np.stack(era5_channels, axis=0)
            else:
                era5_data = np.zeros((34, 45, 49), dtype=np.float32)
            
            # 2. Process RAMMB/Himawari data
            hima_vars = ['himawari_tbb_13', 'himawari_albedo_03', 
                         'himawari_SAZ', 'himawari_SOZ']
            hima_channels = []
            
            for var in hima_vars:
                if var in ds:
                    hima_channels.append(ds[var].values)
            
            # Stack Himawari channels
            if len(hima_channels) > 0:
                hima_data = np.stack(hima_channels, axis=0)
            else:
                # Use default size if not found
                hima_data = np.zeros((4, 221, 241), dtype=np.float32)
            
            # 3. Resize to fixed size
            target_h, target_w = cfg.IMAGE_HEIGHT, cfg.IMAGE_WIDTH
            
            import cv2
            
            # Resize ERA5
            era5_resized = np.zeros((era5_data.shape[0], target_h, target_w), dtype=np.float32)
            for i in range(era5_data.shape[0]):
                era5_resized[i] = cv2.resize(era5_data[i], (target_w, target_h), 
                                            interpolation=cv2.INTER_LINEAR)
            
            # Resize Himawari
            hima_resized = np.zeros((hima_data.shape[0], target_h, target_w), dtype=np.float32)
            for i in range(hima_data.shape[0]):
                hima_resized[i] = cv2.resize(hima_data[i], (target_w, target_h), 
                                            interpolation=cv2.INTER_LINEAR)
            
            # 4. Concatenate all channels
            combined_data = np.concatenate([era5_resized, hima_resized], axis=0)
            
            # 5. Normalize
            combined_data = self._normalize(combined_data)
            
            ds.close()
            return combined_data.astype(np.float32)
            
        except Exception as e:
            print(f"Error loading {nc_file}: {e}")
            # Return zero data as fallback
            return np.zeros((38, cfg.IMAGE_HEIGHT, cfg.IMAGE_WIDTH), dtype=np.float32)
    
    def _normalize(self, data: np.ndarray) -> np.ndarray:
        """Channel-wise normalization"""
        normalized = np.zeros_like(data)
        for i in range(data.shape[0]):
            channel = data[i]
            mean = np.nanmean(channel)
            std = np.nanstd(channel)
            if std > 0:
                normalized[i] = (channel - mean) / std
            else:
                normalized[i] = channel - mean
        return normalized
    
    def _augment_image(self, image: np.ndarray) -> np.ndarray:
        """Image data augmentation"""
        if not self.augmentation:
            return image
        
        # Random horizontal flip
        if cfg.RANDOM_FLIP and np.random.rand() > 0.5:
            image = np.flip(image, axis=2).copy()
        
        # Random vertical flip
        if cfg.RANDOM_FLIP and np.random.rand() > 0.5:
            image = np.flip(image, axis=1).copy()
        
        # Add noise
        if cfg.NOISE_LEVEL > 0:
            noise = np.random.randn(*image.shape) * cfg.NOISE_LEVEL
            image = image + noise
        
        return image
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """
        Returns:
            images: Sequence of images, shape (seq_len, C, H, W)
            historical_path: Historical trajectory, shape (seq_len, 3)
            future_path: Future trajectory to predict, shape (pred_horizon, 3)
            metadata: Metadata dictionary with mask info
        """
        sample = self.samples[idx]
        
        # Load image sequence
        images = []
        for nc_file in sample['nc_files']:
            img = self._load_nc_data(nc_file)
            img = self._augment_image(img)
            images.append(img)
        
        # Stack images: (seq_len, C, H, W)
        images = np.stack(images, axis=0)
        
        # Get trajectories
        historical_path = sample['historical_sequence'].astype(np.float32)
        future_path = sample['future_sequence'].astype(np.float32)
        
        # Create mask for last few timesteps
        num_masked = sample['num_masked']
        mask = np.ones(self.sequence_length, dtype=np.float32)
        if num_masked > 0:
            mask[-num_masked:] = 0  # Mask last few timesteps
        
        # Convert to tensors
        images_tensor = torch.from_numpy(images).float()
        historical_tensor = torch.from_numpy(historical_path).float()
        future_tensor = torch.from_numpy(future_path).float()
        mask_tensor = torch.from_numpy(mask).float()
        
        # Metadata
        metadata = {
            'typhoon_id': sample['typhoon_id'],
            'typhoon_name': sample['typhoon_name'],
            'year': sample['year'],
            'time': sample['time'],
            'mask': mask_tensor,
            'num_masked': num_masked
        }
        
        return images_tensor, historical_tensor, future_tensor, metadata


def split_typhoons_by_id(csv_path: str, 
                          train_ratio: float = 0.7,
                          val_ratio: float = 0.15,
                          test_ratio: float = 0.15,
                          random_seed: int = 42,
                          filter_years: List[int] = None) -> Tuple[List[str], List[str], List[str]]:
    """
    Split typhoons into train/val/test sets by typhoon ID
    
    Args:
        csv_path: Path to CSV file with typhoon data
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        random_seed: Random seed for reproducibility
        filter_years: Optional list of years to include (filters out other years)
        
    Returns:
        train_ids, val_ids, test_ids: Lists of typhoon IDs
    """
    df = pd.read_csv(csv_path)
    
    # Filter by years if specified (only include typhoons from years with NC files)
    if filter_years is not None:
        df = df[df['year'].isin(filter_years)]
        print(f"Filtered to years {filter_years}: {len(df['typhoon_id'].unique())} typhoons")
    
    # Get unique typhoon IDs
    typhoon_ids = df['typhoon_id'].unique().tolist()
    
    # Shuffle
    np.random.seed(random_seed)
    np.random.shuffle(typhoon_ids)
    
    # Calculate split points
    n_total = len(typhoon_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    # Split
    train_ids = typhoon_ids[:n_train]
    val_ids = typhoon_ids[n_train:n_train+n_val]
    test_ids = typhoon_ids[n_train+n_val:]
    
    print(f"Total typhoons: {n_total}")
    print(f"Train: {len(train_ids)} ({len(train_ids)/n_total*100:.1f}%)")
    print(f"Val: {len(val_ids)} ({len(val_ids)/n_total*100:.1f}%)")
    print(f"Test: {len(test_ids)} ({len(test_ids)/n_total*100:.1f}%)")
    
    # Save split
    split_info = {
        'train_ids': train_ids,
        'val_ids': val_ids,
        'test_ids': test_ids,
        'random_seed': random_seed,
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio
    }
    
    split_path = './data_cache/typhoon_id_split.json'
    os.makedirs('./data_cache', exist_ok=True)
    with open(split_path, 'w') as f:
        json.dump(split_info, f, indent=2)
    
    print(f"\nSplit information saved to {split_path}")
    
    return train_ids, val_ids, test_ids


def custom_collate_fn_trajectory(batch):
    """Custom collate function for trajectory prediction"""
    images_list = []
    historical_list = []
    future_list = []
    metadata_list = []
    
    for images, historical, future, metadata in batch:
        images_list.append(images)
        historical_list.append(historical)
        future_list.append(future)
        metadata_list.append(metadata)
    
    # Stack tensors
    images_batch = torch.stack(images_list, dim=0)  # (batch, seq_len, C, H, W)
    historical_batch = torch.stack(historical_list, dim=0)  # (batch, seq_len, 3)
    future_batch = torch.stack(future_list, dim=0)  # (batch, pred_horizon, 3)
    
    return images_batch, historical_batch, future_batch, metadata_list


def create_trajectory_dataloaders(batch_size: int = None,
                                   num_workers: int = None,
                                   load_existing_split: bool = True):
    """
    Create dataloaders for trajectory prediction
    
    Args:
        batch_size: Batch size
        num_workers: Number of worker processes
        load_existing_split: Whether to load existing split or create new one
        
    Returns:
        train_loader, val_loader, test_loader
    """
    if batch_size is None:
        batch_size = cfg.BATCH_SIZE
    if num_workers is None:
        num_workers = cfg.NUM_WORKERS
    
    # Load or create split
    split_path = './data_cache/typhoon_id_split.json'
    
    if load_existing_split and os.path.exists(split_path):
        print(f"Loading existing split from {split_path}")
        with open(split_path, 'r') as f:
            split_info = json.load(f)
        train_ids = split_info['train_ids']
        val_ids = split_info['val_ids']
        test_ids = split_info['test_ids']
    else:
        print("Creating new split by typhoon ID...")
        # Detect available years
        available_years = []
        if os.path.exists(cfg.FUSED_DATA_DIR):
            for item in os.listdir(cfg.FUSED_DATA_DIR):
                item_path = os.path.join(cfg.FUSED_DATA_DIR, item)
                if os.path.isdir(item_path):
                    if 'Fused_Data_' in item:
                        year_str = item.replace('Fused_Data_', '')
                        try:
                            available_years.append(int(year_str))
                        except:
                            pass
                    elif item.isdigit() and len(item) == 4:
                        available_years.append(int(item))
        
        train_ids, val_ids, test_ids = split_typhoons_by_id(
            cfg.CSV_PATH,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            random_seed=cfg.RANDOM_SEED,
            filter_years=available_years if available_years else None
        )
    
    # Create datasets
    train_dataset = TyphoonTrajectoryDataset(
        typhoon_ids=train_ids,
        sequence_length=cfg.SEQUENCE_LENGTH,
        prediction_horizon=cfg.PREDICTION_HORIZON,
        mask_ratio=cfg.MASK_RATIO,
        augmentation=cfg.USE_AUGMENTATION,
        mask_last_timesteps_of_typhoon=cfg.MASK_LAST_TIMESTEPS_OF_TYPHOON
    )
    
    val_dataset = TyphoonTrajectoryDataset(
        typhoon_ids=val_ids,
        sequence_length=cfg.SEQUENCE_LENGTH,
        prediction_horizon=cfg.PREDICTION_HORIZON,
        mask_ratio=0.0,  # No masking for validation
        augmentation=False,
        mask_last_timesteps_of_typhoon=False  # Always False for validation
    )
    
    test_dataset = TyphoonTrajectoryDataset(
        typhoon_ids=test_ids,
        sequence_length=cfg.SEQUENCE_LENGTH,
        prediction_horizon=cfg.PREDICTION_HORIZON,
        mask_ratio=0.0,  # No masking for test
        augmentation=False,
        mask_last_timesteps_of_typhoon=False  # Always False for test
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=cfg.PIN_MEMORY,
        drop_last=True,
        collate_fn=custom_collate_fn_trajectory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=cfg.PIN_MEMORY,
        drop_last=False,
        collate_fn=custom_collate_fn_trajectory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=cfg.PIN_MEMORY,
        drop_last=False,
        collate_fn=custom_collate_fn_trajectory
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test dataset
    print("Testing Typhoon Trajectory Dataset...")
    
    # Create split
    train_ids, val_ids, test_ids = split_typhoons_by_id(cfg.CSV_PATH)
    
    # Create dataset
    dataset = TyphoonTrajectoryDataset(
        typhoon_ids=train_ids[:5],  # Test with first 5 typhoons
        sequence_length=8,
        prediction_horizon=4,
        mask_ratio=0.5
    )
    
    if len(dataset) > 0:
        images, historical, future, metadata = dataset[0]
        print(f"\nSample 0:")
        print(f"  Images shape: {images.shape}")
        print(f"  Historical path shape: {historical.shape}")
        print(f"  Future path shape: {future.shape}")
        print(f"  Metadata: {metadata}")
    else:
        print("No samples found!")

