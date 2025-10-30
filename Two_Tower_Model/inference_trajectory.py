"""
Inference script for typhoon trajectory prediction
Loads trained model and makes predictions on new data
"""
import os
import torch
import numpy as np
import pandas as pd
import xarray as xr
from typing import List, Dict, Tuple
import json

from config import cfg
from models_trajectory import build_trajectory_model
from dataset_trajectory import TyphoonTrajectoryDataset


class TyphoonTrajectoryPredictor:
    """Predictor for typhoon trajectories"""
    
    def __init__(self, checkpoint_path: str, device: torch.device = None):
        """
        Args:
            checkpoint_path: Path to trained model checkpoint
            device: Device to use for inference
        """
        if device is None:
            device = cfg.DEVICE
        
        self.device = device
        
        # Load model
        print(f"Loading model from {checkpoint_path}...")
        self.model = build_trajectory_model(
            use_pretrained=False,
            freeze_backbone=False
        )
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        print(f"Model loaded successfully!")
        print(f"  Epoch: {checkpoint['epoch']}")
        print(f"  Best validation distance: {checkpoint['best_val_distance']:.2f} km")
    
    def load_nc_sequence(self, nc_files: List[str]) -> np.ndarray:
        """
        Load sequence of NC files
        
        Args:
            nc_files: List of paths to NC files
        Returns:
            images: (seq_len, 38, 64, 64) array
        """
        images = []
        
        for nc_file in nc_files:
            img = self._load_single_nc(nc_file)
            images.append(img)
        
        return np.stack(images, axis=0)
    
    def _load_single_nc(self, nc_file: str) -> np.ndarray:
        """Load single NC file"""
        try:
            ds = xr.open_dataset(nc_file)
            
            # Process ERA5 data
            era5_vars = ['z', 'r', 'q', 't', 'u', 'v', 'vo']
            era5_single_vars = ['u10m', 'v10m', 't2m', 'tcwv', 'sp', 'msl']
            
            era5_channels = []
            
            # Multi-level variables
            for var in era5_vars:
                if var in ds:
                    data = ds[var].values
                    for level in range(data.shape[0]):
                        era5_channels.append(data[level])
            
            # Single-level variables
            for var in era5_single_vars:
                if var in ds:
                    era5_channels.append(ds[var].values)
            
            era5_data = np.stack(era5_channels, axis=0)
            
            # Process RAMMB data
            hima_vars = ['himawari_tbb_13', 'himawari_albedo_03', 
                         'himawari_SAZ', 'himawari_SOZ']
            hima_channels = []
            
            for var in hima_vars:
                if var in ds:
                    hima_channels.append(ds[var].values)
            
            hima_data = np.stack(hima_channels, axis=0)
            
            # Resize to fixed size
            import cv2
            target_h, target_w = cfg.IMAGE_HEIGHT, cfg.IMAGE_WIDTH
            
            era5_resized = np.zeros((era5_data.shape[0], target_h, target_w), dtype=np.float32)
            for i in range(era5_data.shape[0]):
                era5_resized[i] = cv2.resize(era5_data[i], (target_w, target_h), 
                                            interpolation=cv2.INTER_LINEAR)
            
            hima_resized = np.zeros((hima_data.shape[0], target_h, target_w), dtype=np.float32)
            for i in range(hima_data.shape[0]):
                hima_resized[i] = cv2.resize(hima_data[i], (target_w, target_h), 
                                            interpolation=cv2.INTER_LINEAR)
            
            # Concatenate
            combined_data = np.concatenate([era5_resized, hima_resized], axis=0)
            
            # Normalize
            normalized = np.zeros_like(combined_data)
            for i in range(combined_data.shape[0]):
                channel = combined_data[i]
                mean = np.nanmean(channel)
                std = np.nanstd(channel)
                if std > 0:
                    normalized[i] = (channel - mean) / std
                else:
                    normalized[i] = channel - mean
            
            ds.close()
            return normalized.astype(np.float32)
            
        except Exception as e:
            print(f"Error loading {nc_file}: {e}")
            return np.zeros((38, cfg.IMAGE_HEIGHT, cfg.IMAGE_WIDTH), dtype=np.float32)
    
    @torch.no_grad()
    def predict(self, 
                nc_files: List[str],
                historical_path: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Predict typhoon trajectory
        
        Args:
            nc_files: List of NC file paths (sequence_length)
            historical_path: Historical trajectory array (sequence_length, 3) [lat, lon, wind]
        
        Returns:
            predictions: Dictionary with predicted trajectory
        """
        # Load images
        images = self.load_nc_sequence(nc_files)
        
        # Convert to tensors
        images_tensor = torch.from_numpy(images).unsqueeze(0).float().to(self.device)
        path_tensor = torch.from_numpy(historical_path).unsqueeze(0).float().to(self.device)
        
        # Predict
        predictions = self.model(images_tensor, path_tensor)
        
        # Convert to numpy
        predictions_np = predictions.cpu().numpy()[0]  # (pred_horizon, 3)
        
        return {
            'latitude': predictions_np[:, 0],
            'longitude': predictions_np[:, 1],
            'wind_speed': predictions_np[:, 2],
            'full_trajectory': predictions_np
        }
    
    def predict_typhoon_from_dataset(self, typhoon_id: str, time_idx: int = 0) -> Dict:
        """
        Predict trajectory for a typhoon from the dataset
        
        Args:
            typhoon_id: Typhoon ID
            time_idx: Which time point to predict from (default: first available)
        
        Returns:
            predictions: Dictionary with predictions and ground truth
        """
        # Load dataset for this typhoon
        dataset = TyphoonTrajectoryDataset(
            typhoon_ids=[typhoon_id],
            sequence_length=cfg.SEQUENCE_LENGTH,
            prediction_horizon=cfg.PREDICTION_HORIZON,
            mask_ratio=0.0,
            augmentation=False
        )
        
        if len(dataset) == 0:
            raise ValueError(f"No data found for typhoon {typhoon_id}")
        
        # Get sample
        if time_idx >= len(dataset):
            time_idx = len(dataset) - 1
        
        images, historical, future, metadata = dataset[time_idx]
        
        # Predict
        images_tensor = images.unsqueeze(0).to(self.device)
        historical_tensor = historical.unsqueeze(0).to(self.device)
        
        predictions = self.model(images_tensor, historical_tensor)
        predictions_np = predictions.cpu().numpy()[0]
        
        # Ground truth
        future_np = future.numpy()
        
        # Compute errors
        from loss_trajectory import compute_trajectory_metrics
        metrics = compute_trajectory_metrics(predictions, future.unsqueeze(0).to(self.device))
        
        return {
            'typhoon_id': metadata['typhoon_id'],
            'typhoon_name': metadata['typhoon_name'],
            'prediction_time': metadata['time'],
            'historical_path': historical.numpy(),
            'predicted_path': predictions_np,
            'ground_truth': future_np,
            'metrics': metrics
        }


def visualize_prediction(result: Dict, save_path: str = None):
    """
    Visualize prediction vs ground truth
    
    Args:
        result: Result dictionary from predict_typhoon_from_dataset
        save_path: Path to save figure (optional)
    """
    try:
        import matplotlib.pyplot as plt
        
        historical = result['historical_path']
        predicted = result['predicted_path']
        ground_truth = result['ground_truth']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot trajectory
        ax1.plot(historical[:, 1], historical[:, 0], 'b-o', label='Historical', linewidth=2)
        ax1.plot(predicted[:, 1], predicted[:, 0], 'r-o', label='Predicted', linewidth=2)
        ax1.plot(ground_truth[:, 1], ground_truth[:, 0], 'g-o', label='Ground Truth', linewidth=2)
        
        # Mark start and end
        ax1.plot(historical[-1, 1], historical[-1, 0], 'bs', markersize=10, label='Current')
        ax1.plot(ground_truth[-1, 1], ground_truth[-1, 0], 'gs', markersize=10)
        
        ax1.set_xlabel('Longitude', fontsize=12)
        ax1.set_ylabel('Latitude', fontsize=12)
        ax1.set_title(f'{result["typhoon_name"]} - Trajectory\nAvg Error: {result["metrics"]["avg_distance_km"]:.1f} km', 
                     fontsize=14)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Plot intensity
        timesteps = np.arange(len(historical))
        future_timesteps = np.arange(len(historical), len(historical) + len(predicted))
        
        ax2.plot(timesteps, historical[:, 2], 'b-o', label='Historical', linewidth=2)
        ax2.plot(future_timesteps, predicted[:, 2], 'r-o', label='Predicted', linewidth=2)
        ax2.plot(future_timesteps, ground_truth[:, 2], 'g-o', label='Ground Truth', linewidth=2)
        
        ax2.set_xlabel('Timestep', fontsize=12)
        ax2.set_ylabel('Wind Speed (kt)', fontsize=12)
        ax2.set_title(f'Intensity\nMAE: {result["metrics"]["intensity_mae"]:.1f} kt', fontsize=14)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
        
    except ImportError:
        print("Matplotlib not installed. Install with: pip install matplotlib")


def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Typhoon Trajectory Prediction Inference')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/trajectory_best.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--typhoon_id', type=str, help='Typhoon ID to predict')
    parser.add_argument('--time_idx', type=int, default=0, 
                       help='Time index in typhoon lifecycle')
    parser.add_argument('--save_fig', type=str, help='Path to save visualization')
    
    args = parser.parse_args()
    
    # Check if checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint not found: {args.checkpoint}")
        print("Please train the model first: python train_trajectory.py")
        return
    
    # Create predictor
    print("="*80)
    print("Typhoon Trajectory Prediction - Inference")
    print("="*80)
    
    predictor = TyphoonTrajectoryPredictor(args.checkpoint)
    
    if args.typhoon_id:
        # Predict specific typhoon
        print(f"\nPredicting trajectory for typhoon {args.typhoon_id}...")
        try:
            result = predictor.predict_typhoon_from_dataset(
                args.typhoon_id, 
                args.time_idx
            )
            
            print(f"\nResults:")
            print(f"  Typhoon: {result['typhoon_name']} ({result['typhoon_id']})")
            print(f"  Average distance error: {result['metrics']['avg_distance_km']:.2f} km")
            print(f"  Position RMSE: {result['metrics']['position_rmse']:.4f}°")
            print(f"  Intensity MAE: {result['metrics']['intensity_mae']:.2f} kt")
            
            print(f"\nPredicted 24h trajectory:")
            for i, (lat, lon, wind) in enumerate(result['predicted_path']):
                print(f"  t+{(i+1)*6}h: {lat:.2f}°N, {lon:.2f}°E, {wind:.1f} kt")
            
            # Visualize
            save_path = args.save_fig if args.save_fig else f"outputs/{args.typhoon_id}_prediction.png"
            visualize_prediction(result, save_path)
            
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
    else:
        # Demo: predict random typhoon from test set
        print("\nNo typhoon_id specified. Running demo with random test typhoon...")
        
        # Load test IDs
        split_path = 'data_cache/typhoon_id_split.json'
        if os.path.exists(split_path):
            with open(split_path, 'r') as f:
                split_info = json.load(f)
            
            test_ids = split_info['test_ids']
            
            if len(test_ids) > 0:
                demo_id = test_ids[0]
                print(f"Using test typhoon: {demo_id}")
                
                try:
                    result = predictor.predict_typhoon_from_dataset(demo_id)
                    
                    print(f"\nResults:")
                    print(f"  Typhoon: {result['typhoon_name']} ({result['typhoon_id']})")
                    print(f"  Average distance error: {result['metrics']['avg_distance_km']:.2f} km")
                    print(f"  Position RMSE: {result['metrics']['position_rmse']:.4f}°")
                    print(f"  Intensity MAE: {result['metrics']['intensity_mae']:.2f} kt")
                    
                    save_path = f"outputs/{demo_id}_prediction.png"
                    visualize_prediction(result, save_path)
                    
                except Exception as e:
                    print(f"Error: {e}")
            else:
                print("No test typhoons available")
        else:
            print("Split file not found. Please run training first.")


if __name__ == "__main__":
    main()

