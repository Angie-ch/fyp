# Typhoon Trajectory Prediction with Two-Tower Model

A multimodal two-tower deep learning model for typhoon trajectory prediction using ERA5 reanalysis data and RAMMB satellite imagery.

## Features

- **Multimodal Fusion**: Combines ERA5 meteorological data (34 channels) with RAMMB/Himawari satellite imagery (4 channels)
- **Two-Tower Architecture**: 
  - Image Tower: ResNet50 for processing spatial meteorological and satellite data
  - Path Tower: LSTM/Transformer for processing historical trajectory sequences
- **Trajectory Prediction**: Predicts future typhoon positions (lat, lon) and intensity (wind speed)
- **Typhoon ID-based Splitting**: Proper train/val/test split by typhoon ID to prevent data leakage
- **Timestamp Masking**: Masks last few historical timesteps during training for robust learning
- **Contrastive Learning**: Optional contrastive loss to align image and trajectory embeddings

## Data Structure

### Input Data
```
D:\Fused_Data_final\
├── Fused_Data_2018\
│   ├── era5_merged_20180208_20180208_0600_fused.nc
│   └── ...
├── Fused_Data_2019\
├── Fused_Data_2020\
└── Fused_Data_2021\

D:\ibtracs\
└── processed_typhoon_tracks.csv
```

### NC File Contents
Each NC file contains:
- **ERA5 variables** (multi-level at 1000, 925, 850, 700 hPa):
  - `z`: Geopotential height
  - `r`: Relative humidity
  - `q`: Specific humidity
  - `t`: Temperature
  - `u`, `v`: Wind components
  - `vo`: Vorticity
- **ERA5 surface variables**:
  - `u10m`, `v10m`: 10m winds
  - `t2m`: 2m temperature
  - `tcwv`: Total column water vapor
  - `sp`: Surface pressure
  - `msl`: Mean sea level pressure
- **RAMMB/Himawari variables**:
  - `himawari_tbb_13`: Brightness temperature (channel 13)
  - `himawari_albedo_03`: Albedo (channel 3)
  - `himawari_SAZ`: Solar azimuth angle
  - `himawari_SOZ`: Solar zenith angle

### CSV Format
`processed_typhoon_tracks.csv` should contain:
- `typhoon_id`: Unique typhoon identifier
- `typhoon_name`: Typhoon name
- `year`: Year
- `time`: Time in format ddmmhh (e.g., 080218 = 08 Feb 18:00)
- `lat`: Latitude
- `lon`: Longitude
- `wind`: Maximum sustained wind speed

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Required packages:
# - torch >= 1.12
# - torchvision
# - xarray
# - netCDF4
# - pandas
# - numpy
# - opencv-python
# - tensorboard
# - tqdm
```

## Configuration

Edit `config.py` to set your paths and hyperparameters:

```python
# Key parameters for trajectory prediction
FUSED_DATA_DIR = r"D:\Fused_Data_final"
CSV_PATH = r"D:\ibtracs\processed_typhoon_tracks.csv"

SEQUENCE_LENGTH = 8  # Historical timesteps
PREDICTION_HORIZON = 4  # Future timesteps to predict
MASK_RATIO = 0.5  # Ratio of historical timesteps to mask

# Data splitting
SPLIT_BY_TYPHOON_ID = True
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Model architecture
IMAGE_TOWER_TYPE = "resnet50"
PATH_TOWER_TYPE = "lstm"
EMBEDDING_DIM = 512

# Loss weights
POSITION_WEIGHT = 1.0
INTENSITY_WEIGHT = 1.0
CONTRASTIVE_WEIGHT = 0.1
USE_HAVERSINE_LOSS = True  # Use geographic distance
```

## Usage

### 1. Prepare Data Split

First, create the train/val/test split by typhoon ID:

```bash
python dataset_trajectory.py
```

This will:
- Load all typhoon IDs from the CSV
- Split them into train (70%), val (15%), test (15%)
- Save split information to `data_cache/typhoon_id_split.json`

### 2. Train the Model

```bash
python train_trajectory.py
```

This will:
- Load the typhoon ID split
- Create datasets with timestamp masking
- Train the two-tower trajectory prediction model
- Save checkpoints to `checkpoints/`
- Log training progress to TensorBoard

### 3. Monitor Training

```bash
tensorboard --logdir=logs/
```

View metrics including:
- Total loss, trajectory loss, position loss, intensity loss
- Average distance error (km)
- Position MAE/RMSE, Intensity MAE/RMSE
- Per-timestep distance errors

### 4. Evaluate Model

The model is automatically evaluated on the test set after training. Results are saved to:
- `checkpoints/trajectory_best.pth`: Best model (lowest validation distance)
- `outputs/trajectory_training_history.json`: Full training history

## Model Architecture

### Image Tower
```
Input: (batch, seq_len, 38, 64, 64)
  ↓
ResNet50 Backbone (modified first conv for 38 channels)
  ↓
Global Average Pooling
  ↓
Projection Head: Linear(2048 → 512) + ReLU + Dropout + Linear(512 → 512)
  ↓
Output: (batch, seq_len, 512) → use last timestep → (batch, 512)
```

### Path Tower
```
Input: (batch, seq_len, 3)  [lat, lon, wind]
  ↓
Bidirectional LSTM (256 hidden × 2 layers)
  ↓
Concatenate forward & backward final hidden states
  ↓
Projection Head: Linear(512 → 512) + ReLU + Dropout + Linear(512 → 512)
  ↓
Output: (batch, 512)
```

### Fusion & Decoder
```
Image Embedding (512) + Path Embedding (512)
  ↓
Fusion Layer: Linear(1024 → 512) + ReLU + Dropout + Linear(512 → 512)
  ↓
LSTM Decoder (256 hidden × 2 layers)
  ↓
Output Projection: Linear(256 → 3)
  ↓
Output: (batch, pred_horizon, 3)  [lat, lon, wind]
```

## Loss Functions

### Trajectory Loss
- **Position Loss**: Haversine distance between predicted and true lat/lon (km)
- **Intensity Loss**: MSE for wind speed prediction
- **Combined**: `position_weight × position_loss + intensity_weight × intensity_loss`

### Contrastive Loss (Optional)
- InfoNCE loss to align image and path embeddings
- Helps learn better representations for both modalities

### Time-Weighted Loss (Optional)
- Applies exponential decay to future timesteps
- Focuses more on near-term predictions
- Decay factor: `time_decay` (default 0.9)

## Evaluation Metrics

- **Position MAE/RMSE**: Mean absolute/root mean squared error for lat/lon
- **Intensity MAE/RMSE**: Mean absolute/root mean squared error for wind speed
- **Average Distance (km)**: Haversine distance between predicted and true positions
- **Per-timestep Distance**: Distance error at each prediction horizon (t+1, t+2, etc.)

## Key Features

### Timestamp Masking
During training, the last `MASK_RATIO` × `SEQUENCE_LENGTH` timesteps are masked:
- Forces model to learn from incomplete sequences
- Improves robustness to missing data
- Better generalization to real prediction scenarios

### Typhoon ID-based Splitting
- Ensures no data leakage between train/val/test
- Each typhoon's entire lifecycle is in one split
- More realistic evaluation of model performance

### Mixed Precision Training
- Uses automatic mixed precision (AMP) for faster training
- Reduces memory usage
- Maintains model accuracy

## Tips for Best Performance

1. **Data Quality**: Ensure NC files and CSV are properly aligned
2. **Sequence Length**: Longer sequences (8-12) generally work better
3. **Prediction Horizon**: Start with 4-6 timesteps (24-36 hours)
4. **Loss Weights**: Adjust based on your priority (position vs intensity)
5. **Learning Rate**: Use warmup for stable training
6. **Augmentation**: Enable for better generalization

## Troubleshooting

### "No samples found!"
- Check that `FUSED_DATA_DIR` contains NC files
- Verify CSV time format matches NC file timestamps
- Ensure typhoon IDs in CSV match data availability

### Out of Memory
- Reduce `BATCH_SIZE`
- Reduce `SEQUENCE_LENGTH` or `IMAGE_HEIGHT`/`IMAGE_WIDTH`
- Enable `USE_AMP = True`

### Poor Performance
- Check data normalization
- Increase `NUM_EPOCHS`
- Adjust loss weights
- Try different model architectures (transformer vs lstm)

## Citation

If you use this code for research, please cite:

```bibtex
@software{typhoon_trajectory_two_tower,
  title={Two-Tower Model for Typhoon Trajectory Prediction},
  author={Your Name},
  year={2025},
  description={Multimodal deep learning for typhoon forecasting using ERA5 and satellite data}
}
```

## License

[Your License Here]

## Contact

[Your Contact Information]

