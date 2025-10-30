# Quick Start Guide - Typhoon Trajectory Prediction

This guide will help you get started with typhoon trajectory prediction using the two-tower model.

## Prerequisites

1. **Python Environment**: Python 3.8+
2. **GPU**: CUDA-capable GPU recommended (but CPU works too)
3. **Data**: NC files with ERA5 + RAMMB data and typhoon track CSV

## Step-by-Step Setup

### 1. Install Dependencies

```bash
pip install torch torchvision xarray netCDF4 pandas numpy opencv-python tensorboard tqdm
```

Or use the requirements file:
```bash
pip install -r requirements.txt
```

### 2. Configure Paths

Edit `config.py` and update these paths:

```python
# Update these to your data locations
FUSED_DATA_DIR = r"D:\Fused_Data_final"  # Your NC files directory
CSV_PATH = r"D:\ibtracs\processed_typhoon_tracks.csv"  # Your track CSV
```

### 3. Verify Setup

Run the test script to check everything is working:

```bash
python test_trajectory_setup.py
```

This will test:
- ✓ Package installations
- ✓ Data availability
- ✓ Model creation
- ✓ Loss functions
- ✓ Dataset creation

### 4. Create Train/Val/Test Split

The split is created automatically when you first run training, or you can create it manually:

```bash
python -c "from dataset_trajectory import split_typhoons_by_id; from config import cfg; split_typhoons_by_id(cfg.CSV_PATH)"
```

This creates `data_cache/typhoon_id_split.json` with typhoon IDs for each split.

### 5. Train the Model

```bash
python train_trajectory.py
```

Training will:
- Load data split by typhoon ID
- Create datasets with timestamp masking
- Train the two-tower model
- Save checkpoints every 5 epochs
- Save best model based on validation distance error

### 6. Monitor Training

Open TensorBoard in another terminal:

```bash
tensorboard --logdir=logs/
```

Then open http://localhost:6006 in your browser to see:
- Loss curves (total, trajectory, position, intensity, contrastive)
- Distance errors over time
- Per-timestep prediction accuracy
- Learning rate schedule

## Key Configuration Options

### Model Architecture

```python
IMAGE_TOWER_TYPE = "resnet50"  # Options: resnet18, resnet34, resnet50
PATH_TOWER_TYPE = "lstm"       # Options: lstm, transformer
EMBEDDING_DIM = 512            # Embedding dimension
```

### Training Settings

```python
BATCH_SIZE = 64                # Batch size (reduce if OOM)
NUM_EPOCHS = 100               # Number of training epochs
LEARNING_RATE = 1e-4           # Learning rate
USE_AMP = True                 # Mixed precision training
```

### Trajectory Prediction

```python
SEQUENCE_LENGTH = 8            # Historical timesteps (e.g., 8 × 6h = 48h history)
PREDICTION_HORIZON = 4         # Future timesteps (e.g., 4 × 6h = 24h forecast)
MASK_RATIO = 0.5               # Mask last 50% of history during training
```

### Loss Weights

```python
POSITION_WEIGHT = 1.0          # Weight for lat/lon prediction
INTENSITY_WEIGHT = 1.0         # Weight for wind speed prediction
CONTRASTIVE_WEIGHT = 0.1       # Weight for contrastive loss
USE_HAVERSINE_LOSS = True      # Use geographic distance (recommended)
```

## Expected Performance

### Training Time
- **GPU (RTX 3090)**: ~2-3 seconds per batch (batch_size=64)
- **CPU**: ~20-30 seconds per batch (batch_size=16)

### Typical Results
After 100 epochs, you should expect:
- **24h forecast**: ~50-100 km average distance error
- **Position RMSE**: ~0.5-1.0 degrees
- **Intensity MAE**: ~10-15 kt

(These are rough estimates; actual performance depends on your data quality and model configuration)

## Output Files

After training, you'll find:

```
checkpoints/
├── trajectory_best.pth           # Best model (lowest validation distance)
├── trajectory_latest.pth         # Latest checkpoint
└── trajectory_epoch_*.pth        # Periodic checkpoints

outputs/
└── trajectory_training_history.json  # Full training history

logs/
└── trajectory_YYYYMMDD_HHMMSS/  # TensorBoard logs
```

## Common Issues

### Issue 1: "No samples found!"

**Cause**: NC files and CSV timestamps don't match

**Solution**:
- Check NC filename format: `era5_merged_YYYYMMDD_YYYYMMDD_HHMM_fused.nc`
- Check CSV time format: `ddmmhh` (e.g., 080218 for Feb 8 18:00)
- Verify years in CSV match NC file directories

### Issue 2: Out of Memory

**Solution**:
```python
# In config.py, reduce these:
BATCH_SIZE = 32  # or 16
IMAGE_HEIGHT = 32  # from 64
IMAGE_WIDTH = 32   # from 64
```

### Issue 3: Model not learning

**Solution**:
- Check data normalization (should be channel-wise z-score)
- Increase learning rate: `LEARNING_RATE = 2e-4`
- Reduce mask ratio: `MASK_RATIO = 0.3`
- Enable data augmentation: `USE_AUGMENTATION = True`

### Issue 4: Training too slow

**Solution**:
```python
USE_AMP = True        # Enable mixed precision
NUM_WORKERS = 4       # Use multiple data loading workers
BATCH_SIZE = 128      # Increase batch size (if memory allows)
```

## Advanced Usage

### Resume Training from Checkpoint

```python
# In train_trajectory.py, add before training:
checkpoint = torch.load('checkpoints/trajectory_latest.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
start_epoch = checkpoint['epoch'] + 1
```

### Custom Loss Weights

Adjust based on your priorities:
```python
# Prioritize position accuracy
POSITION_WEIGHT = 2.0
INTENSITY_WEIGHT = 0.5

# Prioritize intensity accuracy
POSITION_WEIGHT = 0.5
INTENSITY_WEIGHT = 2.0
```

### Use Transformer Path Tower

```python
PATH_TOWER_TYPE = "transformer"
TRANSFORMER_HEADS = 8
TRANSFORMER_LAYERS = 4
TRANSFORMER_DIM = 256
```

## Inference

To use the trained model for prediction:

```python
import torch
from models_trajectory import build_trajectory_model
from config import cfg

# Load model
model = build_trajectory_model()
checkpoint = torch.load('checkpoints/trajectory_best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Prepare input
# images: (1, seq_len, 38, 64, 64)
# paths: (1, seq_len, 3)

with torch.no_grad():
    predictions = model(images, paths)
    # predictions: (1, pred_horizon, 3) - [lat, lon, wind]

print(f"24h forecast:")
print(f"  Latitude: {predictions[0, 3, 0]:.2f}°")
print(f"  Longitude: {predictions[0, 3, 1]:.2f}°")
print(f"  Wind speed: {predictions[0, 3, 2]:.2f} kt")
```

## Next Steps

1. **Experiment with architectures**: Try different backbone networks and path encoders
2. **Tune hyperparameters**: Adjust learning rate, loss weights, sequence length
3. **Add features**: Include SST, wind shear, or other environmental variables
4. **Ensemble models**: Combine multiple models for better predictions
5. **Analyze errors**: Identify which typhoon types or conditions are hardest to predict

## Getting Help

If you encounter issues:

1. Run `python test_trajectory_setup.py` to diagnose problems
2. Check TensorBoard logs for training anomalies
3. Review data preprocessing in `dataset_trajectory.py`
4. Verify model architecture in `models_trajectory.py`

## Performance Tips

### For Best Accuracy:
- Use longer sequences (12-16 timesteps)
- Increase model size (ResNet50, larger embedding)
- Train longer (150-200 epochs)
- Use ensemble of multiple models

### For Faster Training:
- Use smaller model (ResNet18)
- Reduce sequence length (6 timesteps)
- Enable mixed precision (AMP)
- Use multiple GPUs (data parallel)

### For Production:
- Export to ONNX for faster inference
- Quantize model to INT8
- Use TensorRT for GPU inference
- Implement caching for repeated predictions

Good luck with your typhoon trajectory predictions! 🌀

