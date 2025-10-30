# ✅ Updated Configuration - Using All Interpolated Timesteps

## What Changed

### Previous Config (TOO SHORT):
```python
SEQUENCE_LENGTH = 8        # 8 × 18 min = 2.4 hours
PREDICTION_HORIZON = 4     # 4 × 18 min = 1.2 hours
MASK_RATIO = 0.5           # 50% masking

Time coverage: 3.6 hours (nowcasting only)
```

### New Config (PROPER FORECASTING):
```python
SEQUENCE_LENGTH = 40       # 40 × 18 min = 12 hours HISTORY
PREDICTION_HORIZON = 80    # 80 × 18 min = 24 hours PREDICTION
MASK_RATIO = 0.3           # 30% masking (lighter for longer sequences)
TIMESTEP_INTERVAL_MINUTES = 18

Time coverage: 36 hours total (12h past + 24h future)
```

---

## Key Features

✅ **Uses ALL 18-minute intervals** - No downsampling
✅ **High temporal resolution** - Captures rapid typhoon changes
✅ **Proper forecasting horizon** - 24-hour prediction (industry standard)
✅ **Sufficient history** - 12 hours of context
✅ **Lighter masking** - 30% instead of 50% (better for long sequences)

---

## Data Impact

### Before (8/4 config):
```
Total samples: ~10,653 samples
15 out of 16 typhoons usable
Very short temporal coverage
```

### After (40/80 config):
```
Total samples: ~10,005 samples
15 out of 16 typhoons usable (1 too short)
Proper 24-hour forecast capability

Sample breakdown:
- 2018039N08151: 1,306 samples (12h→24h forecasts)
- 2018082N04147: 1,587 samples
- 2018153N12113: 883 samples
- ... and 12 more typhoons
```

---

## What This Means

### Input to Model:
```
Images: 40 timesteps × 38 channels × 64×64 pixels
├─ Timestep 1: t-12h (ERA5 + Himawari data)
├─ Timestep 2: t-11.7h
├─ ...
└─ Timestep 40: t-0h (current time)

Historical Path: 40 timesteps × (lat, lon, wind)
├─ Visible: First 28 timesteps (70%)
└─ Masked: Last 12 timesteps (30%)
```

### Output from Model:
```
Predictions: 80 timesteps × (lat, lon, wind)
├─ Timestep 1: t+0.3h
├─ Timestep 2: t+0.6h
├─ ...
└─ Timestep 80: t+24h

Full 24-hour trajectory forecast!
```

---

## Training Implications

### Memory Requirements:
```
Old: 8 timesteps → Low memory
New: 40 timesteps → ~5× more memory

Recommendation:
- Reduce BATCH_SIZE if OOM (64 → 32 or 16)
- Keep USE_AMP = True for efficiency
```

### Training Time:
```
Old: Fast (short sequences)
New: Slower (~3-5× longer per epoch)

But: Much better predictions!
Each sample covers 36 hours instead of 3.6 hours
```

---

## Sliding Window Example

### Typhoon SANBA (1,425 timesteps):

```
Sample 1:
History:  [t0 ─────── t39] (12 hours)
Predict:  [t40 ──────────────── t119] (24 hours)
          ↓
          Feb 8, 06:00 → Feb 9, 06:00

Sample 2: (shift by 1 timestep = 18 minutes)
History:  [t1 ─────── t40]
Predict:  [t41 ──────────────── t120]
          ↓
          Feb 8, 06:18 → Feb 9, 06:18

... continues sliding ...

Total samples: 1,306 different 24-hour forecasts
Each starting 18 minutes apart
```

---

## Masking Strategy

### With 40-timestep history:

```
Timesteps:  [1  2  3  4 ... 28 29 30 ... 38 39 40]
Mask:       [✓  ✓  ✓  ✓ ... ✓  ✗  ✗  ... ✗  ✗  ✗ ]
            └───── Visible (70%) ─────┘ └─ Masked (30%) ─┘

Model sees: 12h × 70% = 8.4 hours of history
Must predict: Last 3.6h of history + 24h future
```

This forces the model to rely on:
- Satellite imagery (atmospheric patterns)
- Early trajectory trends
- Rather than just extrapolating recent positions

---

## Expected Performance

### What to Expect:
```
24-hour forecast error: ~50-150 km
- Better for slow-moving typhoons
- Larger errors for rapid intensification
- Good at predicting general track direction

Typical operational forecasts:
- 24h: 100-150 km error
- 48h: 200-300 km error
- 72h: 300-500 km error
```

Your model predicts 24h, which is the sweet spot!

---

## Next Steps

1. **Test the setup:**
   ```bash
   python test_trajectory_setup.py
   ```

2. **Start training:**
   ```bash
   python train_trajectory.py
   ```

3. **Monitor memory usage:**
   - If GPU OOM → Reduce BATCH_SIZE in config.py
   - Current: BATCH_SIZE = 64
   - Try: BATCH_SIZE = 32 or 16

4. **Watch TensorBoard:**
   ```bash
   tensorboard --logdir=logs/
   ```

---

## Files Updated

✅ `config.py` - New SEQUENCE_LENGTH, PREDICTION_HORIZON, MASK_RATIO
✅ `dataset_trajectory.py` - Added mask_last_timesteps_of_typhoon option
✅ `MASKING_STRATEGY.md` - Documentation for both masking modes
✅ `check_new_config.py` - Analysis script for new config

---

## Summary

🎯 **Goal**: 24-hour typhoon trajectory forecasting
📊 **Data**: 10,005 samples using ALL 18-minute intervals
⚡ **Resolution**: High temporal resolution (no downsampling)
🎭 **Masking**: 30% for robustness
🌀 **Coverage**: 12h history → 24h future

**Ready to train a proper trajectory forecasting model!** 🚀

