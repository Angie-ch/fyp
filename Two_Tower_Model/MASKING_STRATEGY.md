# Masking Strategy for Typhoon Trajectory Prediction

## Two Masking Modes

### Mode 1: Mask Within Sliding Window (Default)
**`MASK_LAST_TIMESTEPS_OF_TYPHOON = False`**

Masks the last N% of timesteps **within each sliding window**.

```
Typhoon SANBA: 1425 timesteps total
┌───────────────────────────────────────────────────────┐
│ t0  t1  t2  t3  t4 ... t1420 t1421 t1422 t1423 t1424 │
└───────────────────────────────────────────────────────┘

Sample 1: (early stage)
├─ History ──┤
[t0,t1,t2,t3,t4,t5,t6,t7] → Predict [t8,t9,t10,t11]
[✓ ✓ ✓ ✓ ✗ ✗ ✗ ✗]  ← Mask last 4 within window
 └ visible ┘ └masked┘

Sample 500: (mid stage)
├─ History ──┤
[t500...t507] → Predict [t508...t511]
[✓ ✓ ✓ ✓ ✗ ✗ ✗ ✗]  ← Mask last 4 within window

Sample 1400: (late stage)
├─ History ──┤
[t1400...t1407] → Predict [t1408...t1411]
[✓ ✓ ✓ ✓ ✗ ✗ ✗ ✗]  ← Mask last 4 within window

Result: ~1,413 training samples
All lifecycle stages included in training
```

**Use Case:**
- Standard trajectory forecasting
- Model learns from entire typhoon lifecycle
- Good for general prediction

---

### Mode 2: Mask Last Timesteps of Entire Typhoon
**`MASK_LAST_TIMESTEPS_OF_TYPHOON = True`**

Excludes the last N% of **entire typhoon lifecycle** from training.

```
Typhoon SANBA: 1425 timesteps total
MASK_RATIO = 0.5 (50%)

┌─────────────────────────────┬─────────────────────────┐
│ First 50% (Training zone)   │ Last 50% (Held out)     │
│ t0 ... t712                  │ t713 ... t1424          │
└─────────────────────────────┴─────────────────────────┘
                              ↑
                         Cutoff point

Sample 1: (early stage) ✓
├─ History ──┤
[t0,t1,t2,t3,t4,t5,t6,t7] → Predict [t8,t9,t10,t11]
[✓ ✓ ✓ ✓ ✓ ✗ ✗ ✗]  ← Lighter masking (30%)

Sample 500: (mid stage) ✓
├─ History ──┤
[t500...t507] → Predict [t508...t511]
[✓ ✓ ✓ ✓ ✓ ✗ ✗ ✗]

Sample 700: (before cutoff) ✓
├─ History ──┤
[t700...t707] → Predict [t708...t711]
[✓ ✓ ✓ ✓ ✓ ✗ ✗ ✗]

Sample 750: (after cutoff) ✗ EXCLUDED
Sample 1400: (late stage) ✗ EXCLUDED

Result: ~700 training samples
Late-stage lifecycle EXCLUDED from training
```

**Use Case:**
- Prevent overfitting to dissipation phase
- Test model on "unseen" late-stage typhoons
- Simulates early forecast scenario
- Useful if late-stage data quality is poor

---

## Comparison for Your Data

### Typhoon SANBA (2018039N08151):

#### Mode 1 (Default):
```
Total timesteps: 1425
Training samples: ~1,413
Coverage: Entire lifecycle (formation → dissipation)
Masking: 50% within each 8-timestep window
```

#### Mode 2 (Mask Last Timesteps):
```
Total timesteps: 1425
Cutoff at: 712 (50%)
Training samples: ~700
Coverage: Formation → peak only
Late stage: HELD OUT for testing
Masking: 30% within each window (lighter)
```

---

## Time Coverage with 18-minute Intervals

**Current Config (Too Short!):**
```
SEQUENCE_LENGTH = 8
PREDICTION_HORIZON = 4

History: 8 × 18 min = 2.4 hours
Future: 4 × 18 min = 1.2 hours
Total: 3.6 hours (NOWCASTING)
```

**Recommended for 24-hour Forecast:**
```
Option A: Use more timesteps
SEQUENCE_LENGTH = 40      # 12 hours history
PREDICTION_HORIZON = 80   # 24 hours prediction

Option B: Downsample to 6-hour intervals
Take every 20th frame
SEQUENCE_LENGTH = 8       # 48 hours history
PREDICTION_HORIZON = 4    # 24 hours prediction
```

---

## How to Enable

### In `config.py`:
```python
# Mask within sliding window (default)
MASK_LAST_TIMESTEPS_OF_TYPHOON = False
MASK_RATIO = 0.5  # 50% masking

# OR: Mask last timesteps of entire typhoon
MASK_LAST_TIMESTEPS_OF_TYPHOON = True
MASK_RATIO = 0.5  # Exclude last 50% of lifecycle
```

### Effect on Training:
```python
Mode 1: All 7 typhoons, entire lifecycle
  → 3,680 samples

Mode 2: All 7 typhoons, first 50% only  
  → ~1,840 samples
  → Test on "unseen" late stages
```

---

## Recommendation

**For your interpolated data:**

1. **First, fix the time scale issue:**
   ```python
   # You need longer sequences for meaningful forecasts
   SEQUENCE_LENGTH = 40      # 12h history
   PREDICTION_HORIZON = 80   # 24h forecast
   ```

2. **Then choose masking strategy:**
   ```python
   # Start with Mode 1 (default) for full lifecycle learning
   MASK_LAST_TIMESTEPS_OF_TYPHOON = False
   MASK_RATIO = 0.5
   
   # Later, try Mode 2 to test generalization
   MASK_LAST_TIMESTEPS_OF_TYPHOON = True
   MASK_RATIO = 0.3  # Exclude last 30% only
   ```

---

## Summary

| Feature | Mode 1 | Mode 2 |
|---------|--------|--------|
| Training samples | All lifecycle stages | Early/mid stages only |
| Sample count | Maximum | Reduced by (1-mask_ratio) |
| Masking level | 50% within window | 30% within window |
| Use case | General forecasting | Overfitting prevention |
| Test coverage | New typhoons | Late-stage + new typhoons |

Both modes still mask within each sliding window for robustness!

