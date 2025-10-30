# 台风预测系统

基于深度学习的台风路径预测系统，结合LSTM短期预测和Diffusion长期预测。

## 📋 系统架构

```
台风预测系统
├── 双塔模型 (已训练) → 提取1024维embedding
├── LSTM预测器 → 短期预测 (6-12小时)
└── Diffusion预测器 → 长期预测 (24小时, Ensemble)
```

## 🚀 快速开始

### 1. 环境配置

```bash
# 安装依赖
pip install -r requirements.txt

# 或使用conda
conda create -n typhoon python=3.9
conda activate typhoon
pip install -r requirements.txt
```

### 2. 数据准备

确保以下数据路径正确：
- 双塔模型: `C:\Users\fyp\Desktop\FYP\Two_Tower_Model\best_model.pth`
- 增强数据: `C:\Users\fyp\Desktop\FYP\Two_Tower_Model\data_cache\train\*.npz`
- 台风轨迹: `D:\ibtracs\processed_typhoon_tracks.csv`

### 3. 完整流程

#### 步骤1: 提取Embedding

```bash
python extract_embeddings.py --config configs/extraction_config.yaml
```

**输出**: `data/embeddings_sequences.pkl`

#### 步骤2: 构建训练序列

```bash
python build_sequences.py \
    --embeddings data/embeddings_sequences.pkl \
    --lstm-output data/lstm_sequences.pkl \
    --diffusion-output data/diffusion_sequences.pkl
```

**输出**:
- `data/lstm_sequences.pkl` (LSTM训练数据)
- `data/diffusion_sequences.pkl` (Diffusion训练数据)

#### 步骤3: 训练LSTM模型

```bash
python train_lstm.py --config configs/lstm_config.yaml
```

**输出**:
- `checkpoints/lstm/best_model.pth` (最佳模型)
- `logs/lstm/` (TensorBoard日志)

监控训练:
```bash
tensorboard --logdir logs/lstm
```

#### 步骤4: 训练Diffusion模型

```bash
python train_diffusion.py --config configs/diffusion_config.yaml
```

**输出**:
- `checkpoints/diffusion/best_model.pth` (最佳模型)
- `logs/diffusion/` (TensorBoard日志)

监控训练:
```bash
tensorboard --logdir logs/diffusion
```

#### 步骤5: 推理预测

```bash
python inference.py \
    --lstm-checkpoint checkpoints/lstm/best_model.pth \
    --diffusion-checkpoint checkpoints/diffusion/best_model.pth \
    --num-samples 5 \
    --num-ensemble 10 \
    --output-dir outputs/predictions
```

**输出**:
- 路径预测图
- Ensemble扇形图
- 风速对比图

#### 步骤6: 模型评估

```bash
python evaluate.py \
    --model-type both \
    --lstm-checkpoint checkpoints/lstm/best_model.pth \
    --diffusion-checkpoint checkpoints/diffusion/best_model.pth \
    --output-dir outputs/evaluation
```

**输出**:
- 评估报告
- 模型对比表
- 误差曲线图

## 📁 项目结构

```
typhoon_prediction/
├── configs/                    # 配置文件
│   ├── extraction_config.yaml
│   ├── lstm_config.yaml
│   └── diffusion_config.yaml
├── models/                     # 模型定义
│   ├── lstm_predictor.py
│   ├── diffusion_predictor.py
│   └── unet1d.py
├── utils/                      # 工具函数
│   ├── data_utils.py
│   ├── metrics.py
│   └── visualization.py
├── extract_embeddings.py       # 模块1: 提取embedding
├── build_sequences.py          # 模块2: 构建序列
├── train_lstm.py              # 模块3: 训练LSTM
├── train_diffusion.py         # 模块4: 训练Diffusion
├── inference.py               # 模块5: 推理
├── evaluate.py                # 模块5: 评估
├── test_models.py             # 测试脚本
└── README.md
```

## 🔧 配置说明

### LSTM配置 (`configs/lstm_config.yaml`)

```yaml
model:
  input_dim: 1024        # Embedding维度
  hidden_dim: 512        # LSTM隐藏层维度
  num_layers: 3          # LSTM层数
  output_dim: 3          # 输出维度 [lon, lat, wind]

data:
  sequence_length: 6     # 历史序列长度
  prediction_length: 6   # 预测序列长度
  batch_size: 32

training:
  epochs: 100
  learning_rate: 0.001
  early_stopping_patience: 15
```

### Diffusion配置 (`configs/diffusion_config.yaml`)

```yaml
model:
  condition_dim: 6144    # 条件维度 (6*1024)
  output_dim: 72         # 输出维度 (24*3)
  hidden_dim: 256

diffusion:
  num_timesteps: 1000    # 扩散步数
  beta_schedule: linear

sampling:
  method: ddim           # 采样方法 (ddpm/ddim)
  num_steps: 50          # DDIM采样步数
  num_samples: 10        # Ensemble数量

training:
  epochs: 200
  learning_rate: 0.0002
  ema_decay: 0.9999      # EMA衰减率
```

## 📊 评估指标

### 主要指标

- **Track Error**: 轨迹误差（公里）
- **Wind MAE**: 风速平均绝对误差（m/s）
- **CRPS**: 连续分级概率评分（Diffusion）
- **Ensemble Spread**: Ensemble扩散度（Diffusion）

### 时间步分解

评估报告包含每个时间步的详细误差分析。

## 🧪 测试

运行测试脚本验证所有模块:

```bash
python test_models.py
```

测试内容:
- ✅ LSTM模型前向传播
- ✅ Diffusion模型采样
- ✅ UNet1D网络结构
- ✅ 数据加载和处理
- ✅ 指标计算

## 📈 可视化

系统提供多种可视化:

1. **训练曲线**: 训练/验证损失随epoch变化
2. **路径预测图**: 历史、预测、真实路径对比
3. **Ensemble扇形图**: 不确定性可视化
4. **误差曲线**: 各时间步误差分析
5. **风速对比**: 预测vs真实风速

## 🎯 使用示例

### 单次预测

```python
from inference import TyphoonPredictor
import numpy as np

# 创建预测器
predictor = TyphoonPredictor(
    lstm_checkpoint='checkpoints/lstm/best_model.pth',
    diffusion_checkpoint='checkpoints/diffusion/best_model.pth'
)

# 准备输入
input_embeddings = np.random.randn(6, 1024)  # 历史6步embedding
history_paths = np.random.randn(6, 3)        # 历史6步路径

# 混合预测
results = predictor.predict_hybrid(
    input_embeddings,
    history_paths,
    num_ensemble=10
)

print("LSTM预测 (6步):", results['lstm_prediction'].shape)
print("Diffusion预测 (10 samples, 24步):", results['diffusion_predictions'].shape)
```

### 批量评估

```python
from evaluate import ModelEvaluator
from utils.data_utils import load_pickle

# 创建评估器
evaluator = ModelEvaluator(
    checkpoint_path='checkpoints/lstm/best_model.pth',
    model_type='lstm'
)

# 加载测试数据
test_data = load_pickle('data/lstm_sequences.pkl')

# 评估
metrics = evaluator.evaluate_lstm(test_data[:100])

print(f"平均轨迹误差: {metrics['track_error_mean']:.2f} km")
print(f"风速MAE: {metrics['wind_mae']:.2f} m/s")
```

## ⚙️ 高级功能

### 混合精度训练

配置文件中设置 `mixed_precision: true` 可启用混合精度训练，加速训练并减少显存占用。

### 早停机制

自动监控验证损失，在指定patience后停止训练。

### EMA权重 (Diffusion)

使用指数移动平均权重提高Diffusion模型稳定性。

### 梯度裁剪

防止梯度爆炸，配置: `grad_clip: 1.0`

### 学习率调度

- LSTM: ReduceLROnPlateau
- Diffusion: CosineAnnealingLR

## 🐛 故障排除

### 问题1: CUDA内存不足

**解决方案**:
- 减小 `batch_size`
- 启用 `mixed_precision: true`
- 降低 `hidden_dim`

### 问题2: 数据文件不存在

**解决方案**:
- 检查配置文件中的路径
- 确保已运行前置步骤
- 如果测试，系统会自动生成示例数据

### 问题3: 训练速度慢

**解决方案**:
- 使用DDIM采样（比DDPM快10倍）
- 减少 `num_workers`（如果CPU不足）
- 降低 `num_timesteps`

### 问题4: 中文显示乱码

**解决方案**:
- 安装中文字体: `pip install matplotlib --upgrade`
- 或在 `visualization.py` 中修改字体设置

## 📝 开发笔记

### 模型特点

**LSTM预测器**:
- Encoder-Decoder架构
- 双向LSTM + Attention
- Teacher Forcing训练
- 适合短期预测（6-12小时）

**Diffusion预测器**:
- 条件DDPM
- 1D UNet去噪网络
- DDIM快速采样
- Ensemble不确定性量化
- 适合长期预测（24小时）

### 数据流

```
NPZ文件 + CSV轨迹
    ↓
[双塔模型] → 1024维embedding
    ↓
[滑动窗口] → 训练序列
    ↓
[LSTM/Diffusion] → 路径预测
    ↓
[后处理] → 可视化 + 评估
```

## 📚 参考文献

- DDPM: Denoising Diffusion Probabilistic Models
- DDIM: Denoising Diffusion Implicit Models
- Attention Mechanism in Seq2Seq
- Typhoon Track Prediction: A Survey

## 👥 贡献

欢迎提交Issue和Pull Request！

## 📄 许可证

MIT License

## 📧 联系方式

如有问题，请联系: [your-email@example.com]

---

**最后更新**: 2025-10-28

