# 双塔模型 - 台风数据跨模态对齐

本项目实现了一个双塔模型,用于台风卫星图像数据和台风路径数据的跨模态语义对齐。

## 项目概述

- **图像塔 (Image Tower)**: 使用ResNet提取融合后的Himawari卫星数据和ERA5气象场数据的空间语义特征
- **路径塔 (Path Tower)**: 使用LSTM/Transformer提取台风路径序列的时序特征
- **对比学习**: 使用InfoNCE损失函数实现跨模态对齐

## 数据说明

### 融合数据
- 路径: `D:\Fused_Data_final\`
- 格式: NetCDF (.nc)
- 内容: 
  - ERA5气象场数据 (34通道): z, r, q, t, u, v, vo (各4层) + u10m, v10m, t2m, tcwv, sp, msl (各1层)
  - Himawari卫星数据 (4通道): tbb_13, albedo_03, SAZ, SOZ
- 分辨率: ERA5 (45×49), Himawari (221×241)

### 台风路径数据
- 路径: `D:\ibtracs\processed_typhoon_tracks.csv`
- 字段: typhoon_id, typhoon_name, time, year, lat, lon, wind
- 时间格式: ddmmhh (例如 070600 = 6月7日00时)

## 项目结构

```
Two_Tower_Model/
├── config.py              # 配置文件
├── dataset.py             # 数据加载与预处理
├── models.py              # 双塔模型架构
├── loss.py                # 对比学习损失函数
├── train.py               # 训练脚本
├── extract_embeddings.py  # Embedding提取脚本
├── visualize.py           # 可视化脚本
├── requirements.txt       # 依赖包
└── README.md             # 说明文档
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 配置模型

编辑 `config.py` 修改配置:
- 数据路径
- 模型架构 (ResNet18/34/50, LSTM/Transformer)
- 训练参数 (学习率、batch size、epochs等)

### 2. 训练模型

```bash
python train.py
```

训练过程中会:
- 自动划分训练集(2018-2020)和测试集(2021)
- 每个epoch进行验证
- 保存最佳模型到 `./checkpoints/best_model.pth`
- 记录训练日志到 `./logs/` (可用TensorBoard查看)
- 保存训练历史到 `./outputs/training_history.json`

### 3. 查看训练过程 (TensorBoard)

```bash
tensorboard --logdir=./logs
```

### 4. 提取Embedding

```bash
python extract_embeddings.py
```

会提取并保存:
- 图像embedding: `image_all_embeddings.npy`
- 路径embedding: `path_all_embeddings.npy`
- 元数据: `*_metadata.json`

### 5. 可视化结果

```bash
# 可视化训练曲线和embedding分布
python visualize.py --history ./outputs/training_history.json \
                    --embeddings ./outputs/embeddings_YYYYMMDD_HHMMSS \
                    --output ./visualizations
```

生成的可视化包括:
- 训练曲线 (loss、accuracy)
- t-SNE降维可视化
- PCA降维可视化
- 图像-路径相似度矩阵

## 模型配置

### 默认配置

```python
IMAGE_TOWER_TYPE = "resnet18"  # ResNet18骨干网络
PATH_TOWER_TYPE = "lstm"        # LSTM路径编码器
EMBEDDING_DIM = 512             # Embedding维度
BATCH_SIZE = 16                 # 批次大小
LEARNING_RATE = 1e-4            # 学习率
NUM_EPOCHS = 100                # 训练轮数
TEMPERATURE = 0.07              # InfoNCE温度参数
```

### 可选配置

- **图像塔**: `resnet18`, `resnet34`, `resnet50`
- **路径塔**: `lstm`, `transformer`
- **优化器**: `adamw`, `adam`
- **调度器**: `cosine`, `step`, `none`

## 输出说明

### Checkpoints
- `./checkpoints/best_model.pth`: 最佳模型 (基于验证集准确率)
- `./checkpoints/latest_checkpoint.pth`: 最新检查点
- `./checkpoints/checkpoint_epoch_N.pth`: 定期保存的检查点

### Logs
- `./logs/YYYYMMDD_HHMMSS/`: TensorBoard日志

### Outputs
- `./outputs/training_history.json`: 训练历史
- `./outputs/embeddings_YYYYMMDD_HHMMSS/`: Embedding文件

### Visualizations
- `training_curves.png`: 训练曲线
- `tsne_*.png`: t-SNE可视化
- `pca_*.png`: PCA可视化
- `similarity_matrix.png`: 相似度矩阵

## 性能优化建议

### 对于16GB显存:
- `BATCH_SIZE = 16` (默认)
- `NUM_WORKERS = 4`
- 如果OOM,可以减小batch size或使用resnet18

### 训练加速:
- 使用混合精度训练 (修改 `train.py` 添加 `torch.cuda.amp`)
- 增加 `NUM_WORKERS` 提高数据加载速度

## 评估指标

- **Contrastive Loss**: InfoNCE对比损失
- **Temporal Loss**: 时序平滑损失 (可选)
- **Top-1 Accuracy**: 图像检索路径的Top-1准确率
- **Top-5 Accuracy**: 图像检索路径的Top-5准确率

## 常见问题

### 1. 找不到数据文件
检查 `config.py` 中的数据路径是否正确:
- `FUSED_DATA_DIR = r"D:\Fused_Data_final"`
- `CSV_PATH = r"D:\ibtracs\processed_typhoon_tracks.csv"`

### 2. 显存不足 (OOM)
- 减小 `BATCH_SIZE`
- 使用更小的模型 (`resnet18`)
- 减少 `NUM_WORKERS`

### 3. 训练不收敛
- 调整学习率 `LEARNING_RATE`
- 调整温度参数 `TEMPERATURE`
- 增加 `WARMUP_EPOCHS`
- 检查数据是否正确匹配

### 4. 数据加载缓慢
- 增加 `NUM_WORKERS`
- 确保数据在SSD上
- 考虑预处理数据并缓存

## 扩展功能

### 添加数据增强
在 `config.py` 中设置:
```python
USE_AUGMENTATION = True
RANDOM_FLIP = True
RANDOM_ROTATION = True
NOISE_LEVEL = 0.01
```

### 使用Transformer路径塔
```python
PATH_TOWER_TYPE = "transformer"
```

### 添加时序平滑正则化
```python
USE_TEMPORAL_SMOOTHING = True
TEMPORAL_WEIGHT = 0.1
```

## 引用

如果使用本项目,请引用相关论文。

## 许可证

MIT License

