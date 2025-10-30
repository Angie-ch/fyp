"""
双塔模型配置文件
"""
import torch

class Config:
    # 数据路径配置
    FUSED_DATA_DIR = r"D:\typhoon_interpolated"
    CSV_PATH = r"D:\typhoon_interpolated\interpolated_typhoon_tracks.csv"
    # Alternative: CSV_PATH = r"D:\ibtracs\processed_typhoon_tracks.csv"
    
    # 数据划分配置
    TRAIN_YEARS = [2018, 2019, 2020]  # 训练集年份
    TEST_YEARS = [2021]  # 测试集年份
    
    # 数据维度配置
    # ERA5气象场数据维度 (原始)
    ERA5_PRESSURE_LEVELS = 4
    ERA5_CHANNELS = 13  # z,r,q,t,u,v,vo (7*4层) + u10m,v10m,t2m,tcwv,sp,msl (6个单层)
    
    # Himawari卫星数据维度 (原始)
    HIMA_CHANNELS = 4  # tbb_13, albedo_03, SAZ, SOZ
    
    # 统一后的空间尺寸
    IMAGE_HEIGHT = 64
    IMAGE_WIDTH = 64
    
    # 路径序列配置
    SEQUENCE_LENGTH = 40  # 使用过去40个时间步 (18-min intervals: 40×18min = 12 hours history)
    PATH_FEATURES = 3  # lat, lon, wind
    
    # 轨迹预测配置
    PREDICTION_HORIZON = 80  # 预测未来80个时间步 (18-min intervals: 80×18min = 24 hours prediction)
    MASK_RATIO = 0.3  # 训练时掩码最后30%的历史时间步 (lighter masking for longer sequences)
    MASK_LAST_TIMESTEPS_OF_TYPHOON = False  # True: 掩码整个台风生命周期的最后N%时间步
                                              # False: 在每个滑动窗口内掩码最后N%时间步
    
    # Timestep interval (for reference)
    TIMESTEP_INTERVAL_MINUTES = 18  # Interpolated data has 18-minute intervals
    # Actual time coverage:
    # History: 40 × 18 min = 720 min = 12 hours
    # Prediction: 80 × 18 min = 1440 min = 24 hours
    # Total span: 36 hours
    
    # 模型架构配置（最优版本 - 无预训练）
    IMAGE_TOWER_TYPE = "resnet50"  # ResNet50
    PATH_TOWER_TYPE = "lstm"  # 可选: lstm, transformer, mlp
    EMBEDDING_DIM = 512  # 512维embedding
    
    # 预训练配置
    USE_IMAGENET_PRETRAINED = False  # 不使用ImageNet预训练（台风图是黑白的，不需要RGB预训练）
    FREEZE_BACKBONE = False  # 不冻结，全部训练
    
    # 图像塔配置
    # ERA5: 7 vars × 4 levels + 6 single-level = 28 + 6 = 34 channels
    # Himawari: 4 channels
    IMAGE_INPUT_CHANNELS = 34 + 4  # 总共38个通道 (not ERA5_CHANNELS which is wrong)
    
    # LSTM路径塔配置
    LSTM_HIDDEN_DIM = 256  # 隐藏层
    LSTM_NUM_LAYERS = 2  # 2层
    LSTM_DROPOUT = 0.1  # 低dropout
    
    # 路径塔配置 (Transformer)
    TRANSFORMER_HEADS = 8
    TRANSFORMER_LAYERS = 4
    TRANSFORMER_DIM = 256
    TRANSFORMER_DROPOUT = 0.1
    
    # 训练配置（最优版本 v1）
    BATCH_SIZE = 64  # 大batch size
    NUM_EPOCHS = 50  # 训练轮数 (50 epochs first, then extend if needed)
    LEARNING_RATE = 1e-4  # 学习率
    WEIGHT_DECAY = 1e-5  # 轻微正则化
    USE_AMP = True  # 使用混合精度训练加速
    EARLY_STOPPING_PATIENCE = 20  # 耐心值
    LABEL_SMOOTHING = 0.0  # 不使用标签平滑
    
    # 对比学习配置
    TEMPERATURE = 0.07  # 标准温度
    USE_HARD_NEGATIVES = True  # 是否使用困难负样本
    
    # 轨迹预测损失配置
    POSITION_WEIGHT = 1.0  # 位置损失权重
    INTENSITY_WEIGHT = 1.0  # 强度损失权重
    CONTRASTIVE_WEIGHT = 0.1  # 对比学习损失权重（用于两塔对齐）
    USE_CONTRASTIVE_IN_TRAJECTORY = True  # 在轨迹预测中是否使用对比学习
    USE_HAVERSINE_LOSS = True  # 使用Haversine距离计算位置损失（更准确）
    TIME_DECAY = 0.9  # 时间衰减因子（用于加权不同预测时间步）
    
    # 数据划分配置（按台风ID划分）
    TRAIN_RATIO = 0.7  # 训练集比例
    VAL_RATIO = 0.15  # 验证集比例
    TEST_RATIO = 0.15  # 测试集比例
    SPLIT_BY_TYPHOON_ID = True  # 是否按台风ID划分（而不是按年份）
    
    # 优化器配置
    OPTIMIZER = "adamw"  # adamw 或 adam
    SCHEDULER = "cosine"  # cosine, step, 或 none
    WARMUP_EPOCHS = 5  # 减少warmup
    GRADIENT_CLIP = 1.0  # 添加梯度裁剪
    
    # 设备配置
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 0  # 设置为0，避免多进程CPU瓶颈，单进程足够快（已缓存）
    PIN_MEMORY = True
    PREFETCH_FACTOR = None  # NUM_WORKERS=0时不需要
    
    # 保存配置
    CHECKPOINT_DIR = "./checkpoints"
    LOG_DIR = "./logs"
    OUTPUT_DIR = "./outputs"
    SAVE_FREQUENCY = 5  # 每5个epoch保存一次
    
    # 可视化配置
    VIS_FREQUENCY = 10  # 每10个epoch可视化一次
    TSNE_SAMPLE_SIZE = 1000  # t-SNE可视化的样本数
    
    # 时序平滑正则化
    USE_TEMPORAL_SMOOTHING = True
    TEMPORAL_WEIGHT = 0.1  # 时序平滑损失的权重
    
    # 数据增强配置
    USE_AUGMENTATION = True
    RANDOM_FLIP = True
    RANDOM_ROTATION = True
    NOISE_LEVEL = 0.05  # 轻微高斯噪声
    
    # Dropout配置
    DROPOUT_RATE = 0.2  # Dropout率
    CHANNEL_DROPOUT = 0.0  # 不使用通道dropout
    
    # 其他配置
    RANDOM_SEED = 42
    VERBOSE = True

# 创建全局配置实例
cfg = Config()

