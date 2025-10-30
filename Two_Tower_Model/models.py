"""
双塔模型架构
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from config import cfg
from typing import Tuple


class ImageTower(nn.Module):
    """图像塔 - 提取融合数据的空间语义特征 (带ImageNet预训练)"""
    
    def __init__(self, input_channels: int = 38, embedding_dim: int = 512,
                 backbone: str = "resnet18", use_pretrained: bool = True,
                 freeze_backbone: bool = False):
        """
        Args:
            input_channels: 输入通道数 (ERA5 34通道 + Himawari 4通道)
            embedding_dim: 输出embedding维度
            backbone: 骨干网络类型
            use_pretrained: 是否使用ImageNet预训练权重
            freeze_backbone: 是否冻结backbone前几层
        """
        super(ImageTower, self).__init__()
        
        self.backbone_type = backbone
        self.use_pretrained = use_pretrained
        
        # 加载骨干网络（带预训练权重）
        if backbone == "resnet18":
            self.backbone = models.resnet18(pretrained=use_pretrained)
            backbone_out_dim = 512
        elif backbone == "resnet34":
            self.backbone = models.resnet34(pretrained=use_pretrained)
            backbone_out_dim = 512
        elif backbone == "resnet50":
            self.backbone = models.resnet50(pretrained=use_pretrained)
            backbone_out_dim = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # 修改第一层卷积以适应输入通道数
        # 保留预训练权重（对于前3个通道），其余通道用Xavier初始化
        old_conv1 = self.backbone.conv1
        new_conv1 = nn.Conv2d(
            input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        
        if use_pretrained and input_channels != 3:
            # 扩展第一层卷积核
            with torch.no_grad():
                # 对于前3个通道，使用预训练权重
                new_conv1.weight[:, :3, :, :] = old_conv1.weight
                # 对于额外的通道，用Xavier初始化
                nn.init.xavier_uniform_(new_conv1.weight[:, 3:, :, :])
            print(f"[ImageTower] Loaded ImageNet pretrained weights and extended conv1 to {input_channels} channels")
        
        self.backbone.conv1 = new_conv1
        
        # 冻结策略：冻结前两个stage（layer1, layer2），微调layer3, layer4
        if freeze_backbone:
            print("[ImageTower] Freezing conv1, bn1, layer1, layer2 of backbone...")
            for name, param in self.backbone.named_parameters():
                if any(layer in name for layer in ['conv1', 'bn1', 'layer1', 'layer2']):
                    param.requires_grad = False
        
        # 移除最后的全连接层
        self.backbone.fc = nn.Identity()
        
        # 投影头 - 将backbone输出映射到embedding空间（增强dropout）
        self.projection = nn.Sequential(
            nn.Linear(backbone_out_dim, embedding_dim * 2),
            nn.BatchNorm1d(embedding_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.DROPOUT_RATE),  # 使用config中的dropout率
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.Dropout(cfg.DROPOUT_RATE * 0.5)  # 输出层也加dropout
        )
        
        # L2归一化
        self.l2_norm = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入图像, shape (B, C, H, W)
        Returns:
            embedding, shape (B, embedding_dim)
        """
        # 特征提取
        features = self.backbone(x)  # (B, backbone_out_dim)
        
        # 投影到embedding空间
        embedding = self.projection(features)  # (B, embedding_dim)
        
        # L2归一化
        if self.l2_norm:
            embedding = F.normalize(embedding, p=2, dim=1)
        
        return embedding


class PathTowerLSTM(nn.Module):
    """路径塔 - LSTM版本"""
    
    def __init__(self, input_dim: int = 3, embedding_dim: int = 512,
                 hidden_dim: int = 256, num_layers: int = 2, dropout: float = 0.1):
        """
        Args:
            input_dim: 输入特征维度 (lat, lon, wind)
            embedding_dim: 输出embedding维度
            hidden_dim: LSTM隐藏层维度
            num_layers: LSTM层数
            dropout: Dropout概率
        """
        super(PathTowerLSTM, self).__init__()
        
        # 输入投影
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # 投影头（增强dropout）
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, embedding_dim * 2),  # *2因为bidirectional
            nn.BatchNorm1d(embedding_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.Dropout(dropout * 0.5)  # 输出层也加dropout
        )
        
        self.l2_norm = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入序列, shape (B, seq_len, input_dim)
        Returns:
            embedding, shape (B, embedding_dim)
        """
        # 输入投影
        x = self.input_projection(x)  # (B, seq_len, hidden_dim)
        
        # LSTM处理
        lstm_out, (h_n, c_n) = self.lstm(x)  # lstm_out: (B, seq_len, hidden_dim*2)
        
        # 使用最后一个时间步的输出
        # h_n shape: (num_layers*2, B, hidden_dim)
        # 取最后一层的前向和后向hidden state并拼接
        last_hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)  # (B, hidden_dim*2)
        
        # 投影到embedding空间
        embedding = self.projection(last_hidden)  # (B, embedding_dim)
        
        # L2归一化
        if self.l2_norm:
            embedding = F.normalize(embedding, p=2, dim=1)
        
        return embedding


class PathTowerTransformer(nn.Module):
    """路径塔 - Transformer版本"""
    
    def __init__(self, input_dim: int = 3, embedding_dim: int = 512,
                 d_model: int = 256, nhead: int = 8, num_layers: int = 4,
                 dropout: float = 0.1):
        """
        Args:
            input_dim: 输入特征维度
            embedding_dim: 输出embedding维度
            d_model: Transformer模型维度
            nhead: 注意力头数
            num_layers: Transformer层数
            dropout: Dropout概率
        """
        super(PathTowerTransformer, self).__init__()
        
        # 输入投影
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 投影头
        self.projection = nn.Sequential(
            nn.Linear(d_model, embedding_dim * 2),
            nn.BatchNorm1d(embedding_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 2, embedding_dim)
        )
        
        self.l2_norm = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入序列, shape (B, seq_len, input_dim)
        Returns:
            embedding, shape (B, embedding_dim)
        """
        # 输入投影
        x = self.input_projection(x)  # (B, seq_len, d_model)
        
        # 位置编码
        x = self.pos_encoder(x)
        
        # Transformer处理
        x = self.transformer(x)  # (B, seq_len, d_model)
        
        # 平均池化所有时间步
        x = x.mean(dim=1)  # (B, d_model)
        
        # 投影到embedding空间
        embedding = self.projection(x)  # (B, embedding_dim)
        
        # L2归一化
        if self.l2_norm:
            embedding = F.normalize(embedding, p=2, dim=1)
        
        return embedding


class PositionalEncoding(nn.Module):
    """位置编码"""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 100):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: shape (B, seq_len, d_model)
        """
        # pe shape: (max_len, 1, d_model) -> transpose to (1, max_len, d_model)
        pe = self.pe[:x.size(1)].transpose(0, 1)  # (1, seq_len, d_model)
        x = x + pe
        return self.dropout(x)


class TwoTowerModel(nn.Module):
    """双塔模型"""
    
    def __init__(self, image_tower: nn.Module, path_tower: nn.Module):
        """
        Args:
            image_tower: 图像塔模型
            path_tower: 路径塔模型
        """
        super(TwoTowerModel, self).__init__()
        
        self.image_tower = image_tower
        self.path_tower = path_tower
    
    def forward(self, images: torch.Tensor, sequences: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            images: 图像数据, shape (B, C, H, W)
            sequences: 路径序列, shape (B, seq_len, features)
        Returns:
            image_embeddings: shape (B, embedding_dim)
            path_embeddings: shape (B, embedding_dim)
        """
        image_embeddings = self.image_tower(images)
        path_embeddings = self.path_tower(sequences)
        
        return image_embeddings, path_embeddings
    
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """仅编码图像"""
        return self.image_tower(images)
    
    def encode_path(self, sequences: torch.Tensor) -> torch.Tensor:
        """仅编码路径"""
        return self.path_tower(sequences)


def build_model(image_tower_type: str = None, path_tower_type: str = None,
                embedding_dim: int = None, use_pretrained: bool = True,
                freeze_backbone: bool = False) -> TwoTowerModel:
    """构建双塔模型"""
    
    if image_tower_type is None:
        image_tower_type = cfg.IMAGE_TOWER_TYPE
    if path_tower_type is None:
        path_tower_type = cfg.PATH_TOWER_TYPE
    if embedding_dim is None:
        embedding_dim = cfg.EMBEDDING_DIM
    
    # 构建图像塔
    image_tower = ImageTower(
        input_channels=38,  # 34 ERA5 + 4 Himawari
        embedding_dim=embedding_dim,
        backbone=image_tower_type,
        use_pretrained=use_pretrained,
        freeze_backbone=freeze_backbone
    )
    
    # 构建路径塔
    if path_tower_type == "lstm":
        path_tower = PathTowerLSTM(
            input_dim=cfg.PATH_FEATURES,
            embedding_dim=embedding_dim,
            hidden_dim=cfg.LSTM_HIDDEN_DIM,
            num_layers=cfg.LSTM_NUM_LAYERS,
            dropout=cfg.LSTM_DROPOUT
        )
    elif path_tower_type == "transformer":
        path_tower = PathTowerTransformer(
            input_dim=cfg.PATH_FEATURES,
            embedding_dim=embedding_dim,
            d_model=cfg.TRANSFORMER_DIM,
            nhead=cfg.TRANSFORMER_HEADS,
            num_layers=cfg.TRANSFORMER_LAYERS,
            dropout=cfg.TRANSFORMER_DROPOUT
        )
    else:
        raise ValueError(f"Unsupported path tower type: {path_tower_type}")
    
    # 构建双塔模型
    model = TwoTowerModel(image_tower, path_tower)
    
    return model


if __name__ == "__main__":
    # 测试模型
    print("Testing models...")
    
    # 创建模型
    model = build_model()
    print(f"\nModel created successfully!")
    print(f"Image tower: {cfg.IMAGE_TOWER_TYPE}")
    print(f"Path tower: {cfg.PATH_TOWER_TYPE}")
    
    # 测试前向传播
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    batch_size = 4
    images = torch.randn(batch_size, 38, 45, 49).to(device)
    sequences = torch.randn(batch_size, 8, 3).to(device)
    
    image_emb, path_emb = model(images, sequences)
    
    print(f"\nForward pass successful!")
    print(f"Image embeddings shape: {image_emb.shape}")
    print(f"Path embeddings shape: {path_emb.shape}")
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

