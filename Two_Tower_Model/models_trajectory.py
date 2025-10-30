"""
Trajectory Prediction Models
Extends two-tower architecture with trajectory decoder
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import torchvision.models as models
from config import cfg


class ImageTower(nn.Module):
    """Image tower for processing ERA5 + RAMMB data"""
    
    def __init__(self, backbone_type: str = "resnet50", 
                 input_channels: int = 38,
                 embedding_dim: int = 512,
                 use_pretrained: bool = False,
                 freeze_backbone: bool = False):
        super().__init__()
        
        self.backbone_type = backbone_type
        
        if backbone_type == "resnet18":
            backbone = models.resnet18(pretrained=use_pretrained)
            feature_dim = 512
        elif backbone_type == "resnet34":
            backbone = models.resnet34(pretrained=use_pretrained)
            feature_dim = 512
        elif backbone_type == "resnet50":
            backbone = models.resnet50(pretrained=use_pretrained)
            feature_dim = 2048
        else:
            raise ValueError(f"Unknown backbone: {backbone_type}")
        
        # Modify first conv layer for multi-channel input
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, 
                               padding=3, bias=False)
        
        # Copy pretrained weights if available
        if use_pretrained:
            with torch.no_grad():
                pretrained_weight = backbone.conv1.weight
                # Average across RGB channels
                self.conv1.weight[:, :3] = pretrained_weight
                # Initialize remaining channels
                if input_channels > 3:
                    self.conv1.weight[:, 3:] = pretrained_weight.mean(dim=1, keepdim=True).repeat(1, input_channels-3, 1, 1)
        
        # Use rest of backbone
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in [self.bn1, self.layer1, self.layer2, self.layer3, self.layer4]:
                for p in param.parameters():
                    p.requires_grad = False
        
        # Projection head
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT_RATE),
            nn.Linear(embedding_dim, embedding_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, C, H, W) or (batch, seq_len, C, H, W)
        Returns:
            embeddings: (batch, embedding_dim) or (batch, seq_len, embedding_dim)
        """
        # Handle sequence of images
        if x.dim() == 5:
            batch_size, seq_len, C, H, W = x.shape
            x = x.view(batch_size * seq_len, C, H, W)
            process_sequence = True
        else:
            process_sequence = False
        
        # Forward through backbone
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        # Projection
        x = self.projection(x)
        
        # Reshape back if sequence
        if process_sequence:
            x = x.view(batch_size, seq_len, -1)
        
        return x


class PathTower(nn.Module):
    """Path tower for processing trajectory sequences"""
    
    def __init__(self, tower_type: str = "lstm",
                 input_dim: int = 3,
                 embedding_dim: int = 512):
        super().__init__()
        
        self.tower_type = tower_type
        
        if tower_type == "lstm":
            self.encoder = nn.LSTM(
                input_dim,
                cfg.LSTM_HIDDEN_DIM,
                cfg.LSTM_NUM_LAYERS,
                batch_first=True,
                dropout=cfg.LSTM_DROPOUT if cfg.LSTM_NUM_LAYERS > 1 else 0,
                bidirectional=True
            )
            lstm_output_dim = cfg.LSTM_HIDDEN_DIM * 2  # Bidirectional
            
            self.projection = nn.Sequential(
                nn.Linear(lstm_output_dim, embedding_dim),
                nn.ReLU(),
                nn.Dropout(cfg.DROPOUT_RATE),
                nn.Linear(embedding_dim, embedding_dim)
            )
            
        elif tower_type == "transformer":
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=cfg.TRANSFORMER_DIM,
                    nhead=cfg.TRANSFORMER_HEADS,
                    dim_feedforward=cfg.TRANSFORMER_DIM * 4,
                    dropout=cfg.TRANSFORMER_DROPOUT,
                    batch_first=True
                ),
                num_layers=cfg.TRANSFORMER_LAYERS
            )
            
            self.input_projection = nn.Linear(input_dim, cfg.TRANSFORMER_DIM)
            self.projection = nn.Sequential(
                nn.Linear(cfg.TRANSFORMER_DIM, embedding_dim),
                nn.ReLU(),
                nn.Dropout(cfg.DROPOUT_RATE),
                nn.Linear(embedding_dim, embedding_dim)
            )
        else:
            raise ValueError(f"Unknown tower type: {tower_type}")
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_dim)
            mask: (batch, seq_len) optional mask for timesteps
        Returns:
            embeddings: (batch, embedding_dim)
        """
        if self.tower_type == "lstm":
            # LSTM encoding
            output, (hidden, cell) = self.encoder(x)
            # Use last hidden state (concatenate forward and backward)
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
            embeddings = self.projection(hidden)
            
        elif self.tower_type == "transformer":
            # Project input
            x = self.input_projection(x)
            # Transformer encoding
            if mask is not None:
                # Convert mask to attention mask (1 = attend, 0 = ignore)
                # Transformer expects (batch, seq_len) with True for positions to mask
                attn_mask = (mask == 0)  # Convert 0 to True (masked)
                output = self.encoder(x, src_key_padding_mask=attn_mask)
            else:
                output = self.encoder(x)
            # Use mean pooling
            embeddings = self.projection(output.mean(dim=1))
        
        return embeddings


class TrajectoryDecoder(nn.Module):
    """Decoder for predicting future trajectory"""
    
    def __init__(self, 
                 embedding_dim: int = 512,
                 hidden_dim: int = 256,
                 output_dim: int = 3,
                 prediction_horizon: int = 4):
        super().__init__()
        
        self.prediction_horizon = prediction_horizon
        
        # LSTM decoder
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
        # Alternative: Direct MLP decoder
        self.mlp_decoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, prediction_horizon * output_dim)
        )
    
    def forward(self, embeddings: torch.Tensor, use_lstm: bool = True) -> torch.Tensor:
        """
        Args:
            embeddings: (batch, embedding_dim) combined embeddings
            use_lstm: Whether to use LSTM or MLP decoder
        Returns:
            predictions: (batch, prediction_horizon, output_dim)
        """
        batch_size = embeddings.size(0)
        
        if use_lstm:
            # Repeat embeddings for each prediction step
            x = embeddings.unsqueeze(1).repeat(1, self.prediction_horizon, 1)
            # LSTM decoding
            output, _ = self.lstm(x)
            # Project to output
            predictions = self.output_proj(output)
        else:
            # MLP decoding
            output = self.mlp_decoder(embeddings)
            predictions = output.view(batch_size, self.prediction_horizon, -1)
        
        return predictions


class TwoTowerTrajectoryModel(nn.Module):
    """Two-tower model with trajectory prediction"""
    
    def __init__(self,
                 image_tower_type: str = "resnet50",
                 path_tower_type: str = "lstm",
                 embedding_dim: int = 512,
                 prediction_horizon: int = 4,
                 use_pretrained: bool = False,
                 freeze_backbone: bool = False):
        super().__init__()
        
        # Two towers
        self.image_tower = ImageTower(
            backbone_type=image_tower_type,
            input_channels=cfg.IMAGE_INPUT_CHANNELS,
            embedding_dim=embedding_dim,
            use_pretrained=use_pretrained,
            freeze_backbone=freeze_backbone
        )
        
        self.path_tower = PathTower(
            tower_type=path_tower_type,
            input_dim=cfg.PATH_FEATURES,
            embedding_dim=embedding_dim
        )
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT_RATE),
            nn.Linear(embedding_dim, embedding_dim)
        )
        
        # Trajectory decoder
        self.decoder = TrajectoryDecoder(
            embedding_dim=embedding_dim,
            hidden_dim=256,
            output_dim=3,  # lat, lon, wind
            prediction_horizon=prediction_horizon
        )
        
        # For contrastive learning (optional)
        self.temperature = cfg.TEMPERATURE
    
    def forward(self, 
                images: torch.Tensor, 
                paths: torch.Tensor,
                mask: Optional[torch.Tensor] = None,
                return_embeddings: bool = False) -> Tuple[torch.Tensor, ...]:
        """
        Args:
            images: (batch, seq_len, C, H, W) or (batch, C, H, W)
            paths: (batch, seq_len, 3)
            mask: (batch, seq_len) optional mask
            return_embeddings: Whether to return separate embeddings
        Returns:
            predictions: (batch, pred_horizon, 3)
            image_embeddings: (batch, embedding_dim) if return_embeddings
            path_embeddings: (batch, embedding_dim) if return_embeddings
        """
        # Get embeddings from both towers
        if images.dim() == 5:
            # Process sequence of images, use last image for embedding
            image_seq_embeddings = self.image_tower(images)  # (batch, seq_len, emb_dim)
            image_embeddings = image_seq_embeddings[:, -1, :]  # Use last timestep
        else:
            image_embeddings = self.image_tower(images)
        
        path_embeddings = self.path_tower(paths, mask)
        
        # Fuse embeddings
        combined = torch.cat([image_embeddings, path_embeddings], dim=1)
        fused_embeddings = self.fusion(combined)
        
        # Predict trajectory
        predictions = self.decoder(fused_embeddings, use_lstm=True)
        
        if return_embeddings:
            return predictions, image_embeddings, path_embeddings
        else:
            return predictions
    
    def get_embeddings(self, images: torch.Tensor, paths: torch.Tensor,
                       mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get embeddings from both towers (for contrastive learning)"""
        if images.dim() == 5:
            image_seq_embeddings = self.image_tower(images)
            image_embeddings = image_seq_embeddings[:, -1, :]
        else:
            image_embeddings = self.image_tower(images)
        
        path_embeddings = self.path_tower(paths, mask)
        
        return image_embeddings, path_embeddings


def build_trajectory_model(use_pretrained: bool = False,
                           freeze_backbone: bool = False) -> TwoTowerTrajectoryModel:
    """Build trajectory prediction model"""
    model = TwoTowerTrajectoryModel(
        image_tower_type=cfg.IMAGE_TOWER_TYPE,
        path_tower_type=cfg.PATH_TOWER_TYPE,
        embedding_dim=cfg.EMBEDDING_DIM,
        prediction_horizon=cfg.PREDICTION_HORIZON,
        use_pretrained=use_pretrained,
        freeze_backbone=freeze_backbone
    )
    return model


if __name__ == "__main__":
    # Test model
    print("Testing Trajectory Prediction Model...")
    
    model = build_trajectory_model()
    
    # Test inputs
    batch_size = 4
    seq_len = 8
    pred_horizon = 4
    
    images = torch.randn(batch_size, seq_len, 38, 64, 64)
    paths = torch.randn(batch_size, seq_len, 3)
    mask = torch.ones(batch_size, seq_len)
    
    # Forward pass
    predictions = model(images, paths, mask)
    
    print(f"Input images shape: {images.shape}")
    print(f"Input paths shape: {paths.shape}")
    print(f"Output predictions shape: {predictions.shape}")
    print(f"Expected shape: ({batch_size}, {pred_horizon}, 3)")
    
    # Test with embeddings
    predictions, img_emb, path_emb = model(images, paths, mask, return_embeddings=True)
    print(f"\nImage embeddings shape: {img_emb.shape}")
    print(f"Path embeddings shape: {path_emb.shape}")
    
    print("\nModel test passed!")

