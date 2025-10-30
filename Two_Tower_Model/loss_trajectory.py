"""
Loss functions for trajectory prediction
Combines trajectory prediction loss with contrastive learning
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class TrajectoryLoss(nn.Module):
    """Combined loss for trajectory prediction"""
    
    def __init__(self,
                 position_weight: float = 1.0,
                 intensity_weight: float = 1.0,
                 contrastive_weight: float = 0.1,
                 temperature: float = 0.07,
                 use_contrastive: bool = True):
        """
        Args:
            position_weight: Weight for position (lat/lon) loss
            intensity_weight: Weight for intensity (wind) loss
            contrastive_weight: Weight for contrastive loss
            temperature: Temperature for contrastive loss
            use_contrastive: Whether to use contrastive learning
        """
        super().__init__()
        
        self.position_weight = position_weight
        self.intensity_weight = intensity_weight
        self.contrastive_weight = contrastive_weight
        self.temperature = temperature
        self.use_contrastive = use_contrastive
    
    def trajectory_mse_loss(self, 
                           predictions: torch.Tensor, 
                           targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        MSE loss for trajectory prediction
        
        Args:
            predictions: (batch, pred_horizon, 3) - predicted [lat, lon, wind]
            targets: (batch, pred_horizon, 3) - ground truth [lat, lon, wind]
        Returns:
            total_loss, position_loss, intensity_loss
        """
        # Position loss (lat, lon)
        position_loss = F.mse_loss(predictions[:, :, :2], targets[:, :, :2])
        
        # Intensity loss (wind)
        intensity_loss = F.mse_loss(predictions[:, :, 2], targets[:, :, 2])
        
        # Combined loss
        total_loss = (self.position_weight * position_loss + 
                     self.intensity_weight * intensity_loss)
        
        return total_loss, position_loss, intensity_loss
    
    def trajectory_mae_loss(self,
                           predictions: torch.Tensor,
                           targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        MAE loss for trajectory prediction (more robust to outliers)
        
        Args:
            predictions: (batch, pred_horizon, 3)
            targets: (batch, pred_horizon, 3)
        Returns:
            total_loss, position_loss, intensity_loss
        """
        # Position loss
        position_loss = F.l1_loss(predictions[:, :, :2], targets[:, :, :2])
        
        # Intensity loss
        intensity_loss = F.l1_loss(predictions[:, :, 2], targets[:, :, 2])
        
        # Combined loss
        total_loss = (self.position_weight * position_loss +
                     self.intensity_weight * intensity_loss)
        
        return total_loss, position_loss, intensity_loss
    
    def haversine_distance(self, 
                          pred_coords: torch.Tensor,
                          true_coords: torch.Tensor) -> torch.Tensor:
        """
        Calculate Haversine distance between predicted and true coordinates
        
        Args:
            pred_coords: (batch, pred_horizon, 2) - [lat, lon] in degrees
            true_coords: (batch, pred_horizon, 2) - [lat, lon] in degrees
        Returns:
            distance: (batch, pred_horizon) - distance in km
        """
        # Convert to radians
        pred_lat = torch.deg2rad(pred_coords[:, :, 0])
        pred_lon = torch.deg2rad(pred_coords[:, :, 1])
        true_lat = torch.deg2rad(true_coords[:, :, 0])
        true_lon = torch.deg2rad(true_coords[:, :, 1])
        
        # Haversine formula
        dlat = true_lat - pred_lat
        dlon = true_lon - pred_lon
        
        a = torch.sin(dlat/2)**2 + torch.cos(pred_lat) * torch.cos(true_lat) * torch.sin(dlon/2)**2
        c = 2 * torch.asin(torch.sqrt(a))
        
        # Earth radius in km
        R = 6371.0
        
        distance = R * c
        
        return distance
    
    def contrastive_loss(self,
                        image_embeddings: torch.Tensor,
                        path_embeddings: torch.Tensor) -> torch.Tensor:
        """
        InfoNCE contrastive loss
        
        Args:
            image_embeddings: (batch, embedding_dim)
            path_embeddings: (batch, embedding_dim)
        Returns:
            loss: scalar
        """
        # Normalize embeddings
        image_embeddings = F.normalize(image_embeddings, dim=1)
        path_embeddings = F.normalize(path_embeddings, dim=1)
        
        # Compute similarity matrix
        logits = torch.matmul(image_embeddings, path_embeddings.T) / self.temperature
        
        # Labels are diagonal (positive pairs)
        batch_size = image_embeddings.size(0)
        labels = torch.arange(batch_size, device=logits.device)
        
        # Cross entropy loss (both directions)
        loss_i2p = F.cross_entropy(logits, labels)
        loss_p2i = F.cross_entropy(logits.T, labels)
        
        loss = (loss_i2p + loss_p2i) / 2
        
        return loss
    
    def forward(self,
                predictions: torch.Tensor,
                targets: torch.Tensor,
                image_embeddings: Optional[torch.Tensor] = None,
                path_embeddings: Optional[torch.Tensor] = None,
                use_haversine: bool = True) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss
        
        Args:
            predictions: (batch, pred_horizon, 3)
            targets: (batch, pred_horizon, 3)
            image_embeddings: (batch, embedding_dim) optional
            path_embeddings: (batch, embedding_dim) optional
            use_haversine: Whether to use Haversine distance for position loss
        Returns:
            loss_dict: Dictionary of losses
        """
        loss_dict = {}
        
        # Trajectory prediction loss
        if use_haversine:
            # Use Haversine distance for position
            position_distance = self.haversine_distance(
                predictions[:, :, :2],
                targets[:, :, :2]
            )
            position_loss = position_distance.mean()
            
            # MSE for intensity
            intensity_loss = F.mse_loss(predictions[:, :, 2], targets[:, :, 2])
            
            traj_loss = (self.position_weight * position_loss +
                        self.intensity_weight * intensity_loss)
        else:
            # Use MSE for both
            traj_loss, position_loss, intensity_loss = self.trajectory_mse_loss(
                predictions, targets
            )
        
        loss_dict['trajectory_loss'] = traj_loss.item()
        loss_dict['position_loss'] = position_loss.item()
        loss_dict['intensity_loss'] = intensity_loss.item()
        
        total_loss = traj_loss
        
        # Add contrastive loss if embeddings provided
        if self.use_contrastive and image_embeddings is not None and path_embeddings is not None:
            contrast_loss = self.contrastive_loss(image_embeddings, path_embeddings)
            loss_dict['contrastive_loss'] = contrast_loss.item()
            total_loss = total_loss + self.contrastive_weight * contrast_loss
        
        loss_dict['total_loss'] = total_loss.item()
        loss_dict['loss'] = total_loss  # For backward pass
        
        return loss_dict


def compute_trajectory_metrics(predictions: torch.Tensor,
                               targets: torch.Tensor) -> Dict[str, float]:
    """
    Compute evaluation metrics for trajectory prediction
    
    Args:
        predictions: (batch, pred_horizon, 3)
        targets: (batch, pred_horizon, 3)
    Returns:
        metrics: Dictionary of metrics
    """
    metrics = {}
    
    # Position errors (lat, lon)
    position_mae = F.l1_loss(predictions[:, :, :2], targets[:, :, :2]).item()
    position_rmse = torch.sqrt(F.mse_loss(predictions[:, :, :2], targets[:, :, :2])).item()
    
    # Intensity errors (wind)
    intensity_mae = F.l1_loss(predictions[:, :, 2], targets[:, :, 2]).item()
    intensity_rmse = torch.sqrt(F.mse_loss(predictions[:, :, 2], targets[:, :, 2])).item()
    
    # Haversine distance
    pred_lat = torch.deg2rad(predictions[:, :, 0])
    pred_lon = torch.deg2rad(predictions[:, :, 1])
    true_lat = torch.deg2rad(targets[:, :, 0])
    true_lon = torch.deg2rad(targets[:, :, 1])
    
    dlat = true_lat - pred_lat
    dlon = true_lon - pred_lon
    
    a = torch.sin(dlat/2)**2 + torch.cos(pred_lat) * torch.cos(true_lat) * torch.sin(dlon/2)**2
    c = 2 * torch.asin(torch.sqrt(torch.clamp(a, 0, 1)))
    
    R = 6371.0  # Earth radius in km
    distance = R * c
    
    avg_distance = distance.mean().item()
    
    # Per-timestep metrics
    for t in range(predictions.size(1)):
        timestep_distance = distance[:, t].mean().item()
        metrics[f'distance_t{t+1}'] = timestep_distance
    
    metrics['position_mae'] = position_mae
    metrics['position_rmse'] = position_rmse
    metrics['intensity_mae'] = intensity_mae
    metrics['intensity_rmse'] = intensity_rmse
    metrics['avg_distance_km'] = avg_distance
    
    return metrics


class WeightedTrajectoryLoss(nn.Module):
    """Trajectory loss with time-dependent weighting"""
    
    def __init__(self,
                 position_weight: float = 1.0,
                 intensity_weight: float = 1.0,
                 contrastive_weight: float = 0.1,
                 temperature: float = 0.07,
                 time_decay: float = 0.9,
                 use_contrastive: bool = True):
        """
        Args:
            time_decay: Decay factor for future timesteps (1.0 = no decay)
        """
        super().__init__()
        
        self.base_loss = TrajectoryLoss(
            position_weight=position_weight,
            intensity_weight=intensity_weight,
            contrastive_weight=contrastive_weight,
            temperature=temperature,
            use_contrastive=use_contrastive
        )
        self.time_decay = time_decay
    
    def forward(self,
                predictions: torch.Tensor,
                targets: torch.Tensor,
                image_embeddings: Optional[torch.Tensor] = None,
                path_embeddings: Optional[torch.Tensor] = None,
                use_haversine: bool = True) -> Dict[str, torch.Tensor]:
        """
        Compute time-weighted loss
        """
        # Get base losses
        loss_dict = self.base_loss(
            predictions, targets,
            image_embeddings, path_embeddings,
            use_haversine
        )
        
        # Apply time-dependent weighting
        pred_horizon = predictions.size(1)
        time_weights = torch.tensor([self.time_decay ** t for t in range(pred_horizon)],
                                    device=predictions.device)
        time_weights = time_weights / time_weights.sum()  # Normalize
        
        # Recompute weighted trajectory loss
        if use_haversine:
            position_distance = self.base_loss.haversine_distance(
                predictions[:, :, :2],
                targets[:, :, :2]
            )
            # Apply time weights
            weighted_position_loss = (position_distance * time_weights.unsqueeze(0)).sum(dim=1).mean()
            
            # Intensity loss
            intensity_errors = F.mse_loss(predictions[:, :, 2], targets[:, :, 2], reduction='none')
            weighted_intensity_loss = (intensity_errors * time_weights).mean()
            
            weighted_traj_loss = (self.base_loss.position_weight * weighted_position_loss +
                                 self.base_loss.intensity_weight * weighted_intensity_loss)
        else:
            # Per-timestep MSE with weighting
            position_errors = F.mse_loss(predictions[:, :, :2], targets[:, :, :2], reduction='none')
            weighted_position_loss = (position_errors.mean(dim=(0, 2)) * time_weights).sum()
            
            intensity_errors = F.mse_loss(predictions[:, :, 2], targets[:, :, 2], reduction='none')
            weighted_intensity_loss = (intensity_errors.mean(dim=0) * time_weights).sum()
            
            weighted_traj_loss = (self.base_loss.position_weight * weighted_position_loss +
                                 self.base_loss.intensity_weight * weighted_intensity_loss)
        
        loss_dict['trajectory_loss'] = weighted_traj_loss.item()
        
        # Reconstruct total loss
        total_loss = weighted_traj_loss
        if self.base_loss.use_contrastive and 'contrastive_loss' in loss_dict:
            contrastive_value = loss_dict['contrastive_loss']
            # contrastive_loss is already a float, need to get tensor
            if image_embeddings is not None and path_embeddings is not None:
                contrast_loss = self.base_loss.contrastive_loss(image_embeddings, path_embeddings)
                total_loss = total_loss + self.base_loss.contrastive_weight * contrast_loss
        
        loss_dict['total_loss'] = total_loss.item()
        loss_dict['loss'] = total_loss
        
        return loss_dict


if __name__ == "__main__":
    # Test loss functions
    print("Testing Trajectory Loss...")
    
    batch_size = 8
    pred_horizon = 4
    
    predictions = torch.randn(batch_size, pred_horizon, 3)
    targets = torch.randn(batch_size, pred_horizon, 3)
    
    # Standard loss
    criterion = TrajectoryLoss(
        position_weight=1.0,
        intensity_weight=1.0,
        contrastive_weight=0.1,
        use_contrastive=False
    )
    
    loss_dict = criterion(predictions, targets)
    print(f"Loss dict: {loss_dict}")
    
    # With contrastive learning
    image_emb = torch.randn(batch_size, 512)
    path_emb = torch.randn(batch_size, 512)
    
    criterion_contrast = TrajectoryLoss(use_contrastive=True)
    loss_dict = criterion_contrast(predictions, targets, image_emb, path_emb)
    print(f"\nWith contrastive: {loss_dict}")
    
    # Compute metrics
    metrics = compute_trajectory_metrics(predictions, targets)
    print(f"\nMetrics: {metrics}")
    
    # Test weighted loss
    weighted_criterion = WeightedTrajectoryLoss(time_decay=0.9)
    loss_dict = weighted_criterion(predictions, targets)
    print(f"\nWeighted loss: {loss_dict}")
    
    print("\nLoss test passed!")

