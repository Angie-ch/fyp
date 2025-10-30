"""
对比学习损失函数
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class InfoNCELoss(nn.Module):
    """InfoNCE对比学习损失 (带Label Smoothing)"""
    
    def __init__(self, temperature: float = 0.07, use_hard_negatives: bool = True, 
                 label_smoothing: float = 0.0):
        """
        Args:
            temperature: 温度参数，用于缩放相似度
            use_hard_negatives: 是否使用困难负样本挖掘
            label_smoothing: 标签平滑参数 (0.0 = 不平滑, 0.1 = 10%平滑)
        """
        super(InfoNCELoss, self).__init__()
        self.temperature = temperature
        self.use_hard_negatives = use_hard_negatives
        self.label_smoothing = label_smoothing
    
    def forward(self, embeddings_a: torch.Tensor, embeddings_b: torch.Tensor) -> torch.Tensor:
        """
        计算InfoNCE损失
        
        Args:
            embeddings_a: 模态A的embedding, shape (B, D)
            embeddings_b: 模态B的embedding, shape (B, D)
        
        Returns:
            loss: 标量损失值
        """
        batch_size = embeddings_a.shape[0]
        device = embeddings_a.device
        
        # 确保embedding已归一化
        embeddings_a = F.normalize(embeddings_a, p=2, dim=1)
        embeddings_b = F.normalize(embeddings_b, p=2, dim=1)
        
        # 计算相似度矩阵: (B, B)
        # similarity[i, j] = embeddings_a[i] · embeddings_b[j]
        similarity_matrix = torch.matmul(embeddings_a, embeddings_b.T) / self.temperature
        
        # 创建标签 (对角线为正样本)
        labels = torch.arange(batch_size, device=device)
        
        # 计算A->B的损失 (带label smoothing)
        loss_a2b = F.cross_entropy(similarity_matrix, labels, 
                                    label_smoothing=self.label_smoothing)
        
        # 计算B->A的损失 (转置相似度矩阵)
        loss_b2a = F.cross_entropy(similarity_matrix.T, labels,
                                    label_smoothing=self.label_smoothing)
        
        # 双向损失的平均
        loss = (loss_a2b + loss_b2a) / 2
        
        return loss


class ContrastiveLoss(nn.Module):
    """传统对比损失"""
    
    def __init__(self, margin: float = 1.0):
        """
        Args:
            margin: 边界值
        """
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
    
    def forward(self, embeddings_a: torch.Tensor, embeddings_b: torch.Tensor,
                labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings_a: 模态A的embedding, shape (B, D)
            embeddings_b: 模态B的embedding, shape (B, D)
            labels: 标签, 1表示正样本对, 0表示负样本对, shape (B,)
        """
        # 计算欧氏距离
        distances = F.pairwise_distance(embeddings_a, embeddings_b)
        
        # 正样本对的损失: 距离越小越好
        positive_loss = labels * torch.pow(distances, 2)
        
        # 负样本对的损失: 距离大于margin则损失为0
        negative_loss = (1 - labels) * torch.pow(torch.clamp(self.margin - distances, min=0), 2)
        
        # 总损失
        loss = torch.mean(positive_loss + negative_loss)
        
        return loss


class TemporalSmoothingLoss(nn.Module):
    """时序平滑正则化损失"""
    
    def __init__(self):
        super(TemporalSmoothingLoss, self).__init__()
    
    def forward(self, embeddings: torch.Tensor, temporal_distances: torch.Tensor) -> torch.Tensor:
        """
        鼓励时间上相邻的样本具有相似的embedding
        
        Args:
            embeddings: embedding序列, shape (B, D)
            temporal_distances: 时间距离矩阵, shape (B, B)
        
        Returns:
            loss: 标量损失值
        """
        # 计算embedding之间的距离
        embedding_distances = torch.cdist(embeddings, embeddings, p=2)
        
        # 时序平滑损失: 时间上接近的样本，embedding距离应该小
        # 使用指数衰减权重
        weights = torch.exp(-temporal_distances / 10.0)
        
        loss = torch.mean(weights * embedding_distances)
        
        return loss


class CombinedLoss(nn.Module):
    """组合损失函数"""
    
    def __init__(self, temperature: float = 0.07, 
                 temporal_weight: float = 0.1,
                 use_temporal: bool = True,
                 label_smoothing: float = 0.0):
        """
        Args:
            temperature: InfoNCE温度参数
            temporal_weight: 时序平滑损失的权重
            use_temporal: 是否使用时序平滑损失
            label_smoothing: 标签平滑参数
        """
        super(CombinedLoss, self).__init__()
        
        self.infonce_loss = InfoNCELoss(temperature=temperature, 
                                        label_smoothing=label_smoothing)
        self.temporal_loss = TemporalSmoothingLoss() if use_temporal else None
        self.temporal_weight = temporal_weight
        self.use_temporal = use_temporal
    
    def forward(self, image_embeddings: torch.Tensor, path_embeddings: torch.Tensor,
                temporal_info: Optional[torch.Tensor] = None) -> dict:
        """
        Args:
            image_embeddings: 图像embedding, shape (B, D)
            path_embeddings: 路径embedding, shape (B, D)
            temporal_info: 时间信息，用于计算时序平滑损失, shape (B,)
        
        Returns:
            loss_dict: 包含各项损失的字典
        """
        # 对比学习损失
        contrastive_loss = self.infonce_loss(image_embeddings, path_embeddings)
        
        total_loss = contrastive_loss
        loss_dict = {
            'contrastive_loss': contrastive_loss.item(),
            'total_loss': contrastive_loss.item()
        }
        
        # 时序平滑损失
        if self.use_temporal and temporal_info is not None and self.temporal_loss is not None:
            # 计算时间距离矩阵
            temporal_distances = torch.abs(
                temporal_info.unsqueeze(1) - temporal_info.unsqueeze(0)
            ).float()
            
            # 计算图像和路径embedding的时序平滑损失
            temporal_loss_img = self.temporal_loss(image_embeddings, temporal_distances)
            temporal_loss_path = self.temporal_loss(path_embeddings, temporal_distances)
            temporal_loss = (temporal_loss_img + temporal_loss_path) / 2
            
            total_loss = total_loss + self.temporal_weight * temporal_loss
            
            loss_dict['temporal_loss'] = temporal_loss.item()
            loss_dict['total_loss'] = total_loss.item()
        
        loss_dict['loss'] = total_loss  # 用于backward的实际损失
        
        return loss_dict


def compute_accuracy(image_embeddings: torch.Tensor, path_embeddings: torch.Tensor,
                     k: int = 1) -> float:
    """
    计算Top-K准确率
    
    Args:
        image_embeddings: shape (B, D)
        path_embeddings: shape (B, D)
        k: Top-K
    
    Returns:
        accuracy: Top-K准确率
    """
    batch_size = image_embeddings.shape[0]
    
    # 归一化
    image_embeddings = F.normalize(image_embeddings, p=2, dim=1)
    path_embeddings = F.normalize(path_embeddings, p=2, dim=1)
    
    # 计算相似度矩阵
    similarity = torch.matmul(image_embeddings, path_embeddings.T)
    
    # 对于每个图像，找到最相似的k个路径
    _, top_k_indices = torch.topk(similarity, k, dim=1)
    
    # 正确的匹配是对角线 (i, i)
    correct_labels = torch.arange(batch_size, device=image_embeddings.device).unsqueeze(1)
    
    # 检查正确标签是否在top-k中
    correct = (top_k_indices == correct_labels).any(dim=1).sum().item()
    
    accuracy = correct / batch_size
    
    return accuracy


if __name__ == "__main__":
    # 测试损失函数
    print("Testing loss functions...")
    
    batch_size = 16
    embedding_dim = 512
    
    # 创建随机embedding
    img_emb = torch.randn(batch_size, embedding_dim)
    path_emb = torch.randn(batch_size, embedding_dim)
    temporal_info = torch.randint(0, 1000, (batch_size,))
    
    # 测试InfoNCE损失
    infonce = InfoNCELoss(temperature=0.07)
    loss = infonce(img_emb, path_emb)
    print(f"\nInfoNCE Loss: {loss.item():.4f}")
    
    # 测试组合损失
    combined_loss = CombinedLoss(temperature=0.07, temporal_weight=0.1, use_temporal=True)
    loss_dict = combined_loss(img_emb, path_emb, temporal_info)
    print(f"\nCombined Loss:")
    for key, value in loss_dict.items():
        if key != 'loss':
            print(f"  {key}: {value:.4f}")
    
    # 测试准确率计算
    acc_1 = compute_accuracy(img_emb, path_emb, k=1)
    acc_5 = compute_accuracy(img_emb, path_emb, k=5)
    print(f"\nTop-1 Accuracy: {acc_1:.4f}")
    print(f"Top-5 Accuracy: {acc_5:.4f}")

