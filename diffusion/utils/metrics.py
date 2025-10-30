"""评估指标函数"""
import numpy as np
from typing import Tuple, List
from .data_utils import haversine_distance_vectorized


def calculate_track_error(pred_lon: np.ndarray, pred_lat: np.ndarray,
                         true_lon: np.ndarray, true_lat: np.ndarray) -> np.ndarray:
    """计算轨迹误差（公里）
    
    Args:
        pred_lon: 预测经度 (N, T)
        pred_lat: 预测纬度 (N, T)
        true_lon: 真实经度 (N, T)
        true_lat: 真实纬度 (N, T)
        
    Returns:
        track_errors: 轨迹误差数组 (N, T)
    """
    errors = haversine_distance_vectorized(
        pred_lon.flatten(), pred_lat.flatten(),
        true_lon.flatten(), true_lat.flatten()
    )
    return errors.reshape(pred_lon.shape)


def calculate_wind_mae(pred_wind: np.ndarray, true_wind: np.ndarray) -> float:
    """计算风速平均绝对误差（m/s）
    
    Args:
        pred_wind: 预测风速
        true_wind: 真实风速
        
    Returns:
        MAE
    """
    return np.mean(np.abs(pred_wind - true_wind))


def calculate_crps(predictions: np.ndarray, ground_truth: np.ndarray) -> float:
    """计算连续分级概率评分（CRPS）
    
    Args:
        predictions: 预测集合 (num_samples, ...)
        ground_truth: 真实值 (...)
        
    Returns:
        CRPS值
    """
    num_samples = predictions.shape[0]
    
    # 计算第一项：|预测 - 真实|的期望
    term1 = np.mean(np.abs(predictions - ground_truth))
    
    # 计算第二项：|预测_i - 预测_j|的期望
    term2 = 0
    for i in range(num_samples):
        for j in range(i + 1, num_samples):
            term2 += np.mean(np.abs(predictions[i] - predictions[j]))
    term2 = term2 / (num_samples * (num_samples - 1) / 2)
    
    crps = term1 - 0.5 * term2
    return crps


def calculate_metrics(predictions: np.ndarray, 
                     targets: np.ndarray,
                     denormalize_fn=None) -> dict:
    """计算综合评估指标
    
    Args:
        predictions: 预测值 (N, T, 3) 或 (num_samples, N, T, 3)
        targets: 真实值 (N, T, 3)
        denormalize_fn: 反标准化函数
        
    Returns:
        指标字典
    """
    # 反标准化
    if denormalize_fn is not None:
        if predictions.ndim == 4:  # Ensemble predictions
            pred_denorm = np.array([denormalize_fn(p) for p in predictions])
        else:
            pred_denorm = denormalize_fn(predictions)
        target_denorm = denormalize_fn(targets)
    else:
        pred_denorm = predictions
        target_denorm = targets
    
    metrics = {}
    
    # 如果是ensemble预测
    if pred_denorm.ndim == 4:
        # 使用均值作为点预测
        pred_mean = np.mean(pred_denorm, axis=0)
        
        # 轨迹误差
        track_errors = calculate_track_error(
            pred_mean[..., 0], pred_mean[..., 1],
            target_denorm[..., 0], target_denorm[..., 1]
        )
        metrics['track_error_mean'] = np.mean(track_errors)
        metrics['track_error_std'] = np.std(track_errors)
        
        # 风速MAE
        metrics['wind_mae'] = calculate_wind_mae(pred_mean[..., 2], target_denorm[..., 2])
        
        # CRPS
        crps_values = []
        for i in range(pred_denorm.shape[1]):  # 遍历样本
            for t in range(pred_denorm.shape[2]):  # 遍历时间步
                crps = calculate_crps(pred_denorm[:, i, t], target_denorm[i, t])
                crps_values.append(crps)
        metrics['crps'] = np.mean(crps_values)
        
        # Ensemble spread
        ensemble_std = np.std(pred_denorm, axis=0)
        metrics['ensemble_spread'] = np.mean(ensemble_std)
        
    else:
        # 轨迹误差
        track_errors = calculate_track_error(
            pred_denorm[..., 0], pred_denorm[..., 1],
            target_denorm[..., 0], target_denorm[..., 1]
        )
        metrics['track_error_mean'] = np.mean(track_errors)
        metrics['track_error_std'] = np.std(track_errors)
        
        # 风速MAE
        metrics['wind_mae'] = calculate_wind_mae(pred_denorm[..., 2], target_denorm[..., 2])
        
        # 位置MAE
        metrics['lon_mae'] = np.mean(np.abs(pred_denorm[..., 0] - target_denorm[..., 0]))
        metrics['lat_mae'] = np.mean(np.abs(pred_denorm[..., 1] - target_denorm[..., 1]))
    
    # 时间步分解误差
    if pred_denorm.ndim == 4:
        pred_for_timestep = np.mean(pred_denorm, axis=0)
    else:
        pred_for_timestep = pred_denorm
    
    timestep_errors = []
    for t in range(target_denorm.shape[1]):
        t_error = calculate_track_error(
            pred_for_timestep[:, t, 0], pred_for_timestep[:, t, 1],
            target_denorm[:, t, 0], target_denorm[:, t, 1]
        )
        timestep_errors.append(np.mean(t_error))
    metrics['timestep_errors'] = np.array(timestep_errors)
    
    return metrics


def print_metrics(metrics: dict, prefix: str = "") -> None:
    """打印评估指标
    
    Args:
        metrics: 指标字典
        prefix: 前缀字符串
    """
    print(f"\n{prefix}评估指标:")
    print("-" * 50)
    for key, value in metrics.items():
        if key == 'timestep_errors':
            print(f"  {key}:")
            for i, err in enumerate(value):
                print(f"    Step {i+1}: {err:.2f} km")
        elif isinstance(value, (int, float, np.number)):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    print("-" * 50)


def calculate_prediction_interval_coverage(predictions: np.ndarray,
                                           targets: np.ndarray,
                                           confidence: float = 0.9) -> float:
    """计算预测区间覆盖率
    
    Args:
        predictions: Ensemble预测 (num_samples, N, T, D)
        targets: 真实值 (N, T, D)
        confidence: 置信水平
        
    Returns:
        覆盖率
    """
    alpha = (1 - confidence) / 2
    lower = np.quantile(predictions, alpha, axis=0)
    upper = np.quantile(predictions, 1 - alpha, axis=0)
    
    coverage = np.mean((targets >= lower) & (targets <= upper))
    return coverage


def calculate_rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """计算RMSE
    
    Args:
        predictions: 预测值
        targets: 真实值
        
    Returns:
        RMSE
    """
    return np.sqrt(np.mean((predictions - targets) ** 2))


def calculate_mae(predictions: np.ndarray, targets: np.ndarray) -> float:
    """计算MAE
    
    Args:
        predictions: 预测值
        targets: 真实值
        
    Returns:
        MAE
    """
    return np.mean(np.abs(predictions - targets))

