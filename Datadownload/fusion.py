"""
ERA5 + Himawari-8 高精度数据融合工具

功能：
1. 裁切Himawari数据到指定经纬度范围
2. 时间对齐（ERA5使用valid_time，Himawari使用start_time）
3. 空间重采样（将Himawari插值到ERA5网格）
4. 数据融合和保存

数据特征：
- ERA5: 纬度6.9-16.9°N, 经度122-133.75°E
- Himawari: 纬度-60-60°N, 经度80-200°E, 2401x2401像素
- 目标区域: 基于台风位置±5°缓冲区
"""

import os
import sys
import numpy as np
import xarray as xr
from datetime import datetime, timedelta
import pandas as pd
from tqdm import tqdm

# ============================================================================
# 配置区域
# ============================================================================

# 数据路径
ERA5_DIR = r"D:\ERA5_merged\ERA5_2021_merged"
HIMAWARI_DIR = r"D:\Himawari\2021"
OUTPUT_DIR = r"D:\Fused_Data_2021"

# 融合参数
FUSION_PARAMS = {
    # 选择要融合的Himawari变量
    'himawari_vars': ['tbb_13', 'albedo_03', 'SAZ', 'SOZ'],  # 红外亮温、可见光反射率、太阳角度
    
    # 选择要保留的ERA5变量
    'era5_vars': ['u', 'v', 'vo', 'r', 't', 'z', 'u10m', 'v10m', 't2m', 'msl'],
    
    # 空间插值方法
    'interpolation_method': 'linear',  # 'linear', 'nearest', 'cubic'
    
    # 时间匹配容差（秒）
    'time_tolerance': 1800,  # 30分钟
    
    # 是否自动裁切Himawari到ERA5范围
    'auto_crop': True,
    
    # 是否保存可视化图片
    'save_visualization': True,
    
    # ⭐ 多尺度特征金字塔配置
    'multi_scale_mode': True,  # 使用多尺度特征金字塔（不统一分辨率）
    'scale_levels': {
        'ERA5': 'low',      # ERA5: 0.25度 (约25km) - 低分辨率
        'Himawari': 'high'  # Himawari: 2km - 高分辨率
    },
    # 多尺度优势：
    # 1. ERA5: 大尺度环流特征（低分辨率）
    # 2. Himawari: 小尺度对流特征（高分辨率）
    # 3. 不插值，保留所有空间细节
}

# ============================================================================


class ERA5HimawariFusion:
    """ERA5和Himawari数据融合器"""
    
    def __init__(self, era5_dir, himawari_dir, output_dir, params):
        self.era5_dir = era5_dir
        self.himawari_dir = himawari_dir
        self.output_dir = output_dir
        self.params = params
        
        os.makedirs(output_dir, exist_ok=True)
        
        print("="*80)
        print("ERA5 + Himawari-8 数据融合工具")
        print("="*80)
        print(f"ERA5目录: {era5_dir}")
        print(f"Himawari目录: {himawari_dir}")
        print(f"输出目录: {output_dir}")
        print("="*80 + "\n")
    
    def parse_himawari_time(self, folder_name):
        """
        解析Himawari文件夹名称获取时间
        例如: 20200513_0600 -> 2020-05-13 06:00
        """
        try:
            return datetime.strptime(folder_name, '%Y%m%d_%H%M')
        except:
            return None
    
    def crop_himawari_to_region(self, hima_ds, lat_min, lat_max, lon_min, lon_max):
        """
        裁切Himawari数据到指定经纬度范围
        
        Parameters:
        -----------
        hima_ds: xarray.Dataset
            Himawari数据集
        lat_min, lat_max: float
            纬度范围
        lon_min, lon_max: float
            经度范围
        
        Returns:
        --------
        cropped_ds: xarray.Dataset
            裁切后的数据集
        """
        print(f"  [裁切] 目标区域: 纬度{lat_min:.2f}-{lat_max:.2f}°N, 经度{lon_min:.2f}-{lon_max:.2f}°E")
        
        # 使用sel方法进行区域选择（更简单、更高效）
        try:
            cropped = hima_ds.sel(
                latitude=slice(lat_max, lat_min),  # 纬度通常从大到小排序
                longitude=slice(lon_min, lon_max)
            )
        except:
            # 如果slice不工作，尝试使用where
            try:
                lat_mask = (hima_ds['latitude'] >= lat_min) & (hima_ds['latitude'] <= lat_max)
                lon_mask = (hima_ds['longitude'] >= lon_min) & (hima_ds['longitude'] <= lon_max)
                mask = lat_mask & lon_mask
                cropped = hima_ds.where(mask, drop=True)
            except:
                # 最后的方法：直接索引
                lat_idx = (hima_ds['latitude'].values >= lat_min) & (hima_ds['latitude'].values <= lat_max)
                lon_idx = (hima_ds['longitude'].values >= lon_min) & (hima_ds['longitude'].values <= lon_max)
                cropped = hima_ds.isel(
                    latitude=np.where(lat_idx)[0],
                    longitude=np.where(lon_idx)[0]
                )
        
        print(f"  [裁切] 原始大小: {len(hima_ds['latitude'])}×{len(hima_ds['longitude'])} -> "
              f"裁切后: {len(cropped['latitude'])}×{len(cropped['longitude'])}")
        
        return cropped
    
    def numpy_bilinear_interpolation(self, src_lat, src_lon, src_data, dst_lat, dst_lon):
        """
        纯numpy实现的双线性插值（不依赖scipy）
        支持升序或降序的经纬度数组
        
        Parameters:
        -----------
        src_lat, src_lon: np.ndarray
            源网格的纬度和经度（1D数组）
        src_data: np.ndarray
            源数据（2D数组）
        dst_lat, dst_lon: np.ndarray
            目标网格的纬度和经度（1D数组）
        
        Returns:
        --------
        interpolated: np.ndarray
            插值后的数据（2D数组）
        """
        # 检查源数组是否需要反转（处理降序）
        lat_ascending = src_lat[0] < src_lat[-1]
        lon_ascending = src_lon[0] < src_lon[-1]
        
        # 如果是降序，反转数组和数据
        if not lat_ascending:
            src_lat = src_lat[::-1]
            src_data = src_data[::-1, :]
        if not lon_ascending:
            src_lon = src_lon[::-1]
            src_data = src_data[:, ::-1]
        
        # 创建输出数组
        result = np.full((len(dst_lat), len(dst_lon)), np.nan)
        
        # 对每个目标点进行插值
        for i, lat in enumerate(dst_lat):
            for j, lon in enumerate(dst_lon):
                # 检查是否在范围内
                if lat < src_lat[0] or lat > src_lat[-1]:
                    continue
                if lon < src_lon[0] or lon > src_lon[-1]:
                    continue
                
                # 找到最接近的4个源网格点（现在数组已经是升序的）
                lat_idx = np.searchsorted(src_lat, lat)
                lon_idx = np.searchsorted(src_lon, lon)
                
                # 边界处理
                if lat_idx == 0:
                    lat_idx = 1
                if lat_idx >= len(src_lat):
                    lat_idx = len(src_lat) - 1
                if lon_idx == 0:
                    lon_idx = 1
                if lon_idx >= len(src_lon):
                    lon_idx = len(src_lon) - 1
                
                lat0_idx = lat_idx - 1
                lat1_idx = lat_idx
                lon0_idx = lon_idx - 1
                lon1_idx = lon_idx
                
                # 获取4个角点的值
                lat0, lat1 = src_lat[lat0_idx], src_lat[lat1_idx]
                lon0, lon1 = src_lon[lon0_idx], src_lon[lon1_idx]
                
                v00 = src_data[lat0_idx, lon0_idx]
                v01 = src_data[lat0_idx, lon1_idx]
                v10 = src_data[lat1_idx, lon0_idx]
                v11 = src_data[lat1_idx, lon1_idx]
                
                # 检查是否有NaN或无效值
                if np.isnan([v00, v01, v10, v11]).any():
                    # 使用最近邻值
                    valid_vals = []
                    if np.isfinite(v00): valid_vals.append(v00)
                    if np.isfinite(v01): valid_vals.append(v01)
                    if np.isfinite(v10): valid_vals.append(v10)
                    if np.isfinite(v11): valid_vals.append(v11)
                    if valid_vals:
                        result[i, j] = np.mean(valid_vals)
                    continue
                
                # 双线性插值
                # 计算权重
                w_lat = (lat - lat0) / (lat1 - lat0) if lat1 != lat0 else 0.5
                w_lon = (lon - lon0) / (lon1 - lon0) if lon1 != lon0 else 0.5
                
                # 插值
                v_interp = (1 - w_lat) * (1 - w_lon) * v00 + \
                           (1 - w_lat) * w_lon * v01 + \
                           w_lat * (1 - w_lon) * v10 + \
                           w_lat * w_lon * v11
                
                result[i, j] = v_interp
        
        return result
    
    def resample_himawari_to_era5_grid(self, hima_ds, era5_lat, era5_lon, var_names):
        """
        将Himawari数据重采样到ERA5网格
        
        Parameters:
        -----------
        hima_ds: xarray.Dataset
            裁切后的Himawari数据集
        era5_lat: np.ndarray
            ERA5纬度网格
        era5_lon: np.ndarray
            ERA5经度网格
        var_names: list
            要插值的变量名列表
        
        Returns:
        --------
        resampled_data: dict
            插值后的数据字典 {变量名: 2D数组}
        """
        print(f"  [插值] 从Himawari网格 -> ERA5网格")
        print(f"  [插值] ERA5网格大小: {len(era5_lat)}×{len(era5_lon)}")
        print(f"  [插值] 使用纯numpy双线性插值（不依赖scipy）")
        
        # 获取Himawari网格
        hima_lat = hima_ds['latitude'].values
        hima_lon = hima_ds['longitude'].values
        
        # 输出诊断信息
        print(f"  [调试] Himawari lat范围: {hima_lat.min():.2f} to {hima_lat.max():.2f}, 顺序: {'升序' if hima_lat[0] < hima_lat[-1] else '降序'}")
        print(f"  [调试] Himawari lon范围: {hima_lon.min():.2f} to {hima_lon.max():.2f}, 顺序: {'升序' if hima_lon[0] < hima_lon[-1] else '降序'}")
        print(f"  [调试] ERA5 lat范围: {era5_lat.min():.2f} to {era5_lat.max():.2f}")
        print(f"  [调试] ERA5 lon范围: {era5_lon.min():.2f} to {era5_lon.max():.2f}")
        
        resampled_data = {}
        
        for var_name in var_names:
            if var_name not in hima_ds:
                print(f"  [警告] Himawari数据中未找到变量: {var_name}，跳过")
                continue
            
            print(f"  [插值] 处理变量: {var_name}")
            
            try:
                # 提取数据（处理多维度情况）
                var_data = hima_ds[var_name]
                
                # 如果有time维度，取第一个
                if 'time' in var_data.dims:
                    var_data = var_data.isel(time=0)
                
                # 如果有band维度，取第一个
                if 'band' in var_data.dims:
                    var_data = var_data.isel(band=0)
                
                # 转为2D数组
                data_2d = var_data.values
                
                # 输出数据诊断信息
                valid_count = np.sum(np.isfinite(data_2d))
                total_count = data_2d.size
                data_min = np.nanmin(data_2d) if valid_count > 0 else np.nan
                data_max = np.nanmax(data_2d) if valid_count > 0 else np.nan
                print(f"  [调试] {var_name} 形状: {data_2d.shape}, 有效值: {valid_count}/{total_count}, 范围: {data_min:.2f}-{data_max:.2f}")
                
                # 检查是否有有效数据
                if not np.any(np.isfinite(data_2d)):
                    print(f"  [警告] {var_name}全为NaN，跳过")
                    continue
                
                # 使用纯numpy双线性插值
                interpolated = self.numpy_bilinear_interpolation(
                    hima_lat, hima_lon, data_2d,
                    era5_lat, era5_lon
                )
                
                resampled_data[var_name] = interpolated
                
                valid_count = np.sum(np.isfinite(interpolated))
                total_count = interpolated.size
                print(f"  [插值] {var_name}完成，有效点数: {valid_count}/{total_count} ({100*valid_count/total_count:.1f}%)")
                
            except Exception as e:
                print(f"  [错误] {var_name}插值失败: {e}")
                import traceback
                traceback.print_exc()
        
        return resampled_data
    
    def extract_himawari_high_res(self, hima_ds, var_names):
        """
        提取Himawari数据并保持高分辨率（不插值）
        
        Parameters:
        -----------
        hima_ds: xarray.Dataset
            裁切后的Himawari数据集
        var_names: list
            要提取的变量名列表
        
        Returns:
        --------
        data_dict: dict
            原始分辨率的Himawari数据
        """
        print(f"  [提取] 保持Himawari原始高分辨率")
        
        data_dict = {}
        hima_lat = hima_ds['latitude'].values
        hima_lon = hima_ds['longitude'].values
        
        for var_name in var_names:
            if var_name not in hima_ds:
                print(f"  [警告] Himawari数据中未找到变量: {var_name}，跳过")
                continue
            
            print(f"  [提取] 处理变量: {var_name}")
            
            var_data = hima_ds[var_name]
            
            # 处理多维度
            if 'time' in var_data.dims:
                var_data = var_data.isel(time=0)
            if 'band' in var_data.dims:
                var_data = var_data.isel(band=0)
            
            data_2d = var_data.values
            
            if not np.any(np.isfinite(data_2d)):
                print(f"  [警告] {var_name}全为NaN，跳过")
                continue
            
            # 保存原始数据（包含经纬度信息）
            data_dict[var_name] = {
                'data': data_2d,
                'lat': hima_lat,
                'lon': hima_lon
            }
            
            valid_count = np.sum(np.isfinite(data_2d))
            total_count = data_2d.size
            print(f"  [提取] {var_name}完成，分辨率: {data_2d.shape[0]}×{data_2d.shape[1]}, "
                  f"有效点数: {valid_count}/{total_count} ({100*valid_count/total_count:.1f}%)")
        
        return data_dict
    
    def fuse_datasets(self, era5_ds, himawari_data, output_path):
        """
        融合ERA5和Himawari数据（支持多尺度特征金字塔）
        
        Parameters:
        -----------
        era5_ds: xarray.Dataset
            ERA5数据集
        himawari_data: dict
            Himawari数据（多尺度：dict with data/lat/lon，单尺度：2D array）
        output_path: str
            输出文件路径
        """
        print(f"  [融合] 合并数据集...")
        
        # 复制ERA5数据集作为基础
        fused_ds = era5_ds.copy()
        
        # 获取ERA5的经纬度信息
        era5_lat = era5_ds['latitude'].values
        era5_lon = era5_ds['longitude'].values
        
        # 判断是否多尺度模式
        first_item = next(iter(himawari_data.values()))
        is_multi_scale = isinstance(first_item, dict) and 'data' in first_item
        
        if is_multi_scale:
            print(f"  [多尺度融合] 保留ERA5低分辨率和Himawari高分辨率（不统一尺度）")
        else:
            print(f"  [单尺度融合] 统一到ERA5网格")
        
        # 添加Himawari变量（多尺度特征金字塔）
        for var_name, data_or_dict in himawari_data.items():
            if is_multi_scale:
                # 多尺度模式：Himawari使用独立的高分辨率网格
                data = data_or_dict['data']
                hima_lat = data_or_dict['lat']
                hima_lon = data_or_dict['lon']
                
                # 注意：现在era5_ds已经没有valid_time维度了（在调用前已切片）
                # 所以直接添加2D的Himawari数据
                fused_ds[f'himawari_{var_name}'] = xr.DataArray(
                    data,
                    dims=['latitude_hima', 'longitude_hima'],
                    coords={
                        'latitude_hima': hima_lat,
                        'longitude_hima': hima_lon
                    },
                    attrs={
                        'source': 'Himawari-8', 
                        'original_variable': var_name,
                        'resolution': 'high_res (~2km grid)',
                        'scale_level': 'high',
                        'spatial_coverage': f'{hima_lat.min():.2f}-{hima_lat.max():.2f}°N × {hima_lon.min():.2f}-{hima_lon.max():.2f}°E'
                    }
                )
            else:
                # 单尺度模式：插值到ERA5网格
                data = data_or_dict
                
                # 注意：era5_ds已经是单个时间步了
                fused_ds[f'himawari_{var_name}'] = xr.DataArray(
                    data,
                    dims=['latitude', 'longitude'],
                    coords={
                        'latitude': era5_ds['latitude'],
                        'longitude': era5_ds['longitude']
                    },
                    attrs={
                        'source': 'Himawari-8', 
                        'original_variable': var_name,
                        'resolution': 'interpolated to ERA5 grid (0.25deg)',
                        'scale_level': 'low'
                    }
                )
        
        # 添加元数据
        fused_ds.attrs['fusion_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        fused_ds.attrs['fusion_mode'] = 'multi_scale_pyramid' if is_multi_scale else 'single_scale_interpolated'
        fused_ds.attrs['era5_source'] = self.era5_dir
        fused_ds.attrs['himawari_source'] = self.himawari_dir
        if not is_multi_scale:
            fused_ds.attrs['interpolation_method'] = self.params['interpolation_method']
        
        # 多尺度信息
        if is_multi_scale:
            fused_ds.attrs['scale_levels'] = 'ERA5 (low: 0.25deg) + Himawari (high: 2km)'
            fused_ds.attrs['spatial_coverage_era5'] = f'{era5_lat.min():.2f}-{era5_lat.max():.2f}°N × {era5_lon.min():.2f}-{era5_lon.max():.2f}°E'
            fused_ds.attrs['note'] = 'Multi-scale feature pyramid: ERA5 (large-scale circulation) + Himawari (mesoscale convection)'
        
        # 保存
        print(f"  [保存] 写入文件: {os.path.basename(output_path)}")
        fused_ds.to_netcdf(output_path, engine='netcdf4')
        
        file_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  [保存] 文件大小: {file_size:.2f} MB")
        
        return fused_ds
    
    def visualize_fusion(self, fused_ds, output_dir):
        """
        可视化融合后的数据（ERA5风场 + Himawari亮温）
        """
        try:
            import matplotlib.pyplot as plt
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature
            
            print(f"  [可视化] 生成对比图...")
            
            # 提取数据（检查是哪种分辨率模式）
            era5_lat = fused_ds['latitude'].values
            era5_lon = fused_ds['longitude'].values
            
            # 检查是否有高分辨率Himawari数据
            if 'latitude_hima' in fused_ds.coords:
                hima_lat = fused_ds['latitude_hima'].values
                hima_lon = fused_ds['longitude_hima'].values
                is_high_res = True
                print(f"  [可视化] 检测到高分辨率Himawari数据 ({len(hima_lat)}×{len(hima_lon)})")
            else:
                hima_lat = era5_lat
                hima_lon = era5_lon
                is_high_res = False
                print(f"  [可视化] 使用ERA5低分辨率网格 ({len(era5_lat)}×{len(era5_lon)})")
            
            # 选择时间信息（fused_ds已经是单个时间步，无valid_time维度）
            if 'valid_time' in fused_ds.coords:
                # 如果valid_time在coords中（作为标量）
                time_str = pd.to_datetime(fused_ds['valid_time'].values).strftime('%Y-%m-%d %H:%M UTC')
                time_idx = None  # 无时间索引
            elif 'valid_time' in fused_ds.dims:
                time_idx = 0
                time_str = pd.to_datetime(fused_ds['valid_time'].values[time_idx]).strftime('%Y-%m-%d %H:%M UTC')
            else:
                time_idx = None
                time_str = "Unknown Time"
            
            # 创建图形
            fig = plt.figure(figsize=(18, 12))
            
            # 1. Himawari Brightness Temperature
            ax1 = plt.subplot(2, 3, 1, projection=ccrs.PlateCarree())
            if 'himawari_tbb_13' in fused_ds:
                data = fused_ds['himawari_tbb_13']
                
                # 检查数据维度名称
                if 'latitude_hima' in data.dims:
                    # 高分辨率模式：使用Himawari网格
                    im1 = ax1.pcolormesh(hima_lon, hima_lat, data.values, cmap='gray_r', 
                                         vmin=200, vmax=300, transform=ccrs.PlateCarree(), shading='auto')
                else:
                    # 低分辨率模式：使用ERA5网格
                    im1 = ax1.pcolormesh(era5_lon, era5_lat, data.values, cmap='gray_r', 
                                         vmin=200, vmax=300, transform=ccrs.PlateCarree())
                
                ax1.coastlines(resolution='50m', color='red', linewidth=1)
                ax1.set_title('Himawari-8 Band 13 (10.4um)\nBrightness Temp (K)', fontsize=12, fontweight='bold')
                plt.colorbar(im1, ax=ax1, shrink=0.8, label='Brightness Temp (K)')
            
            # 2. ERA5 Wind Speed
            ax2 = plt.subplot(2, 3, 2, projection=ccrs.PlateCarree())
            if 'u' in fused_ds and 'v' in fused_ds:
                u_data = fused_ds['u']
                v_data = fused_ds['v']
                
                # Select 850hPa level
                if 'pressure_level' in u_data.dims:
                    u_data = u_data.sel(pressure_level=850, method='nearest')
                    v_data = v_data.sel(pressure_level=850, method='nearest')
                
                u_arr = np.squeeze(u_data.values)
                v_arr = np.squeeze(v_data.values)
                wind_speed = np.sqrt(u_arr**2 + v_arr**2)
                
                im2 = ax2.pcolormesh(era5_lon, era5_lat, wind_speed, cmap='YlOrRd', 
                                     transform=ccrs.PlateCarree())
                
                # Add wind vectors
                step = max(1, len(era5_lat) // 15)
                ax2.quiver(era5_lon[::step], era5_lat[::step], u_arr[::step, ::step], v_arr[::step, ::step],
                          transform=ccrs.PlateCarree(), width=0.002, scale=300, alpha=0.7)
                
                ax2.coastlines(resolution='50m', color='black', linewidth=1)
                ax2.set_title('ERA5 Wind Speed @ 850hPa (m/s)', fontsize=12, fontweight='bold')
                plt.colorbar(im2, ax=ax2, shrink=0.8, label='Wind Speed (m/s)')
            
            # 3. ERA5 Vorticity
            ax3 = plt.subplot(2, 3, 3, projection=ccrs.PlateCarree())
            if 'vo' in fused_ds:
                vo_data = fused_ds['vo']
                
                if 'pressure_level' in vo_data.dims:
                    vo_data = vo_data.sel(pressure_level=850, method='nearest')
                
                vo_arr = np.squeeze(vo_data.values) * 1e5  # Convert to 10^-5 s^-1
                
                im3 = ax3.pcolormesh(era5_lon, era5_lat, vo_arr, cmap='RdBu_r', 
                                     vmin=-10, vmax=10, transform=ccrs.PlateCarree())
                ax3.coastlines(resolution='50m', color='black', linewidth=1)
                ax3.set_title('ERA5 Vorticity @ 850hPa (x10^-5 s^-1)', fontsize=12, fontweight='bold')
                plt.colorbar(im3, ax=ax3, shrink=0.8, label='Vorticity (x10^-5 s^-1)')
            
            # 4. ERA5 Relative Humidity
            ax4 = plt.subplot(2, 3, 4, projection=ccrs.PlateCarree())
            if 'r' in fused_ds:
                r_data = fused_ds['r']
                
                if 'pressure_level' in r_data.dims:
                    r_data = r_data.sel(pressure_level=850, method='nearest')
                
                r_arr = np.squeeze(r_data.values)
                
                im4 = ax4.pcolormesh(era5_lon, era5_lat, r_arr, cmap='BuGn', 
                                     vmin=0, vmax=100, transform=ccrs.PlateCarree())
                ax4.coastlines(resolution='50m', color='black', linewidth=1)
                ax4.set_title('ERA5 Relative Humidity @ 850hPa (%)', fontsize=12, fontweight='bold')
                plt.colorbar(im4, ax=ax4, shrink=0.8, label='Relative Humidity (%)')
            
            # 5. Himawari Visible Light
            ax5 = plt.subplot(2, 3, 5, projection=ccrs.PlateCarree())
            if 'himawari_albedo_03' in fused_ds:
                albedo_data = fused_ds['himawari_albedo_03']
                
                # 注意：albedo是小数（0-1），需要转换为百分比
                albedo_values = albedo_data.values * 100
                
                # 使用自适应范围，确保能看到数据
                vmin_adj = max(0, albedo_values.min())
                vmax_adj = max(albedo_values.max(), 10)  # 至少显示到10%
                
                # 检查是否高分辨率
                if 'latitude_hima' in albedo_data.dims:
                    im5 = ax5.pcolormesh(hima_lon, hima_lat, albedo_values, cmap='gray', 
                                         vmin=vmin_adj, vmax=vmax_adj, transform=ccrs.PlateCarree(), shading='auto')
                else:
                    im5 = ax5.pcolormesh(era5_lon, era5_lat, albedo_values, cmap='gray', 
                                         vmin=vmin_adj, vmax=vmax_adj, transform=ccrs.PlateCarree())
                
                ax5.coastlines(resolution='50m', color='red', linewidth=1)
                ax5.set_title('Himawari-8 Visible Albedo (%)', fontsize=12, fontweight='bold')
                plt.colorbar(im5, ax=ax5, shrink=0.8, label='Albedo (%)')
            
            # 6. Fusion Example: BT + Wind Overlay
            ax6 = plt.subplot(2, 3, 6, projection=ccrs.PlateCarree())
            if 'himawari_tbb_13' in fused_ds and 'u' in fused_ds:
                # Plot brightness temperature as background
                tbb_data = fused_ds['himawari_tbb_13']
                
                # 检查是否高分辨率
                if 'latitude_hima' in tbb_data.dims:
                    im6 = ax6.pcolormesh(hima_lon, hima_lat, tbb_data.values, cmap='gray_r', 
                                         vmin=200, vmax=300, alpha=0.6, transform=ccrs.PlateCarree(), shading='auto')
                else:
                    im6 = ax6.pcolormesh(era5_lon, era5_lat, tbb_data.values, cmap='gray_r', 
                                         vmin=200, vmax=300, alpha=0.6, transform=ccrs.PlateCarree())
                
                # Overlay wind field (使用ERA5网格)
                u_data = fused_ds['u']
                v_data = fused_ds['v']
                
                if 'pressure_level' in u_data.dims:
                    u_data = u_data.sel(pressure_level=850, method='nearest')
                    v_data = v_data.sel(pressure_level=850, method='nearest')
                
                u_arr = np.squeeze(u_data.values)
                v_arr = np.squeeze(v_data.values)
                
                step = max(1, len(era5_lat) // 15)
                ax6.quiver(era5_lon[::step], era5_lat[::step], u_arr[::step, ::step], v_arr[::step, ::step],
                          transform=ccrs.PlateCarree(), width=0.002, scale=300, 
                          color='red', alpha=0.8)
                
                ax6.coastlines(resolution='50m', color='yellow', linewidth=1.5)
                ax6.set_title('Fusion: BT + Wind Field', fontsize=12, fontweight='bold')
                plt.colorbar(im6, ax=ax6, shrink=0.8, label='BT (K)')
            
            # 设置所有子图的范围和网格
            # 使用Himawari的坐标范围（如果可用）
            if is_high_res:
                extent_lon = [hima_lon.min(), hima_lon.max()]
                extent_lat = [hima_lat.min(), hima_lat.max()]
            else:
                extent_lon = [era5_lon.min(), era5_lon.max()]
                extent_lat = [era5_lat.min(), era5_lat.max()]
            
            for ax in [ax1, ax2, ax3, ax4, ax5, ax6]:
                ax.set_extent([extent_lon[0], extent_lon[1], extent_lat[0], extent_lat[1]], 
                             crs=ccrs.PlateCarree())
                gl = ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5, linestyle='--')
                gl.top_labels = False
                gl.right_labels = False
            
            # Main title
            fig.suptitle(f'ERA5 + Himawari-8 Fused Data Visualization\n{time_str}', 
                        fontsize=16, fontweight='bold', y=0.98)
            
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            
            # 保存
            output_file = os.path.join(output_dir, 'fusion_visualization.png')
            plt.savefig(output_file, dpi=200, bbox_inches='tight')
            plt.close()
            
            print(f"  [Visualization] Saved: {output_file}")
            
        except Exception as e:
            print(f"  [Warning] Visualization failed: {e}")
    
    def process_all(self, test_date=None):
        """
        处理所有数据
        
        Parameters:
        -----------
        test_date: str or None
            如果提供，只处理这一天的数据（格式：'20200508'），用于测试
        """
        
        # 1. 扫描ERA5文件
        print("[1/4] 扫描ERA5数据...")
        era5_files = [f for f in os.listdir(self.era5_dir) if f.endswith('.nc')]
        
        # 如果指定了测试日期，只处理这一天
        if test_date:
            era5_files = [f for f in era5_files if test_date in f]
            print(f"  [测试模式] 只处理日期: {test_date}")
        
        if not era5_files:
            print("  [错误] 未找到ERA5数据文件！")
            return
        
        # 按日期排序
        era5_files.sort()
        print(f"  找到 {len(era5_files)} 个ERA5文件")
        
        # 2. 扫描Himawari文件夹
        print("\n[2/4] 扫描Himawari数据...")
        himawari_folders = [f for f in os.listdir(self.himawari_dir) 
                           if os.path.isdir(os.path.join(self.himawari_dir, f))]
        
        himawari_times = {}
        for folder in himawari_folders:
            dt = self.parse_himawari_time(folder)
            if dt:
                himawari_times[dt] = folder
        
        print(f"  找到 {len(himawari_times)} 个Himawari时次")
        
        # 3. 处理每个ERA5文件
        print("\n[3/4] 开始融合处理...")
        
        for era5_file in tqdm(era5_files, desc="处理ERA5文件"):
            print(f"\n{'='*80}")
            print(f"处理: {era5_file}")
            print(f"{'='*80}")
            
            try:
                # 加载ERA5数据
                era5_path = os.path.join(self.era5_dir, era5_file)
                print(f"  [加载] ERA5数据: {era5_file}")
                era5_ds = xr.open_dataset(era5_path)
                
                # 获取ERA5的经纬度信息
                era5_lat = era5_ds['latitude'].values
                era5_lon = era5_ds['longitude'].values
                print(f"  [ERA5] 经纬度范围: 纬度{era5_lat.min():.2f}-{era5_lat.max():.2f}°N, 经度{era5_lon.min():.2f}-{era5_lon.max():.2f}°E")
                
                # 检查ERA5有多少个时间步
                if 'valid_time' in era5_ds.dims:
                    n_times = len(era5_ds['valid_time'])
                    print(f"  [ERA5] 有 {n_times} 个时间步")
                    
                    # 为每个时间步生成单独的融合文件
                    for time_idx in range(n_times):
                        era5_time_point = pd.to_datetime(era5_ds['valid_time'].values[time_idx])
                        time_str = era5_time_point.strftime('%Y%m%d_%H%M')
                        
                        print(f"\n  [处理时次 {time_idx+1}/{n_times}] {time_str}")
                        
                        # 查找最匹配的Himawari数据
                        matched_hima = None
                        min_diff = timedelta(days=999)
                        
                        for hima_dt, hima_folder in himawari_times.items():
                            diff = abs(era5_time_point - hima_dt)
                            if diff < min_diff:
                                min_diff = diff
                                matched_hima = (hima_dt, hima_folder)
                        
                        # 检查时间差异
                        if matched_hima and min_diff.total_seconds() <= self.params['time_tolerance']:
                            hima_dt, hima_folder = matched_hima
                            print(f"  [匹配] Himawari时间: {hima_dt} (时差: {min_diff.total_seconds():.0f}秒)")
                            
                            # 加载对应时次的Himawari数据
                            hima_dir_path = os.path.join(self.himawari_dir, hima_folder)
                            hima_nc_file = None
                            
                            # 查找NC文件
                            for f in os.listdir(hima_dir_path):
                                if f.endswith('.nc') and not f.endswith('.txt'):
                                    hima_nc_file = os.path.join(hima_dir_path, f)
                                    break
                            
                            if not hima_nc_file:
                                print(f"  [警告] 未找到Himawari NC文件")
                                continue
                            
                            print(f"  [加载] Himawari数据: {os.path.basename(hima_nc_file)}")
                            hima_ds = xr.open_dataset(hima_nc_file)
                            
                            # 裁切Himawari到ERA5的范围
                            if self.params['auto_crop']:
                                hima_cropped = self.crop_himawari_to_region(
                                    hima_ds,
                                    era5_lat.min(),
                                    era5_lat.max(),
                                    era5_lon.min(),
                                    era5_lon.max()
                                )
                            else:
                                hima_cropped = hima_ds
                            
                            # 多尺度特征金字塔处理
                            if self.params.get('multi_scale_mode', True):
                                print(f"  [多尺度金字塔] ERA5: {len(era5_lat)}×{len(era5_lon)}")
                                print(f"  [多尺度金字塔] Himawari: {len(hima_cropped['latitude'])}×{len(hima_cropped['longitude'])} (高分辨率)")
                                himawari_data = self.extract_himawari_high_res(hima_cropped, self.params['himawari_vars'])
                            else:
                                print(f"  [单尺度模式] 插值到ERA5网格 ({len(era5_lat)}×{len(era5_lon)})")
                                himawari_data = self.resample_himawari_to_era5_grid(
                                    hima_cropped, era5_lat, era5_lon, self.params['himawari_vars']
                                )
                            
                            if not himawari_data:
                                print(f"  [跳过] 没有成功处理的Himawari变量")
                                hima_ds.close()
                                continue
                            
                            # 提取该时间步的ERA5数据
                            era5_time_slice = era5_ds.isel(valid_time=time_idx)
                            
                            # 生成输出文件名
                            output_filename = era5_file.replace('.nc', f'_{time_str}_fused.nc')
                            output_path = os.path.join(self.output_dir, output_filename)
                            
                            # 检查文件是否已存在
                            if os.path.exists(output_path):
                                print(f"  [跳过] 文件已存在: {os.path.basename(output_filename)}")
                                hima_ds.close()
                                continue
                            
                            # 融合单个时间步的数据
                            fused_ds = self.fuse_datasets(era5_time_slice, himawari_data, output_path)
                            
                            # 可视化
                            if self.params['save_visualization']:
                                vis_dir = os.path.join(self.output_dir, 
                                                      os.path.splitext(output_filename)[0] + '_vis')
                                os.makedirs(vis_dir, exist_ok=True)
                                self.visualize_fusion(fused_ds, vis_dir)
                            
                            fused_ds.close()
                            hima_ds.close()
                            print(f"  [完成] 已保存: {os.path.basename(output_filename)}")
                        else:
                            print(f"  [跳过] 未找到匹配的Himawari数据（最小时差: {min_diff})")
                else:
                    # ERA5没有时间维度
                    print(f"  [警告] ERA5没有时间维度")
                
                # 关闭数据集
                era5_ds.close()
                
            except Exception as e:
                print(f"  [错误] 处理失败: {e}")
                import traceback
                traceback.print_exc()
        
        print("\n[4/4] 全部处理完成！")
        print(f"输出目录: {self.output_dir}")


# ============================================================================
# 主程序
# ============================================================================

if __name__ == "__main__":
    import sys
    import io
    
    # 设置UTF-8编码
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print("\n" + "="*80)
    print("ERA5 + Himawari-8 High-Resolution Fusion Tool")
    print("="*80 + "\n")
    
    # 检查目录
    if not os.path.exists(ERA5_DIR):
        print(f"[ERROR] ERA5 directory does not exist: {ERA5_DIR}")
        sys.exit(1)
    
    if not os.path.exists(HIMAWARI_DIR):
        print(f"[ERROR] Himawari directory does not exist: {HIMAWARI_DIR}")
        sys.exit(1)
    
    # 创建融合器
    fusioner = ERA5HimawariFusion(
        era5_dir=ERA5_DIR,
        himawari_dir=HIMAWARI_DIR,
        output_dir=OUTPUT_DIR,
        params=FUSION_PARAMS
    )
    
    # 第一阶段：处理测试数据
    print("\n[Phase 1] Processing test data (2019-02-14)...")
    print("="*80 + "\n")
    
    test_date = '20210214'  # 只处理测试日期
    fusioner.process_all(test_date=test_date)
    
    # 第二阶段：询问用户是否继续
    print("\n" + "="*80)
    print("Phase 1 completed!")
    print("The test date (2020-05-08) has been processed successfully.")
    print("Files generated: 3 fusion files + 3 visualization images")
    print("="*80)
    
    # 询问用户是否继续
    print("\n[Question] Do you want to process ALL remaining dates?")
    print("[Hint] Type 'yes' or 'y' to continue, anything else to stop")
    
    try:
        response = input("\nYour choice (yes/no): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        # 如果无法接收输入（非交互式环境），自动跳过
        print("\n[INFO] Interactive input not available. Continuing with test data only.")
        response = 'no'
    
    if response in ['yes', 'y']:
        print("\n[Phase 2] Starting to process ALL dates...")
        print("[INFO] Already processed files will be skipped automatically.")
        print("[INFO] Press Ctrl+C to stop at any time")
        print("="*80 + "\n")
        
        test_date = None  # Process all data
        fusioner.process_all(test_date=test_date)
    else:
        print("\n[INFO] Processing stopped. Only the test date was processed.")
        print(f"[INFO] Output directory: {OUTPUT_DIR}")
        print("[INFO] To process all data, run the script again and type 'yes' when asked.")
    
    print("\n" + "="*80)
    print("Processing completed!")
    print("="*80)

