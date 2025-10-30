import xarray as xr
import matplotlib.pyplot as plt
import numpy as np

print("=== Improved ERA5 vs HRRR Comparison ===")

# 加载 ERA5 数据
print("Loading ERA5 data...")
era5_data = xr.open_dataset('D:/ERA5_merged/ERA5_2018_merged/era5_merged_20180606.nc')

# 选择 2018-06-06T00:00:00 时刻的数据（与HRRR时间匹配）
era5_u_wind = era5_data['u10m'].isel(valid_time=0)
era5_v_wind = era5_data['v10m'].isel(valid_time=0)

print(f"ERA5 data at time 0 (2018-06-06T00:00:00):")
print(f"  U-wind: {era5_u_wind.min().values:.3f} to {era5_u_wind.max().values:.3f} m/s")
print(f"  V-wind: {era5_v_wind.min().values:.3f} to {era5_v_wind.max().values:.3f} m/s")

# 加载 HRRR 生成的数据
print("\nLoading HRRR data...")
hrrr_data = xr.open_dataset('generated_hrrr_output_fixed_v2.nc')

# 获取实际时间
actual_time = hrrr_data.time.values[0]
time_str = str(actual_time)[:19]
print(f"HRRR time: {time_str}")

# 选择第一个时间步和第一个集合成员的HRRR数据
hrrr_u_wind = hrrr_data['prediction_10u'].isel(time=0, ensemble=0)
hrrr_v_wind = hrrr_data['prediction_10v'].isel(time=0, ensemble=0)

print(f"HRRR prediction data:")
print(f"  U-wind: {hrrr_u_wind.min().values:.3f} to {hrrr_u_wind.max().values:.3f} m/s")
print(f"  V-wind: {hrrr_v_wind.min().values:.3f} to {hrrr_v_wind.max().values:.3f} m/s")

# 计算统计信息
print(f"\n=== Statistical Comparison ===")
print(f"ERA5 U-wind mean: {era5_u_wind.mean().values:.3f} m/s, std: {era5_u_wind.std().values:.3f} m/s")
print(f"HRRR U-wind mean: {hrrr_u_wind.mean().values:.3f} m/s, std: {hrrr_u_wind.std().values:.3f} m/s")
print(f"ERA5 V-wind mean: {era5_v_wind.mean().values:.3f} m/s, std: {era5_v_wind.std().values:.3f} m/s")
print(f"HRRR V-wind mean: {hrrr_v_wind.mean().values:.3f} m/s, std: {hrrr_v_wind.std().values:.3f} m/s")

# 计算风速
era5_wind_speed = np.sqrt(era5_u_wind**2 + era5_v_wind**2)
hrrr_wind_speed = np.sqrt(hrrr_u_wind**2 + hrrr_v_wind**2)

print(f"\nWind Speed Comparison:")
print(f"ERA5 wind speed: {era5_wind_speed.min().values:.3f} to {era5_wind_speed.max().values:.3f} m/s")
print(f"HRRR wind speed: {hrrr_wind_speed.min().values:.3f} to {hrrr_wind_speed.max().values:.3f} m/s")
print(f"ERA5 wind speed mean: {era5_wind_speed.mean().values:.3f} m/s")
print(f"HRRR wind speed mean: {hrrr_wind_speed.mean().values:.3f} m/s")

# 创建对比图
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('ERA5 vs HRRR Generated Wind Comparison\n2018-06-06T00:00:00', fontsize=16, fontweight='bold')

# U-wind 对比
ax1 = axes[0, 0]
im1 = ax1.contourf(era5_u_wind.longitude, era5_u_wind.latitude, era5_u_wind, 
                   levels=20, cmap='RdBu_r')
ax1.set_title('ERA5 10m U-wind (m/s)')
ax1.set_xlabel('Longitude')
ax1.set_ylabel('Latitude')
plt.colorbar(im1, ax=ax1, shrink=0.8)

ax2 = axes[0, 1]
im2 = ax2.contourf(hrrr_data.lon, hrrr_data.lat, hrrr_u_wind, 
                   levels=20, cmap='RdBu_r')
ax2.set_title('HRRR Generated U-wind (m/s)')
ax2.set_xlabel('Longitude')
ax2.set_ylabel('Latitude')
plt.colorbar(im2, ax=ax2, shrink=0.8)

# V-wind 对比
ax3 = axes[1, 0]
im3 = ax3.contourf(era5_v_wind.longitude, era5_v_wind.latitude, era5_v_wind, 
                   levels=20, cmap='RdBu_r')
ax3.set_title('ERA5 10m V-wind (m/s)')
ax3.set_xlabel('Longitude')
ax3.set_ylabel('Latitude')
plt.colorbar(im3, ax=ax3, shrink=0.8)

ax4 = axes[1, 1]
im4 = ax4.contourf(hrrr_data.lon, hrrr_data.lat, hrrr_v_wind, 
                   levels=20, cmap='RdBu_r')
ax4.set_title('HRRR Generated V-wind (m/s)')
ax4.set_xlabel('Longitude')
ax4.set_ylabel('Latitude')
plt.colorbar(im4, ax=ax4, shrink=0.8)

plt.tight_layout()
plt.show()

# 风速对比图
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Wind Speed Comparison', fontsize=16, fontweight='bold')

ax1 = axes[0]
im1 = ax1.contourf(era5_u_wind.longitude, era5_u_wind.latitude, era5_wind_speed, 
                   levels=20, cmap='viridis')
ax1.set_title('ERA5 Wind Speed (m/s)')
ax1.set_xlabel('Longitude')
ax1.set_ylabel('Latitude')
plt.colorbar(im1, ax=ax1, shrink=0.8)

ax2 = axes[1]
im2 = ax2.contourf(hrrr_data.lon, hrrr_data.lat, hrrr_wind_speed, 
                   levels=20, cmap='viridis')
ax2.set_title('HRRR Generated Wind Speed (m/s)')
ax2.set_xlabel('Longitude')
ax2.set_ylabel('Latitude')
plt.colorbar(im2, ax=ax2, shrink=0.8)

plt.tight_layout()
plt.show()

# 关闭数据集
era5_data.close()
hrrr_data.close()

print("\n=== Analysis Complete ===")
print("Note: Differences are expected due to:")
print("1. Different spatial resolutions (ERA5: 41x49, HRRR: 64x64)")
print("2. Different data sources (ERA5: reanalysis, HRRR: numerical model)")
print("3. CorrDiff adds learned patterns and details")
print("4. Different temporal characteristics")

