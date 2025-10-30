import xarray as xr
import matplotlib.pyplot as plt
import numpy as np

print("=== DEBUGGING DATA COMPARISON ===")

# 加载 ERA5 数据
print("Loading ERA5 data...")
era5_data = xr.open_dataset('D:/ERA5_2018_merged/era5_merged_20180606.nc')

# 选择 2018-06-06T00:00:00 时刻的 10m U 风分量数据
era5_u_wind = era5_data['u10m'].isel(valid_time=0)

print(f"ERA5 U-wind shape: {era5_u_wind.shape}")
print(f"ERA5 U-wind range: {era5_u_wind.min().values:.3f} to {era5_u_wind.max().values:.3f} m/s")

# 加载 HRRR 生成的数据
print("\nLoading HRRR data...")
hrrr_data = xr.open_dataset('generated_hrrr_output_fixed_v2.nc')

# 获取实际时间
actual_time = hrrr_data.time.values[0]
time_str = str(actual_time)[:19]
print(f"HRRR time: {time_str}")

# 检查所有可用的变量
print(f"\nHRRR available variables: {list(hrrr_data.data_vars.keys())}")

# 选择第一个时间步和第一个集合成员的HRRR U风分量
hrrr_u_wind = hrrr_data['prediction_10u'].isel(time=0, ensemble=0)
print(f"HRRR prediction U-wind shape: {hrrr_u_wind.shape}")
print(f"HRRR prediction U-wind range: {hrrr_u_wind.min().values:.3f} to {hrrr_u_wind.max().values:.3f}")

# 检查truth数据
hrrr_truth_u = hrrr_data['truth_10u'].isel(time=0)
print(f"HRRR truth U-wind range: {hrrr_truth_u.min().values:.3f} to {hrrr_truth_u.max().values:.3f}")

# 检查input数据
hrrr_input_u = hrrr_data['input_u10m'].isel(time=0)
print(f"HRRR input U-wind range: {hrrr_input_u.min().values:.3f} to {hrrr_input_u.max().values:.3f}")

# 检查空间范围
print(f"\nERA5 spatial range:")
print(f"  Lat: {era5_u_wind.latitude.min().values:.3f} to {era5_u_wind.latitude.max().values:.3f}")
print(f"  Lon: {era5_u_wind.longitude.min().values:.3f} to {era5_u_wind.longitude.max().values:.3f}")

print(f"\nHRRR spatial range:")
print(f"  Lat: {hrrr_data.lat.min().values:.3f} to {hrrr_data.lat.max().values:.3f}")
print(f"  Lon: {hrrr_data.lon.min().values:.3f} to {hrrr_data.lon.max().values:.3f}")

# 检查网格大小
print(f"\nERA5 grid size: {era5_u_wind.latitude.size} x {era5_u_wind.longitude.size}")
print(f"HRRR grid size: {hrrr_data.sizes['y']} x {hrrr_data.sizes['x']}")

# 关闭数据集
era5_data.close()
hrrr_data.close()

print("\n=== DEBUG COMPLETE ===")


