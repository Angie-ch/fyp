import xarray as xr

# 1. 加载 ERA5 数据
era5_data = xr.open_dataset('D:\\ERA5_merged\\ERA5_2018_merged\\era5_merged_20180606.nc')

# 2. 打印数据集的维度信息
print("Dataset Dimensions:")
print(era5_data.dims)

# 3. 打印数据集中的所有变量
print("\nDataset Variables:")
print(era5_data.variables)

# 4. 打印具体的维度值（例如经纬度、时间、层级等）
print("\nLatitude Values:")
print(era5_data['latitude'].values)

print("\nLongitude Values:")
print(era5_data['longitude'].values)

print("\nValid Time Values:")
print(era5_data['valid_time'].values)

print("\nPressure Level Values:")
print(era5_data['pressure_level'].values)
