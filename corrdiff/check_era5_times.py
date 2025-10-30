import xarray as xr

# 加载ERA5数据
ds = xr.open_dataset('D:/ERA5_2018_merged/era5_merged_20180606.nc')

print('ERA5 data info:')
print(f'Time dimension: {ds.sizes}')
print(f'Time values: {ds.valid_time.values}')

print('\nU10m at different times:')
for i in range(min(3, len(ds.valid_time))):
    u_wind = ds.u10m.isel(valid_time=i)
    print(f'  Time {i}: {u_wind.min().values:.3f} to {u_wind.max().values:.3f} m/s')

print('\nV10m at different times:')
for i in range(min(3, len(ds.valid_time))):
    v_wind = ds.v10m.isel(valid_time=i)
    print(f'  Time {i}: {v_wind.min().values:.3f} to {v_wind.max().values:.3f} m/s')

ds.close()

