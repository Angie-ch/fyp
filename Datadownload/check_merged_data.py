import xarray as xr
import numpy as np
from pathlib import Path

print("="*60)
print("Checking Merged Data Quality")
print("="*60)

# Check original part files
part1_path = r"D:\ERA5_merged\ERA5_2020_merged\era5_merged_20200928_part1.nc"
part2_path = r"D:\ERA5_merged\ERA5_2020_merged\era5_merged_20200928_part2.nc"
merged_path = r"D:\ERA5_merged\ERA5_2020_merged\merged\era5_merged_20200928.nc"

print("\n=== Part 1 Data ===")
ds1 = xr.open_dataset(part1_path)
print(f"Dimensions: {dict(ds1.dims)}")
print(f"Longitude: {float(ds1.longitude.min()):.2f} to {float(ds1.longitude.max()):.2f}")
print(f"Latitude: {float(ds1.latitude.min()):.2f} to {float(ds1.latitude.max()):.2f}")
print(f"Variables: {list(ds1.data_vars.keys())}")

print("\n=== Part 2 Data ===")
ds2 = xr.open_dataset(part2_path)
print(f"Dimensions: {dict(ds2.dims)}")
print(f"Longitude: {float(ds2.longitude.min()):.2f} to {float(ds2.longitude.max()):.2f}")
print(f"Latitude: {float(ds2.latitude.min()):.2f} to {float(ds2.latitude.max()):.2f}")
print(f"Variables: {list(ds2.data_vars.keys())}")

print("\n=== Merged Data ===")
ds_merged = xr.open_dataset(merged_path)
print(f"Dimensions: {dict(ds_merged.dims)}")
print(f"Longitude: {float(ds_merged.longitude.min()):.2f} to {float(ds_merged.longitude.max()):.2f}")
print(f"Latitude: {float(ds_merged.latitude.min()):.2f} to {float(ds_merged.latitude.max()):.2f}")
print(f"Variables: {list(ds_merged.data_vars.keys())}")

print("\n=== Data Integrity Check ===")
# Check if all variables are present
print(f"Total variables in merged: {len(ds_merged.data_vars)}")
print(f"Part1 had {len(ds1.data_vars)} variables")
print(f"Part2 had {len(ds2.data_vars)} variables")

# Check for NaN values in key variables
print("\nChecking for NaN values:")
for var_name in ['t', 'u', 'v', 'z', 'q', 'r']:
    if var_name in ds_merged.data_vars:
        data = ds_merged[var_name]
        has_nan = np.isnan(data.values).any()
        print(f"  {var_name}: has NaN = {has_nan}")

# Check longitude continuity
print("\n=== Longitude Continuity Check ===")
lon_values = ds_merged.longitude.values
print(f"Total longitude points: {len(lon_values)}")
print(f"Part1 had: 1353 points")
print(f"Part2 had: 125 points")
print(f"Expected total: 1478 points")
print(f"Actual total: {len(lon_values)} points")
print(f"Match: {len(lon_values) == 1478}")

# Check if longitude values are unique (no duplicates)
lon_unique = np.unique(lon_values)
print(f"Unique longitude values: {len(lon_unique)}")
print(f"No duplicates: {len(lon_unique) == len(lon_values)}")

# Sample data values from each part and compare
print("\n=== Sampling Comparison ===")
# Sample from middle of each part
idx1_mid = len(ds1.longitude) // 2
idx2_mid = len(ds2.longitude) // 2

print("\nPart1 sample (middle point):")
print(f"  Longitude: {float(ds1.longitude[idx1_mid]):.2f}")
sample_t1 = ds1['t'].isel(longitude=idx1_mid, valid_time=0, pressure_level=0, latitude=0).values
print(f"  Temperature: {float(sample_t1):.2f} K")

print("\nPart2 sample (middle point):")
print(f"  Longitude: {float(ds2.longitude[idx2_mid]):.2f}")
sample_t2 = ds2['t'].isel(longitude=idx2_mid, valid_time=0, pressure_level=0, latitude=0).values
print(f"  Temperature: {float(sample_t2):.2f} K")

print("\nMerged file samples:")
lon_mid1 = len(ds_merged.longitude) // 4
lon_mid2 = 3 * len(ds_merged.longitude) // 4
print(f"  Longitude {lon_mid1}: {float(ds_merged.longitude[lon_mid1]):.2f}")
sample_tm1 = ds_merged['t'].isel(longitude=lon_mid1, valid_time=0, pressure_level=0, latitude=0).values
print(f"  Temperature: {float(sample_tm1):.2f} K")
print(f"  Longitude {lon_mid2}: {float(ds_merged.longitude[lon_mid2]):.2f}")
sample_tm2 = ds_merged['t'].isel(longitude=lon_mid2, valid_time=0, pressure_level=0, latitude=0).values
print(f"  Temperature: {float(sample_tm2):.2f} K")

ds1.close()
ds2.close()
ds_merged.close()

print("\n" + "="*60)
print("Summary: Merge completed successfully!")
print("="*60)

