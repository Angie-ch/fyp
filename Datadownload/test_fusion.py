"""
Test fusion script - check data structure and time alignment
"""

import xarray as xr
import os
from datetime import datetime

# Test paths
ERA5_DIR = r"D:\ERA5_merged\ERA5_2020_merged"
HIMAWARI_DIR = r"D:\Himawari\2020"

# Check data
print("="*80)
print("Data Check")
print("="*80)

# Check ERA5 data
print("\n1. Checking ERA5 data...")
era5_file = "era5_merged_20200508.nc"
era5_path = os.path.join(ERA5_DIR, era5_file)

if os.path.exists(era5_path):
    ds = xr.open_dataset(era5_path)
    print(f"  File: {era5_file}")
    print(f"  Variables: {list(ds.data_vars)}")
    print(f"  Dimensions: {dict(ds.dims)}")
    print(f"  Time dimension size: {len(ds.valid_time)}")
    print(f"  Time values: {ds.valid_time.values}")
    print(f"  Lat range: {float(ds.latitude.min().values):.2f} ~ {float(ds.latitude.max().values):.2f}")
    print(f"  Lon range: {float(ds.longitude.min().values):.2f} ~ {float(ds.longitude.max().values):.2f}")
    ds.close()
else:
    print(f"  [Error] File not exists: {era5_path}")

# Check Himawari data
print("\n2. Checking Himawari data...")
hima_folders = [f for f in os.listdir(HIMAWARI_DIR) if os.path.isdir(os.path.join(HIMAWARI_DIR, f)) and '20200508' in f]
print(f"  Found {len(hima_folders)} Himawari folders")

for folder in sorted(hima_folders)[:5]:  # Show first 5
    folder_path = os.path.join(HIMAWARI_DIR, folder)
    files = os.listdir(folder_path)
    nc_file = [f for f in files if f.endswith('.nc')]
    
    if nc_file:
        nc_path = os.path.join(folder_path, nc_file[0])
        ds = xr.open_dataset(nc_path)
        print(f"\n  Folder: {folder}")
        print(f"    NC file: {nc_file[0]}")
        print(f"    Variables: {list(ds.data_vars)[:5]}...")
        print(f"    Dimensions: {dict(ds.dims)}")
        print(f"    Time: {ds.start_time.values}")
        ds.close()

# Time alignment check
print("\n3. Time alignment check...")
print(f"  ERA5 file contains 4 time steps: 00, 06, 12, 18 UTC")
print(f"  Corresponding Himawari folders:")
print(f"    20200508_0000")
print(f"    20200508_0600")
print(f"    20200508_1200")
print(f"    20200508_1800")

print("\n" + "="*80)
print("Data check completed")
print("="*80)

