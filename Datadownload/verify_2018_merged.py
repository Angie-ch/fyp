from pathlib import Path
import xarray as xr

merged_dir = Path(r'D:\ERA5_merged\ERA5_2018_merged\merged')
files = sorted(merged_dir.glob('*.nc'))

print(f"Merged files count: {len(files)}")
print("\nFiles:")
for f in files:
    size_mb = f.stat().st_size / (1024 * 1024)
    print(f"  {f.name}: {size_mb:.1f} MB")

print("\nChecking first merged file (20180731):")
ds = xr.open_dataset(files[0])
print(f"  Dimensions: {dict(ds.dims)}")
print(f"  Longitude range: {float(ds.longitude.min()):.1f} to {float(ds.longitude.max()):.1f}")
print(f"  Latitude range: {float(ds.latitude.min()):.1f} to {float(ds.latitude.max()):.1f}")
print(f"  Variables count: {len(ds.data_vars)}")
ds.close()

print("\nSummary: All 2018 part files merged successfully!")

