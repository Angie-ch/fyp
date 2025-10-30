import os
from pathlib import Path
import xarray as xr

himawari_dir = Path(r"D:\Himawari\2019")

print("="*80)
print("Detailed Check for 2019 Himawari Data - Problem Files")
print("="*80)

# List of problem files from previous check
problem_files = [
    "20190223_1800/NC_H08_20190223_1800_R21_FLDK.02401_02401.nc",
    "20190225_1800/NC_H08_20190225_1800_R21_FLDK.02401_02401.nc",
    "20190802_1200/NC_H08_20190802_1200_R21_FLDK.02401_02401.nc",
    "20190812_1200/NC_H08_20190812_1200_R21_FLDK.02401_02401.nc",
    "20190902_1800/NC_H08_20190902_1800_R21_FLDK.02401_02401.nc",
    "20190903_1800/NC_H08_20190903_1800_R21_FLDK.02401_02401.nc",
    "20191108_0000/NC_H08_20191108_0000_R21_FLDK.02401_02401.nc",
    "20191108_1200/NC_H08_20191108_1200_R21_FLDK.02401_02401.nc",
]

print("\nChecking each problem file:")
print("="*80)

for file_path in problem_files:
    full_path = himawari_dir / file_path
    folder = file_path.split('/')[0]
    
    if full_path.exists():
        size = full_path.stat().st_size
        size_mb = size / (1024**2)
        
        print(f"\n[{folder}]")
        print(f"  File: {os.path.basename(file_path)}")
        print(f"  Size: {size_mb:.2f} MB ({size} bytes)")
        print(f"  Status: ", end="")
        
        if size == 0:
            print("EMPTY (0 bytes)")
        else:
            try:
                ds = xr.open_dataset(full_path)
                print("VALID (can be opened)")
                print(f"  Variables: {list(ds.data_vars.keys())[:3]}...")
                ds.close()
            except Exception as e:
                print(f"CORRUPTED - {type(e).__name__}")
                # Check other files in same directory
                parent_dir = full_path.parent
                other_files = [f for f in parent_dir.glob("*.nc") if f != full_path]
                if other_files:
                    print(f"  Note: {len(other_files)} other .nc files exist in same directory")
    else:
        print(f"[{folder}] - FILE NOT FOUND")

print("\n" + "="*80)
print("Summary Statistics:")
print("="*80)

# Count all files by date
all_dates = {}
for folder in himawari_dir.iterdir():
    if folder.is_dir():
        nc_files = list(folder.glob("*.nc"))
        all_dates[folder.name] = len(nc_files)

print(f"\nTotal date folders: {len(all_dates)}")
print(f"Average files per date: {sum(all_dates.values()) / len(all_dates):.1f}")

# Count files with problems
empty_dates = 0
for date, count in all_dates.items():
    # Check if any file in this date folder is 0 bytes
    for nc_file in (himawari_dir / date).glob("*.nc"):
        if nc_file.stat().st_size == 0:
            empty_dates += 1
            break

print(f"Dates with empty files: {empty_dates}")

