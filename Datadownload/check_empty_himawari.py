import os
from pathlib import Path
import xarray as xr
from tqdm import tqdm

himawari_dir = Path(r"D:\Himawari\2018")

print("="*80)
print("Checking Empty Himawari-8 Files in 2018")
print("="*80)
print(f"Directory: {himawari_dir}")
print("="*80 + "\n")

# Find all .nc files recursively
nc_files = sorted(himawari_dir.rglob("*.nc"))

if not nc_files:
    print("No .nc files found in the directory!")
    exit()

print(f"Total .nc files found: {len(nc_files)}\n")

empty_files = []
corrupted_files = []
valid_files = []
zero_size_files = []

for nc_file in tqdm(nc_files, desc="Checking files", unit="file"):
    # Check file size first (fastest check)
    file_size = nc_file.stat().st_size
    
    if file_size == 0:
        zero_size_files.append(nc_file)
        continue
    
    # Try to open the file
    try:
        ds = xr.open_dataset(nc_file)
        
        # Check if dataset has any data
        if len(ds.variables) == 0 or len(ds.dims) == 0:
            empty_files.append(nc_file)
        else:
            valid_files.append(nc_file)
        
        ds.close()
    
    except Exception as e:
        corrupted_files.append((nc_file, str(e)))

# Print results
print("\n" + "="*80)
print("RESULTS")
print("="*80)

print(f"\nValid files: {len(valid_files)}")
print(f"Empty files (0 bytes): {len(zero_size_files)}")
print(f"Empty datasets: {len(empty_files)}")
print(f"Corrupted files: {len(corrupted_files)}")

# Print details
if zero_size_files:
    print("\n" + "="*80)
    print("FILES WITH ZERO SIZE:")
    print("="*80)
    for f in zero_size_files:
        print(f"  {f.relative_to(himawari_dir)}")

if empty_files:
    print("\n" + "="*80)
    print("EMPTY DATASETS (no variables or dimensions):")
    print("="*80)
    for f in empty_files:
        print(f"  {f.relative_to(himawari_dir)}")

if corrupted_files:
    print("\n" + "="*80)
    print("CORRUPTED FILES:")
    print("="*80)
    for f, error in corrupted_files[:10]:  # Show first 10
        print(f"  {f.relative_to(himawari_dir)}: {error}")

print("\n" + "="*80)
print("Summary:")
print(f"  Total files: {len(nc_files)}")
print(f"  Valid: {len(valid_files)}")
print(f"  Empty: {len(zero_size_files) + len(empty_files)}")
print(f"  Corrupted: {len(corrupted_files)}")
print("="*80)

