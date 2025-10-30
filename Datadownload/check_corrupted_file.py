from pathlib import Path
import xarray as xr

corrupted_file = Path(r"D:\Himawari\2021\20210805_0000\NC_H08_20210805_0000_R21_FLDK.02401_02401.nc")

print("Checking corrupted file:")
print(f"File path: {corrupted_file}")
print(f"File exists: {corrupted_file.exists()}")
print(f"File size: {corrupted_file.stat().st_size / (1024**2):.2f} MB" if corrupted_file.exists() else "N/A")

if corrupted_file.exists():
    print("\nTrying to read file info...")
    try:
        ds = xr.open_dataset(corrupted_file)
        print(f"Successfully opened! Variables: {list(ds.data_vars.keys())}")
        ds.close()
    except Exception as e:
        print(f"Error reading file: {e}")
        
        # Check if there are other files in the same directory
        parent_dir = corrupted_file.parent
        print(f"\nOther files in {parent_dir}:")
        for f in parent_dir.glob("*.nc"):
            size_mb = f.stat().st_size / (1024**2)
            status = "OK" if f != corrupted_file else "CORRUPTED"
            print(f"  {f.name}: {size_mb:.2f} MB [{status}]")

