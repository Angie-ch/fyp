import xarray as xr
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict


def merge_parts_advanced(input_dir, output_dir=None, remove_parts=False):
    """
    Merge ERA5 part files for the same date
    
    Parameters:
    -----------
    input_dir : str or Path
        Directory containing part files
    output_dir : str or Path
        Output directory (if None, creates 'merged' subdirectory)
    remove_parts : bool
        Whether to delete original part files after merging
    """
    input_dir = Path(input_dir)
    
    if output_dir is None:
        output_dir = input_dir / "merged"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all part files
    all_files = sorted(input_dir.glob("*_part*.nc"))
    
    if not all_files:
        print(f"[ERROR] No part files found in {input_dir}")
        return
    
    print(f"Found {len(all_files)} part files\n")
    
    # Group files by date
    files_by_date = defaultdict(list)
    
    for file in all_files:
        parts = file.stem.split('_part')[0].split('_')
        if len(parts) >= 2:
            date_str = parts[-1]
            files_by_date[date_str].append(file)
    
    success_count = 0
    error_count = 0
    
    for date_str, part_files in tqdm(files_by_date.items(), desc="Merging dates", unit="date"):
        if len(part_files) <= 1:
            tqdm.write(f"[SKIP] {date_str}: only 1 part file, no need to merge")
            continue
        
        output_filename = f"era5_merged_{date_str}.nc"
        output_file = output_dir / output_filename
        
        if output_file.exists():
            tqdm.write(f"[SKIP] Already exists: {output_filename}")
            continue
        
        try:
            # Read all part files
            datasets = [xr.open_dataset(f) for f in sorted(part_files)]
            
            # Check longitude/latitude ranges
            lons = [ds.longitude.values for ds in datasets]
            lats = [ds.latitude.values for ds in datasets]
            
            # Merge spatial splits
            if len(datasets) == 2:
                # Check longitude range
                lon1_min, lon1_max = float(lons[0].min()), float(lons[0].max())
                lon2_min, lon2_max = float(lons[1].min()), float(lons[1].max())
                
                tqdm.write(f"[INFO] {date_str}: Part1 lon=[{lon1_min:.1f}, {lon1_max:.1f}], Part2 lon=[{lon2_min:.1f}, {lon2_max:.1f}]")
                
                # Check if crossing 180 meridian
                if (lon1_max > 150 and lon2_min < -150) or (lon2_max > 150 and lon1_min < -150):
                    # Crossing 180 meridian: normalize to [0, 360] then merge
                    datasets[0] = datasets[0].assign_coords(longitude=(datasets[0].longitude + 360) % 360)
                    datasets[1] = datasets[1].assign_coords(longitude=(datasets[1].longitude + 360) % 360)
                    
                    merged = xr.concat(datasets, dim='longitude')
                    
                    # Convert back to [-180, 180]
                    merged = merged.assign_coords(longitude=((merged.longitude + 180) % 360) - 180)
                    
                else:
                    # Regular case: concatenate along longitude
                    # Check for overlap
                    overlap = min(lon1_max, lon2_max) - max(lon1_min, lon2_min)
                    
                    if overlap > 0:
                        tqdm.write(f"[WARN] Detected longitude overlap {overlap:.1f} degrees, will remove duplicates")
                        # Sort by longitude
                        datasets[0] = datasets[0].sortby('longitude')
                        datasets[1] = datasets[1].sortby('longitude')
                    
                    merged = xr.concat(datasets, dim='longitude')
                    # Remove duplicate longitudes
                    merged = merged.drop_duplicates('longitude')
                
                merged.to_netcdf(output_file, engine='netcdf4')
                merged.close()
            
            # Close all datasets
            for ds in datasets:
                ds.close()
            
            success_count += 1
            tqdm.write(f"[OK] Complete: {date_str} -> {output_filename}")
            
            if remove_parts:
                for f in part_files:
                    f.unlink()
                tqdm.write(f"[DEL] Removed original part files")
        
        except Exception as e:
            error_count += 1
            tqdm.write(f"[ERROR] Failed to merge {date_str}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*60)
    print("Summary:")
    print(f"   Successfully merged: {success_count} dates")
    print(f"   Failed: {error_count} dates")
    print(f"   Output dir: {output_dir.absolute()}")
    print("="*60)


if __name__ == "__main__":
    # Set input directory (directory containing part files)
    INPUT_DIR = r"D:\ERA5_merged\ERA5_2021_merged"
    
    # Set output directory (None = create 'merged' subdirectory)
    OUTPUT_DIR = None
    
    print("="*60)
    print("ERA5 Part Files Merger")
    print("="*60)
    print(f"Input Dir: {Path(INPUT_DIR).absolute()}")
    print(f"Output Dir: {Path(OUTPUT_DIR).absolute() if OUTPUT_DIR else 'Auto-created'}")
    print("="*60 + "\n")
    
    # Execute merge
    merge_parts_advanced(INPUT_DIR, OUTPUT_DIR, remove_parts=False)
    
    print("\nAll merging complete!")
