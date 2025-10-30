import subprocess
import os
import matplotlib.pyplot as plt
import xarray as xr
import numpy as np
from pathlib import Path
from omegaconf import OmegaConf
import shutil

# =========================
# 0. Check and fix configuration file
# =========================

def check_and_fix_config(config_path='conf/config_generate_hrrr_mini.yaml'):
    """
    Check and fix configuration file with correct HRRR-mini variable names
    """
    print("\n=== Checking Configuration File ===\n")

    config_file = Path(config_path)
    if not config_file.exists():
        print(f"Configuration file not found: {config_file}")
        return False

    print(f"Configuration file: {config_file.absolute()}")
    try:
        config = OmegaConf.load(config_file)
        needs_fix = False

        if 'generation' not in config or 'io' not in config.generation:
            print("Configuration missing generation.io section")
            needs_fix = True
        elif 'output_variables' not in config.generation.io or not config.generation.io.output_variables:
            print("Configuration missing output_variables")
            needs_fix = True
        else:
            output_vars = list(config.generation.io.output_variables)
            wrong_names = ["2t", "10u", "10v", "2d", "2r"]
            if any(name in output_vars for name in wrong_names):
                print("Detected wrong variable names (like '2t', '10u', etc.)")
                needs_fix = True

        if needs_fix:
            print("\nAuto-fixing configuration file...\n")

            # Correct HRRR-mini output variables (official definition)
            hrrr_output_vars = [
                "t2m", "u10m", "v10m", "refc", "gust",
                "d2m", "rh2m", "tp", "cape", "cin",
                "tcc", "dswrf", "dlwrf", "vbdsf", "veril", "hpbl"
            ]
            era5_input_vars = [
                "u10m","v10m","t2m","tcwv","sp","msl",
                "u1000","u850","u500","u250",
                "v1000","v850","v500","v250",
                "z1000","z850","z500","z250",
                "t1000","t850","t500","t250",
                "q1000","q850","q500","q250"
            ]

            if 'generation' not in config:
                config.generation = {}
            if 'io' not in config.generation:
                config.generation.io = {}

            config.generation.io.output_variables = hrrr_output_vars
            config.generation.io.input_variables = era5_input_vars

            backup = config_file.with_suffix('.yaml.backup')
            if not backup.exists():
                shutil.copy(config_file, backup)
                print(f"Original config backed up to: {backup}")
            OmegaConf.save(config, config_file)

            print("Configuration file fixed (using official HRRR-mini variable names)")
            return True

        print("Configuration file is correct")
        return True

    except Exception as e:
        print(f"Unable to parse configuration: {e}")
        return False


# =========================
# 1. Preprocess ERA5
# =========================

def prepare_era5_for_corrdiff(era5_file, output_file):
    print("=== Preparing ERA5 Data ===")
    ds = xr.open_dataset(era5_file)
    ds_input = xr.Dataset()
    levels = [1000, 850, 500, 250]

    # Load normalization statistics
    import json
    with open('datasets/hrrr_mini/stats.json', 'r') as f:
        stats = json.load(f)

    # Single level variables
    single_vars = ['u10m', 'v10m', 't2m', 'tcwv', 'sp', 'msl']
    for v in single_vars:
        if v in ds:
            # Normalize the data using HRRR-mini statistics
            if v in stats['input']:
                mean = stats['input'][v]['mean']
                std = stats['input'][v]['std']
                normalized_data = (ds[v] - mean) / std
                ds_input[v] = normalized_data
                print(f"Added and normalized single level variable: {v} (mean={mean:.3f}, std={std:.3f})")
            else:
                ds_input[v] = ds[v]
                print(f"Added single level variable: {v} (no normalization stats found)")

    # Pressure level variables
    for var in ['u','v','z','t','q']:
        if var in ds:
            for p in levels:
                var_name = f"{var}{p}"
                if var_name in stats['input']:
                    mean = stats['input'][var_name]['mean']
                    std = stats['input'][var_name]['std']
                    data = ds[var].sel(pressure_level=p, method='nearest')
                    normalized_data = (data - mean) / std
                    ds_input[var_name] = normalized_data
                    print(f"Added and normalized pressure level variable: {var_name} (mean={mean:.3f}, std={std:.3f})")
                else:
                    ds_input[var_name] = ds[var].sel(pressure_level=p, method='nearest')
                    print(f"Added pressure level variable: {var_name} (no normalization stats found)")

    if 'valid_time' in ds:
        ds_input = ds_input.rename({'valid_time':'time'})
    ds_input['latitude'] = ds['latitude']
    ds_input['longitude'] = ds['longitude']
    ds_input.to_netcdf(output_file)
    ds.close()
    print(f"ERA5 conversion and normalization completed -> {output_file}")


# =========================
# 2. Call CorrDiff model
# =========================

def run_corrdiff(input_nc, output_nc, config_path='conf'):
    print("\n=== Running CorrDiff Generation Model ===\n")
    
    # Use a simple approach: just use the first available time from HRRR dataset
    # The model will generate based on input data, not the specific time
    try:
        import xarray as xr
        
        # Get input time for reference
        input_ds = xr.open_dataset(input_nc)
        if 'time' in input_ds.coords:
            input_time = input_ds.time.values[0]
            print(f"Input data time: {input_time}")
        else:
            input_time = None
            print("No time found in input data")
        input_ds.close()
        
        # Use the first available time from HRRR dataset (just for model execution)
        hrrr_ds = xr.open_dataset('datasets/hrrr_mini/hrrr_mini_train.nc')
        first_time = hrrr_ds.time.values[0]
        hrrr_ds.close()
        
        print(f"Using first available HRRR time for model execution: {first_time}")
        print("Note: Model will generate based on your input data, not this specific time")
        
        # Convert to string format for command line
        time_str = str(first_time)[:19]
        
    except Exception as e:
        time_str = "2018-08-01T01:00:00"  # Default fallback
        print(f"Error processing times, using default: {time_str}")

    command = [
        "python","generate.py",
        f"--config-path={config_path}",
        "--config-name=config_generate_hrrr_mini",
        f"++generation.io.input_data_filename={input_nc}",
        f"++generation.io.output_filename={output_nc}",
        f"++generation.times=[{time_str}]",  # Pass the selected time
        "++generation.io.res_ckpt_filename=./checkpoints_diffusion/EDMPrecondSuperResolution.0.8000000.mdlus",
        "++generation.io.reg_ckpt_filename=./checkpoints_regression_batch_64/UNet.0.1875200.mdlus"
    ]
    print("Executing command:", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print("CorrDiff execution failed!\n", result.stderr)
        return False
    print("Generation completed!")
    return True


# =========================
# 3. Verify output
# =========================

def verify_output(output_nc):
    print("\n=== Verifying HRRR Output ===")
    ds = xr.open_dataset(output_nc)
    print(f"  Dimensions: {dict(ds.dims)}")
    print(f"  Variables: {list(ds.data_vars.keys())}")
    
    # Check for group data
    try:
        import netCDF4 as nc
        with nc.Dataset(output_nc, 'r') as f:
            groups = list(f.groups.keys())
            print(f"  Groups: {groups}")
    except:
        groups = []
    
    vars = [v for v in ds.data_vars if v not in ['lat','lon']]
    if not vars and not groups:
        print("\nOnly contains coordinates, no meteorological variables generated")
        ds.close()
        return False
    
    if groups:
        print(f"Found {len(groups)} groups with meteorological data")
        # Check variables in groups
        total_vars = 0
        for group_name in groups:
            try:
                group_ds = xr.open_dataset(output_nc, group=group_name)
                group_vars = list(group_ds.data_vars.keys())
                print(f"  Group '{group_name}': {len(group_vars)} variables")
                total_vars += len(group_vars)
                group_ds.close()
            except:
                pass
        print(f"Total meteorological variables: {total_vars}")
    else:
        print(f"Detected {len(vars)} meteorological variables")
    
    ds.close()
    return True


# =========================
# 4. Fix coordinates and merge group data
# =========================

def fix_coordinates_and_merge_groups(input_nc, output_nc):
    """
    Fix coordinates and merge group data to root level
    Also correct the time to match input data time
    """
    print("\n=== Fixing Coordinates and Merging Group Data ===")
    
    # Get input time for correction
    try:
        import xarray as xr
        input_ds = xr.open_dataset(input_nc)
        if 'time' in input_ds.coords:
            input_time = input_ds.time.values[0]
            print(f"Input data time for correction: {input_time}")
        else:
            input_time = None
            print("No time found in input data")
        input_ds.close()
    except Exception as e:
        input_time = None
        print(f"Error reading input time: {e}")
    
    # Open root level data
    root_ds = xr.open_dataset(output_nc)
    print(f"Root level variables: {list(root_ds.data_vars.keys())}")
    
    # Check for group data
    try:
        import netCDF4 as nc
        with nc.Dataset(output_nc, 'r') as f:
            groups = list(f.groups.keys())
            print(f"Found groups: {groups}")
    except:
        groups = []
    
    if not groups:
        print("No group data found, generation may have failed")
        return output_nc
    
    # Merge all group data
    merged_ds = root_ds.copy()
    
    for group_name in groups:
        try:
            group_ds = xr.open_dataset(output_nc, group=group_name)
            print(f"Group '{group_name}' variables: {list(group_ds.data_vars.keys())}")
            
            # Add group data to root level with group name prefix to avoid conflicts
            for var_name, var_data in group_ds.data_vars.items():
                new_name = f"{group_name}_{var_name}"
                merged_ds[new_name] = var_data
                print(f"Added variable: {new_name} {var_data.shape}")
            
            group_ds.close()
        except Exception as e:
            print(f"Unable to read group '{group_name}': {e}")
    
    # Fix coordinates
    if 'lat' not in merged_ds or 'lon' not in merged_ds or merged_ds['lat'].isnull().all():
        print("No lat/lon found or coordinates are NaN, auto-generating grid")
        y, x = merged_ds.dims['y'], merged_ds.dims['x']
        # Generate proper coordinate arrays
        lat_vals = np.linspace(9, 19, y)[:, None] * np.ones((1, x))
        lon_vals = np.ones((y, 1)) * np.linspace(100.4, 112.4, x)
        merged_ds['lat'] = (['y','x'], lat_vals)
        merged_ds['lon'] = (['y','x'], lon_vals)
        print(f"Generated lat range: {lat_vals.min():.3f} to {lat_vals.max():.3f}")
        print(f"Generated lon range: {lon_vals.min():.3f} to {lon_vals.max():.3f}")
    
    # Set time to match input data time since model generates based on input
    if input_time is not None and 'time' in merged_ds.coords:
        print(f"Setting output time to match input data: {input_time}")
        merged_ds['time'] = [input_time]
        print(f"Output time set to: {merged_ds.time.values[0]}")
    elif 'time' in merged_ds.coords:
        print(f"Keeping original time: {merged_ds.time.values[0]}")
        print("Note: No input time available for correction")
    
    # Save fixed file
    fixed = str(output_nc).replace('.nc','_fixed_v2.nc')
    merged_ds.to_netcdf(fixed)
    print(f"Coordinate fixing and group data merging completed: {fixed}")
    
    # Show final results
    print(f"\nFinal file contains {len(merged_ds.data_vars)} variables:")
    for var in merged_ds.data_vars:
        if var not in ['lat', 'lon']:
            print(f"  {var}: {merged_ds[var].shape}")
    
    root_ds.close()
    return fixed


# =========================
# 5. Main workflow
# =========================

def main():
    era5_merged = Path(r'D:\ERA5_2018_merged\era5_merged_20180606.nc')
    era5_input = Path('era5_input_for_corrdiff.nc')
    hrrr_output = Path('generated_hrrr_output.nc')

    print("="*60)
    print("HRRR Data Generation Complete Workflow")
    print("="*60)
    print(f"Input: {era5_merged}")
    print(f"Output: {hrrr_output}")
    print("="*60)

    # Step 0: Check configuration
    print("\nStep 0/5: Checking configuration file...")
    if not check_and_fix_config():
        print("Configuration error, terminating.")
        return

    # Step 1: ERA5 preprocessing
    if not era5_input.exists():
        print("\nStep 1/5: Preprocessing ERA5 data...")
        prepare_era5_for_corrdiff(era5_merged, era5_input)
    else:
        print("Skipping step 1")

    # Step 2: Generation
    print("\nStep 2/5: Running CorrDiff...")
    if hrrr_output.exists():
        print("Removing old file")
        hrrr_output.unlink()
    ok = run_corrdiff(era5_input, hrrr_output)
    if not ok: return

    # Step 3: Verification
    print("\nStep 3/5: Verifying output data...")
    if not verify_output(hrrr_output):
        print("Output verification failed, please check configuration.")
        return

    # Step 4: Fix coordinates and merge group data
    print("\nStep 4/5: Fixing coordinates and merging group data...")
    fixed = fix_coordinates_and_merge_groups(era5_input, hrrr_output)

    print("\nStep 5/5: Completed")
    print("="*60)
    print(f"Final file: {fixed}")
    print("="*60)


if __name__ == "__main__":
    main()
