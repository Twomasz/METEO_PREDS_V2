import cdsapi
import os
import concurrent.futures
from config import (
    SURFACE_PARAMS, 
    PRESSURE_PARAMS, 
    PRESSURE_LEVELS, 
    YEARS, 
    BOUNDING_BOX, 
    DATA_DIR
)

def download_file(dataset_name, request_params, filename):
    """Worker function to execute a single download."""
    try:
        filepath = os.path.join(DATA_DIR, filename)
        
        # Skip if file already exists
        if os.path.exists(filepath):
            print(f"✅ SKIP: {filename} already exists.")
            return

        # Initialize client locally inside the thread
        c = cdsapi.Client()
        
        try:
            print(f"⬇️ QUEUED: {filename}")
            c.retrieve(dataset_name, request_params, filepath)
            print(f"🚀 SUCCESS: {filename} downloaded!")
        except Exception as e:
            print(f"❌ ERROR: Failed to download {filename} -> {e}")
    except Exception as e:
        print(f"❌ ERROR: Unexpected issue with {filename} -> {e}")


def download_era5_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    days = [f'{i:02d}' for i in range(1, 32)]
    hours = [f'{i:02d}:00' for i in range(24)]
    
    tasks = []

    # 1. BUILD THE LIST OF ALL TASKS
    for year in YEARS:
        for month in range(1, 13):
            month_str = f'{month:02d}'
            
            # Task: Surface Data
            if SURFACE_PARAMS:
                surf_filename = f'surface_{year}_{month_str}.nc'
                surf_params = {
                    'product_type': 'reanalysis',
                    'format': 'netcdf',
                    'variable': SURFACE_PARAMS,
                    'year': year,
                    'month': month_str,
                    'day': days,
                    'time': hours,
                    'area': BOUNDING_BOX,
                }
                tasks.append(('reanalysis-era5-single-levels', surf_params, surf_filename))

            # Task: Pressure Data (Split by variable)
            if PRESSURE_PARAMS and PRESSURE_LEVELS:
                for var in PRESSURE_PARAMS:
                    pres_filename = f'pressure_{var}_{year}_{month_str}.nc'
                    pres_params = {
                        'product_type': 'reanalysis',
                        'format': 'netcdf',
                        'variable': [var],
                        'pressure_level': PRESSURE_LEVELS,
                        'year': year,
                        'month': month_str,
                        'day': days,
                        'time': hours,
                        'area': BOUNDING_BOX,
                    }
                    tasks.append(('reanalysis-era5-pressure-levels', pres_params, pres_filename))

    print(f"Total files to process: {len(tasks)}")
    print("Starting parallel download pool (Max 3 workers)...")
    print("=" * 50)

    # 2. EXECUTE TASKS USING A THREAD POOL
    # We strictly limit this to 3 workers to respect the CDS API limits.
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        # Map tasks to the worker threads
        futures = [executor.submit(download_file, dataset, params, fname) for dataset, params, fname in tasks]
        
        # Wait for all threads to finish
        concurrent.futures.wait(futures)

    print("=" * 50)
    print("All downloads (in parallel) are completed!")
