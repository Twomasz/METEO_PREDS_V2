# Format: [North, West, South, East]
# Standard ERA5 data is distributed on a 0.25° x 0.25° atmospheric grid.
# buffer box (from Denmark to Hungary, from Germany to Belarus)
# contains roughly 36 * 84 = 3,024 grid points.

# Project Scope — 4 years: 2 train + 1 val + 1 test
YEARS = ['2019', '2020', '2021', '2022']

DATA_SPLITS = {
    'train': [2019, 2020],
    'val': [2021],
    'test': [2022],
}

# Extended Poland Bounding Box [North, West, South, East]
# ~36×84 grid points — larger than tight Poland box (~24×40); uses more RAM per year.
BOUNDING_BOX = [56, 5, 47, 26]

# Optional tighter box for download only. None = use BOUNDING_BOX.
# Poland-focused box covering Kraków, Wrocław, Poznań, Warszawa, Trójmiasto.
DOWNLOAD_BOUNDING_BOX = [55, 14, 49, 24]

# ==========================================
# Target cities — model outputs at nearest ERA5 grid points
# ==========================================
TARGET_CITIES = {
    'krakow': {'name': 'Kraków', 'lat': 50.06, 'lon': 19.94},
    'wroclaw': {'name': 'Wrocław', 'lat': 51.11, 'lon': 17.04},
    'poznan': {'name': 'Poznań', 'lat': 52.41, 'lon': 16.93},
    'warszawa': {'name': 'Warszawa', 'lat': 52.23, 'lon': 21.01},
    'gdynia': {'name': 'Gdynia', 'lat': 54.52, 'lon': 18.53},
}

# Use city points for y (outputs); X still uses full regional grid unless changed.
USE_CITY_OUTPUTS = True

DATA_DIR = '/content/drive/MyDrive/masters/data/gcp'

# ERA5 long name → xarray short name
VAR_ALIASES = {
    '2m_temperature': 't2m',
    'mean_sea_level_pressure': 'msl',
    '10m_u_component_of_wind': 'u10',
    '10m_v_component_of_wind': 'v10',
    'total_precipitation': 'tp',
}

# Output targets (+1 h forecast per graph node)
BASE_TARGET_VARS = ['t2m', 'msl', 'u10', 'v10']
INCLUDE_TP_TARGET = False  # set True to add tp as 5th output
TARGET_VARS = BASE_TARGET_VARS + (['tp'] if INCLUDE_TP_TARGET else [])

FORECAST_HORIZON_HOURS = 1
TARGET_SUFFIX = '_next'

META_COLS = ['time', 'latitude', 'longitude', 'year']

# Local Zarr cache (v2 includes total_precipitation)
ZARR_STORE_NAME = 'era5_regional_subset_v2.zarr'

# ==========================================
# 1. SURFACE PARAMETERS (reanalysis-era5-single-levels)
# ==========================================
SURFACE_PARAMS = [
    '2m_temperature',
    '10m_u_component_of_wind',
    '10m_v_component_of_wind',
    'mean_sea_level_pressure',
    'total_precipitation',
]

# ==========================================
# 2. PRESSURE PARAMETERS (reanalysis-era5-pressure-levels)
# ==========================================
PRESSURE_PARAMS = [
    'temperature',
    'u_component_of_wind',
    'v_component_of_wind',
    'geopotential',
    'specific_humidity',
    'vertical_velocity',
]

# ==========================================
# 3. PRESSURE LEVELS (The 4th Dimension: Height)
# ==========================================
# Full ERA5 stack (13 levels) — reference only
_PRESSURE_LEVELS_FULL = [
    '50', '100', '150', '200', '250', '300', '400', '500', '600', '700', '850', '925', '1000',
]
# Every second level → 7 layers (50, 150, 250, 300, 500, 700, 925 hPa)
PRESSURE_LEVELS = _PRESSURE_LEVELS_FULL[::2]

# 5 surface + (6 * 7) pressure = 47 features per geographic point at time t
INPUT_FEATURE_SHAPE = len(SURFACE_PARAMS) + (len(PRESSURE_PARAMS) * len(PRESSURE_LEVELS))

# ==========================================
# 4. PIPELINE CORE — 4 surface variables (spatio-temporal adapters)
# ==========================================

# WeatherBench2 V2 — fast metadata open (~3–15s). Partial 2023 only (through ~Jan 10).
GCP_ZARR_URL = 'gs://weatherbench2/datasets/era5/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr'
# Full 2023 test year → switch back to ARCO-ERA5 V3 (slower open, complete coverage):
# GCP_ZARR_URL = 'gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'

# Optional A/B test: WeatherBench2 Zarr-V2 with consolidated metadata (~3s open).
# To test, set: GCP_ZARR_URL = WEATHERBENCH2_ZARR_URL
WEATHERBENCH2_ZARR_URL = (
    'gs://weatherbench2/datasets/era5/1959-2022-full_37-1h-0p25deg-chunk-1.zarr'
)
# Newer WB2 hourly store (through 2023): 1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr

# gcsfs options — critical for ARCO-ERA5 V3 to avoid OOM from listings_cache
GCS_STORAGE_OPTIONS = {
    'token': 'anon',
    'skip_instance_cache': True,
    'use_listings_cache': False,
}

CORE_ERA5_LONG_NAMES = [
    '2m_temperature',
    'mean_sea_level_pressure',
    '10m_u_component_of_wind',
    '10m_v_component_of_wind',
]

CORE_VARS = ['t2m', 'msl', 'u10', 'v10']
CORE_ZARR_STORE_NAME = 'era5_core_4var.zarr'
SCALER_FILE_NAME = 'era5_core_scalers.json'

TRAIN_YEARS = DATA_SPLITS['train']
VAL_YEARS = DATA_SPLITS['val']
TEST_YEARS = DATA_SPLITS['test']

# ==========================================
# 5. MEMORY / COLAB TUNING
# ==========================================
# Colab free tier (~12 GB RAM)
ZARR_TIME_CHUNK = 168
DOWNLOAD_TEMPORAL_STRIDE = 3    # subsample at download (co 3h)
# Limit parallel GCS HTTP requests during download (Dask thread pool)
DOWNLOAD_DASK_SCHEDULER = 'threads'   # 'single-threaded' = safest, slowest
DOWNLOAD_DASK_NUM_WORKERS = 2
DOWNLOAD_LOG_TO_FILE = True           # also write DATA_DIR/download.log
ADAPTER_LOAD_CHUNK = 336
PIPELINE_DTYPE = 'float32'
TEMPORAL_STRIDE = DOWNLOAD_TEMPORAL_STRIDE


def target_column(var: str) -> str:
    return f'{var}{TARGET_SUFFIX}'


ALL_TARGET_COLS = [target_column(v) for v in TARGET_VARS]
