"""Konfiguracja projektu: dane, środowisko, profile i warianty eksperymentów.

Wszystkie długości (historia, opóźnienia, horyzonty) są zapisane w GODZINACH.
Na kroki przelicza je `hours_to_steps()`, dlatego przejście z okien 3h na 1h to zmiana
jednego parametru: `STEP_HOURS` (albo `--step-hours 1`, albo `MASTERS_STEP_HOURS=1`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ==========================================
# 1. KROK CZASOWY I HORYZONTY
# ==========================================
STEP_HOURS = int(os.environ.get('MASTERS_STEP_HOURS', '3'))

# Horyzonty raportowane w metrykach. Muszą być wielokrotnością kroku.
HORIZONS_HOURS = (3, 6, 12, 24)
# Checkpoint wybieramy po średniej z tych horyzontów, identycznie dla LSTM i każdego GNN.
SELECTION_HORIZONS_HOURS = (3, 6)
# Historia dostępna dla każdego modelu. Każdy start prognozy musi mieć ją w całości.
HISTORY_HOURS = 24
# Opóźnienia różnic X_t - X_{t-lag} dla miast w XGBoost. 12/18/21 to "wczoraj o tej samej
# porze" dla horyzontów +12/+6/+3h.
XGB_LAG_HOURS = (3, 6, 12, 18, 21, 24)


def hours_to_steps(hours: int, step_hours: int = STEP_HOURS) -> int:
    """Przelicza godziny na kroki; błąd, gdy nie dzielą się bez reszty."""
    if step_hours <= 0:
        raise ValueError(f'step_hours musi być dodatnie, jest {step_hours}.')
    if hours % step_hours:
        raise ValueError(f'{hours}h nie jest wielokrotnością kroku {step_hours}h.')
    return hours // step_hours


# ==========================================
# 2. ZMIENNE, OBSZAR, MIASTA
# ==========================================
CORE_VARS = ('t2m', 'msl', 'u10', 'v10')
STATIC_VARS = ('lsm', 'orography')  # maska ląd-morze [0-1], wysokość terenu [m]

ERA5_LONG_NAMES = {
    't2m': '2m_temperature',
    'msl': 'mean_sea_level_pressure',
    'u10': '10m_u_component_of_wind',
    'v10': '10m_v_component_of_wind',
}
ERA5_STATIC_LONG_NAMES = {
    'lsm': 'land_sea_mask',
    'orography': 'geopotential_at_surface',  # dzielone przez g przy pobieraniu
}

# Jednostki w raportach: (nazwa, mnożnik względem ERA5). RMSE w K i w °C jest identyczne.
REPORT_UNITS = {
    't2m': ('K', 1.0),
    'msl': ('hPa', 0.01),
    'u10': ('m/s', 1.0),
    'v10': ('m/s', 1.0),
}

# [North, West, South, East], siatka 0.25° -> 37 x 85 = 3145 węzłów
BOUNDING_BOX = (56, 5, 47, 26)

TARGET_CITIES = {
    'krakow': {'name': 'Kraków', 'lat': 50.06, 'lon': 19.94},
    'wroclaw': {'name': 'Wrocław', 'lat': 51.11, 'lon': 17.04},
    'poznan': {'name': 'Poznań', 'lat': 52.41, 'lon': 16.93},
    'warszawa': {'name': 'Warszawa', 'lat': 52.23, 'lon': 21.01},
    'gdynia': {'name': 'Gdynia', 'lat': 54.52, 'lon': 18.53},
}


# ==========================================
# 3. ZBIORY DANYCH
# ==========================================
@dataclass(frozen=True)
class DatasetSpec:
    """Zakres czasu na dysku i podział na splity (lata są rozłączne)."""

    name: str
    periods: tuple[tuple[str, str], ...]  # daty [start, koniec] włącznie
    splits: dict[str, tuple[int, ...]]

    def store_name(self, step_hours: int) -> str:
        return f'era5_{self.name}_{step_hours}h.zarr'

    def tar_name(self, step_hours: int) -> str:
        return f'era5_{self.name}_{step_hours}h.tar'

    def scaler_name(self, step_hours: int) -> str:
        return f'era5_{self.name}_{step_hours}h_scalers.json'


DATASETS = {
    'core_4var': DatasetSpec(
        name='core_4var',
        periods=(('2018-01-01', '2022-12-31'),),
        splits={'train': (2018, 2019, 2020), 'val': (2021,), 'test': (2022,)},
    ),
    # Mikro-wycinek do profilu smoke: te same zmienne i pełna siatka.
    'sample': DatasetSpec(
        name='sample',
        periods=(
            ('2020-06-01', '2020-06-10'),
            ('2021-06-01', '2021-06-10'),
            ('2022-06-01', '2022-06-10'),
        ),
        splits={'train': (2020,), 'val': (2021,), 'test': (2022,)},
    ),
}

# WeatherBench2: jeden obiekt = cały glob, jedna godzina, jedna zmienna (~2.8 MB).
GCP_ZARR_URL = (
    'gs://weatherbench2/datasets/era5/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr'
)
GCS_STORAGE_OPTIONS = {
    'token': 'anon',
    'skip_instance_cache': True,
    'use_listings_cache': False,
}
DOWNLOAD_CONCURRENCY = 32


# ==========================================
# 4. ŚRODOWISKO (local / colab)
# ==========================================
@dataclass(frozen=True)
class Environment:
    mode: str
    data_dir: Path      # skąd czyta trening (szybki dysk)
    storage_dir: Path   # trwały magazyn danych (.tar, scalery, części miesięczne)
    results_dir: Path   # checkpointy i metryki
    default_dataset: str


def resolve_environment(mode: str | None = None) -> Environment:
    """`auto` wykrywa Colab po katalogu /content; można wymusić przez MASTERS_ENV."""
    mode = mode or os.environ.get('MASTERS_ENV', 'auto')
    if mode == 'auto':
        mode = 'colab' if os.path.isdir('/content') else 'local'
    if mode == 'local':
        data = ROOT / 'data_local'
        return Environment('local', data, data, ROOT / 'results_local', 'sample')
    if mode == 'colab':
        drive = Path(os.environ.get('MASTERS_DRIVE_DIR', '/content/drive/MyDrive/masters'))
        return Environment(
            'colab', Path('/content/local_data'), drive / 'data' / 'gcp',
            drive / 'results', 'core_4var',
        )
    raise ValueError(f'Nieznane środowisko: {mode!r} (auto | local | colab).')


# ==========================================
# 5. PROFILE SKALI
# ==========================================
@dataclass(frozen=True)
class Profile:
    name: str
    epochs: int
    patience: int
    seeds: tuple[int, ...]
    num_boost_round: int
    eval_split: str
    # Podzbiór lat treningowych; None = wszystkie lata ze splitu train.
    train_years: tuple[int, ...] | None = None
    # Limit startów na split (równomiernie po czasie); None = wszystkie.
    max_samples: int | None = None
    # Limit startów na epokę dla LSTM i GNN (losowany co epokę); None = wszystkie.
    samples_per_epoch: int | None = None
    # Walidacja po epoce liczona na co n-tym starcie. 5 jest względnie pierwsze z 8 i 24,
    # więc podzbiór zawiera wszystkie pory doby przy kroku 3h i 1h.
    val_every: int = 5


PROFILES = {
    'smoke': Profile(
        name='smoke', epochs=2, patience=2, seeds=(42,), num_boost_round=10,
        eval_split='test', max_samples=48, val_every=1,
    ),
    # Dobór hiperparametrów: ocena WYŁĄCZNIE na 2021, rok 2022 pozostaje nietknięty.
    'dev': Profile(
        name='dev', epochs=25, patience=8, seeds=(42,), num_boost_round=300,
        eval_split='val', train_years=(2019, 2020), samples_per_epoch=2048,
    ),
    'thesis': Profile(
        name='thesis', epochs=60, patience=12, seeds=(42, 123, 456), num_boost_round=500,
        eval_split='test', samples_per_epoch=3072,
    ),
}


# ==========================================
# 6. MODELE
# ==========================================
# Wartości GNN wybrane w profilu dev na roku 2021, uzasadnienie: docs/metodologia_i_wyniki.md.
@dataclass(frozen=True)
class GNNConfig:
    graph_mode: str = 'multiscale'  # '8' | 'radius' | 'multiscale' | 'none'
    radius_km: float = 60.0        # tylko dla 'radius'
    long_stride: int = 4           # tylko dla 'multiscale'
    hidden: int = 64
    layers: int = 5
    rollout_steps: int = 1         # liczba kroków K w funkcji straty
    lam: float = 0.0               # waga każdego kroku po pierwszym
    lam_warmup_epochs: int = 0     # przez tyle epok lambda = 0
    batch_size: int = 16
    lr: float = 2e-3
    weight_decay: float = 1e-4


@dataclass(frozen=True)
class LSTMConfig:
    hidden: int = 128
    layers: int = 2
    random_nodes: int = 27         # losowe węzły siatki dokładane do 5 miast
    batch_size: int = 64           # liczba startów; próbek = batch_size * (5 + random_nodes)
    lr: float = 1e-3
    weight_decay: float = 1e-4


@dataclass(frozen=True)
class XGBConfig:
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.5
    early_stopping_rounds: int = 20


GNN_BASE = GNNConfig()
GNN_VARIANTS = {
    '1step': GNN_BASE,
    'rollout_lam0.5': replace(GNN_BASE, rollout_steps=2, lam=0.5),
    'rollout_lam1.0': replace(GNN_BASE, rollout_steps=2, lam=1.0),
    'rollout_lam1.0_curr': replace(GNN_BASE, rollout_steps=2, lam=1.0, lam_warmup_epochs=5),
    'graph_8': replace(GNN_BASE, graph_mode='8'),
    'graph_none': replace(GNN_BASE, graph_mode='none'),
    'graph_radius': replace(GNN_BASE, graph_mode='radius'),
    'graph_multiscale': replace(GNN_BASE, graph_mode='multiscale'),
}

# Zestawy biegów: `model` albo `gnn:wariant`.
SUITES = {
    # Rollout bez rozgrzewki: przy 2 epokach wariant `_curr` nigdy nie włączyłby drugiego kroku.
    'smoke': ('persistence', 'xgboost', 'lstm', 'gnn:1step', 'gnn:rollout_lam1.0',
              'gnn:graph_8', 'gnn:graph_none'),
    # Komplet biegów do pracy, od najważniejszych. Niżej te same biegi podzielone na części.
    'thesis': ('persistence', 'xgboost', 'lstm', 'gnn:1step', 'gnn:rollout_lam1.0_curr',
               'gnn:graph_8', 'gnn:graph_none'),
    'benchmark': ('persistence', 'xgboost', 'lstm', 'gnn:1step'),
    'hypothesis': ('persistence', 'gnn:1step', 'gnn:rollout_lam1.0_curr'),
    # Graf bazowy (multiscale) to po prostu 'gnn:1step', więc go nie powtarzamy.
    'ablation': ('gnn:1step', 'gnn:graph_8', 'gnn:graph_none'),
}

# ==========================================
# 7. REZERWA: poziomy ciśnienia (NIEUŻYWANE, model ma tylko zmienne powierzchniowe)
# ==========================================
RESERVED_PRESSURE_PARAMS = (
    'temperature', 'u_component_of_wind', 'v_component_of_wind',
    'geopotential', 'specific_humidity', 'vertical_velocity',
)
RESERVED_PRESSURE_LEVELS = (50, 150, 250, 300, 500, 700, 925)
