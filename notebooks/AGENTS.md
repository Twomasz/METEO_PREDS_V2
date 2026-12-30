# Konwencje notebooków Colab — instrukcja dla agentów AI

> Jak pisać komórki notebooków (`.ipynb`) w katalogu `notebooks/`.  
> Projekt: `/content/drive/MyDrive/masters` na Google Colab.

---

## 1. Zasada ogólna

- **Logika biznesowa → `src/`** (moduły Pythona, importowalne, testowalne).
- **Notebook → orchestracja** (instalacja pakietów, mount Drive, wywołanie funkcji z `src/`).
- **Konfiguracja → `config.py`** w root repo (importowana przez moduły `src/` jako `from config import ...`).

Każdy notebook składa się z **trzech bloków komórek** w podanej kolejności.

---

## 2. Blok A — instalacja zależności

Pierwsza komórka notebooka. Tylko `!pip install ...`.

Dostosuj pakiety do notebooka, ale zawsze zaczynaj od tego bloku:

```python
!pip install xarray zarr dask gcsfs netcdf4 pyarrow xgboost distributed
```

Opcjonalnie (legacy / porównania):

```python
!pip install cdsapi
```

Opcjonalnie (przyszłe GNN):

```python
!pip install torch torch-geometric
```

---

## 3. Blok B — montowanie Drive i ścieżka projektu

Druga komórka. Montuje Google Drive, włącza autoreload, dodaje root projektu do `sys.path`.

```python
from google.colab import drive
drive.mount('/content/drive')

%load_ext autoreload
%autoreload 2

import sys
sys.path.append('/content/drive/MyDrive/masters')
```

**Uwagi dla agentów:**

- Ścieżka musi wskazywać **root repo** (`masters/`), nie `masters/src/`.
- Dzięki temu działają oba importy:
  - `from config import YEARS, DATA_SPLITS` — config w root
  - `from src.download_gcp import get_era5_data` — moduły w `src/`
- Po mount Drive użytkownik musi zatwierdzić uprawnienia (interakcja w UI Colab).

---

## 4. Blok C — kod wykonawczy

Trzeci i kolejne bloki. Wyłącznie importy z `src` + wywołania funkcji. **Bez duplikowania logiki** — deleguj do modułów.

---

## 5. Szablony notebooków

### 5.1 `01_download.ipynb` — pobieranie danych z GCP

**Blok A:**

```python
!pip install xarray zarr dask gcsfs netcdf4
```

**Blok B:** (standardowy — patrz §3)

**Blok C:**

```python
from src.download_gcp import get_era5_data
from config import YEARS, DATA_SPLITS, DATA_DIR

print(f"Lata: {YEARS} ({len(YEARS)} lat)")
print(f"Split: {DATA_SPLITS}")
print(f"Katalog danych: {DATA_DIR}")

ds = get_era5_data()
print(ds)
```

**Oczekiwany wynik:** plik `era5_regional_subset_v2.zarr` w `DATA_DIR`, 5 lat danych (2019–2023), w tym `tp`.

> Stary cache `era5_regional_subset.zarr` (bez opadów) jest automatycznie invalidowany przy pierwszym uruchomieniu po aktualizacji config.

---

### 5.2 `02_preprocess.ipynb` — Zarr → Parquet

**Blok A:**

```python
!pip install xarray zarr dask pyarrow distributed
```

**Blok B:** (standardowy — patrz §3)

**Blok C:**

```python
from src.preprocess import run_preprocessing
from config import DATA_SPLITS, TARGET_VARS

print(f"Targety: {TARGET_VARS}")
print(f"Split: {DATA_SPLITS}")

run_preprocessing()
```

**Oczekiwany wynik:** `train.parquet`, `val.parquet`, `test.parquet` w `DATA_DIR`.

- Train: 2019–2021 (3 lata)
- Val: 2022 (1 rok)
- Test: 2023 (1 rok)
- Kolumny target: `t2m_next`, `msl_next`, `u10_next`, `v10_next` (suffix z `config.TARGET_SUFFIX`)
- Kolumna `tp` — tylko cecha wejściowa (nie target, dopóki `INCLUDE_TP_TARGET=False`)
- 83 cechy wejściowe: 5 surface + 78 pressure (spłaszczone poziomy)

---

### 5.3 `03_train.ipynb` — trening XGBoost

**Blok A:**

```python
!pip install xgboost dask distributed pyarrow
```

**Blok B:** (standardowy — patrz §3)

**Blok C:**

```python
from src.train import run_training
from config import DATA_DIR, TARGET_VARS

print(f"Targety: {TARGET_VARS}")
print(f"Dane: {DATA_DIR}")

run_training()
```

**Oczekiwany wynik:**

- 4 modele: `xgboost_t2m.json`, `xgboost_msl.json`, `xgboost_u10.json`, `xgboost_v10.json`
- Metryki test (2023) + persistence baseline: `metrics.json`

---

## 6. Reguły dla agentów tworzących/edytujących notebooki

1. **Kolejność komórek:** zawsze A → B → C. Nigdy nie zaczynaj od importów `src` przed mount Drive.
2. **Jedna odpowiedzialność na notebook:** download / preprocess / train — nie łącz wszystkiego w jednym pliku (chyba że użytkownik wyraźnie poprosi).
3. **Nie duplikuj kodu z `src/`** w komórkach — jeśli logika rośnie, przenieś ją do modułu.
4. **Komórki markdown** na początku notebooka: tytuł, cel, wymagania (GPU/RAM), link do `src/ROADMAP.md`.
5. **Ścieżki:** używaj stałych z `config.py` (`DATA_DIR`), nie hardcoduj ścieżek poza blokiem B.
6. **Restart runtime:** po bloku A (pip install) zalecany restart + ponowne uruchomienie od bloku B.
7. **Secrets:** nigdy nie zapisuj kluczy API w notebooku (CDS nie jest domyślnym źródłem).

---

## 7. Minimalny szkielet nowego notebooka

Skopiuj poniższy układ przy tworzeniu dowolnego nowego `.ipynb`:

### Komórka markdown

```markdown
# [Numer] — [Tytuł]

Cel: ...
Wymagania: Colab [GPU opcjonalnie], Google Drive zamontowany.
Dokumentacja: `src/ROADMAP.md`
```

### Komórka 1 (A) — pip

```python
!pip install <pakiety>
```

### Komórka 2 (B) — setup

```python
from google.colab import drive
drive.mount('/content/drive')

%load_ext autoreload
%autoreload 2

import sys
sys.path.append('/content/drive/MyDrive/masters')
```

### Komórka 3+ (C) — wykonanie

```python
from src.<modul> import <funkcja>
from config import <stałe>

<funkcja>(...)
```

---

## 8. Mapowanie notebook → moduł

| Notebook | Moduł `src/` | Status |
|----------|--------------|--------|
| `01_download.ipynb` | `download_gcp.py` | moduł gotowy |
| `02_preprocess.ipynb` | `preprocess.py` | moduł gotowy |
| `03_train.ipynb` | `train.py` | notebook gotowy (4 modele XGBoost + tabela metryk) |
| (plan) `04_evaluate.ipynb` | `evaluation/metrics.py` | metryki wbudowane w `train.py` |
| (plan) `05_gnn.ipynb` | `models/gnn_model.py` | **do utworzenia** |

---

## 10. Modularny pipeline (ERA5DataCore + adapters)

Od wersji 0.2.0 dane przepływają przez `src/pipeline/`:

| Etap | Moduł | Opis |
|------|-------|------|
| Core | `ERA5DataCore` | GCP → `era5_core_4var.zarr`, Z-score, inverse transform |
| XGBoost | `XGBoostDatasetAdapter` | wiersz = cała siatka w czasie T |
| LSTM | `LSTMDataLoaderAdapter` | sliding window `(batch, seq_len, features)` |
| GNN | `GNNDatasetAdapter` | PyG `Data(x, edge_index, y)` |

Demo: `python -m src.demo_pipeline`

Notebook XGBoost: `03_train.ipynb` (nie wymaga Parquet — operuje na Zarr + scalerach).

---

| Błąd | Przyczyna | Rozwiązanie |
|------|-----------|-------------|
| `ModuleNotFoundError: config` | brak `sys.path.append` do root | dodaj blok B |
| `ModuleNotFoundError: src` | zła ścieżka (np. `masters/src`) | path = root `masters/` |
| `FileNotFoundError: zarr` | pominięty download | uruchom `01_download.ipynb` |
| Import po pip bez restartu | Colab cache | Runtime → Restart → od bloku B |
| Brak GPU w XGBoost | brak runtime GPU | Runtime → Change runtime → GPU |

---

*Ostatnia aktualizacja: 2026-08-17. Spójne z `src/ROADMAP.md`.*
