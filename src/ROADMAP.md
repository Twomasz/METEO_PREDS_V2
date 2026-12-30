# Roadmap — praca magisterska (prognozowanie pogody / ERA5 / GraphCast)

> Dokument stanu projektu na **2026-08-17**.  
> Cel: orientacja dla autora i agentów AI pracujących nad repozytorium w przyszłości.

---

## 1. Cel projektu

Budowa pipeline'u ML do prognozowania zmiennych atmosferycznych na podstawie danych reanalizy **ERA5**, z perspektywą porównania z podejściem **GraphCast** (DeepMind).

**Wektor wyjściowy na węzeł siatki (+1 h):**

```
[t2m, msl, u10, v10]   # opcjonalnie + tp (flaga INCLUDE_TP_TARGET)
```

| Zmienna | ERA5 | Skrót | Rola |
|---------|------|-------|------|
| Temperatura 2 m | `2m_temperature` | `t2m` | target — benchmark, cykl dobowy |
| Ciśnienie MSL | `mean_sea_level_pressure` | `msl` | target — kluczowe dla GNN / układy baryczne |
| Wiatr U/V 10 m | `10m_u/v_component_of_wind` | `u10`, `v10` | target — relacja z gradientem ciśnienia |
| Opady | `total_precipitation` | `tp` | **wejście** (domyślnie); opcjonalnie target |

Docelowy kierunek:

1. **Modularny projekt** — moduły w `src/`, egzekucja w notebookach Colab (`notebooks/`).
2. **Benchmark tabularny** — osobny XGBoost GPU per target.
3. **Modele grafowe / LSTM** — ten sam preprocessing, wektor 4–5 liczb na węzeł.

---

## 2. Podział danych czasowych (5 lat)

| Split | Lata | Liczba lat | Plik |
|-------|------|------------|------|
| **Train** | 2019, 2020, 2021 | 3 | `train.parquet` |
| **Val** | 2022 | 1 | `val.parquet` |
| **Test** | 2023 | 1 | `test.parquet` |

Definicja w [`config.py`](../config.py): `YEARS`, `DATA_SPLITS`.

---

## 3. Kluczowa decyzja architektoniczna

| Aspekt | Wcześniejsze | Obecne |
|--------|--------------|--------|
| Źródło danych | CDS API | **GCP ARCO-ERA5** (Zarr DeepMind) |
| Cache | wiele NetCDF | **`era5_regional_subset_v2.zarr`** |
| Egzekucja | skrypty CLI | **notebooki Colab** + `src/` |
| Targety | pojedynczy `t2m` | **4 targety:** t2m, msl, u10, v10 |

---

## 4. Struktura projektu (modularny pipeline)

```
masters/
├── config.py
├── notebooks/
│   ├── AGENTS.md
│   └── 03_train.ipynb            # XGBoost benchmark (adapter)
└── src/
    ├── pipeline/
    │   ├── core.py               # ERA5DataCore — download, cache, Z-score
    │   ├── scalers.py            # ScalerStore (fit/save/inverse)
    │   ├── graph.py              # edge_index (8-neighbor / radius)
    │   └── adapters/
    │       ├── xgboost.py        # XGBoostDatasetAdapter
    │       ├── lstm.py           # LSTMDataLoaderAdapter
    │       └── gnn.py            # GNNDatasetAdapter (PyG)
    ├── demo_pipeline.py          # demo wszystkich 3 adapterów
    ├── download_gcp.py           # wrapper → ERA5DataCore
    ├── train.py                  # XGBoost benchmark via adapter
    ├── preprocess.py             # legacy (Parquet + pressure levels)
    └── evaluation/metrics.py
```

**Artefakty na Drive (`DATA_DIR`):**

```
/content/drive/MyDrive/masters/data/gcp/
├── era5_core_4var.zarr           # cache 4 zmiennych surface
├── era5_core_scalers.json        # Z-score per variable
├── xgboost_{var}.json
└── metrics.json
```

**Uruchomienie demo:**

```bash
python -m src.demo_pipeline
```

---

## 5. Stan modułów

| Moduł | Status | Opis |
|-------|--------|------|
| `src/pipeline/core.py` | ✅ | ERA5DataCore: GCP→Zarr, Z-score, inverse transform |
| `src/pipeline/adapters/xgboost.py` | ✅ | Spłaszczenie siatki → tablica 2D (samples × features) |
| `src/pipeline/adapters/lstm.py` | ✅ | Sliding window → `(batch, seq_len, features)` |
| `src/pipeline/adapters/gnn.py` | ✅ | PyG `Data(x, edge_index, y)`, statyczny graf |
| `src/demo_pipeline.py` | ✅ | Demo wszystkich adapterów na tym samym core |
| `src/train.py` | ✅ | XGBoost benchmark via adapter |
| `src/preprocess.py` | ⚠️ legacy | Stary Parquet pipeline (pressure levels) |
| `notebooks/03_train.ipynb` | ✅ | Colab benchmark XGBoost |

---

## 6. Pipeline end-to-end

```
ERA5DataCore.download_and_cache()  →  era5_core_4var.zarr
ERA5DataCore.fit_scalers()         →  era5_core_scalers.json
ERA5DataCore.normalize()           →  z-normalized xarray (in memory)

Adapters (same core):
  XGBoostDatasetAdapter  →  X: (T, vars×grid),  y: (T, grid) per var
  LSTMDataLoaderAdapter  →  (batch, seq_len, vars×grid)
  GNNDatasetAdapter      →  Data(x: nodes×4, edge_index, y: nodes×4)
```

---

## 7. Roadmapa — fazy pracy

### Faza 0 — Uporządkowanie repo ✅

- [x] GCP zamiast CDS, struktura `src/` + Colab
- [x] `config.py` multi-target
- [x] `pyproject.toml`, `src/__init__.py`

### Faza 1 — Preprocessing ✅

- [x] `src/preprocess.py`
- [x] Targety +1 h: t2m, msl, u10, v10
- [x] Split 3+1+1
- [ ] Notebook `02_preprocess.ipynb`

### Faza 2 — Benchmark XGBoost ✅ (kod) / 🔲 (Colab run)

- [x] Osobny model per target
- [x] Ewaluacja test + persistence baseline → `metrics.json`
- [ ] Notebook `03_train.ipynb` — gotowy, do uruchomienia na Colab
- [ ] Uruchomienie end-to-end na Colab

### Faza 3 — Modele grafowe / LSTM 🔲

- [ ] Loader grafowy z Parquet/Zarr
- [ ] Wektor wyjściowy [t2m, msl, u10, v10] per węzeł
- [ ] Porównanie z XGBoost

### Faza 4 — Praca magisterska 🔲

Tematy z `src/konspekt.md` (IMWG vs ERA5, Big Data, redukcja szumu, GraphCast).

---

## 8. Konwencje dla agentów AI

1. **Nie wracać do CDS** jako domyślnego źródła.
2. **5 lat, split 3+1+1** — bez zmian bez uzasadnienia.
3. **4 targety:** t2m, msl, u10, v10; tp tylko input (chyba że `INCLUDE_TP_TARGET=True`).
4. **Kod w `src/`**, notebooki wg `notebooks/AGENTS.md`.
5. Stary Zarr (`era5_regional_subset.zarr` bez tp) — automatycznie invalidowany; używaj v2.

---

## 9. Metryki sukcesu

| Etap | Kryterium |
|------|-----------|
| Download | Zarr v2, 5 lat, tp + wszystkie zmienne surface/pressure |
| Preprocessing | 3 Parquet, kolumny *_next, 83 cechy |
| XGBoost | 4 modele, metrics.json, RMSE lepsze niż persistence na 2023 |
| GNN | Ten sam split, wektor 4D na węzeł |

---

## 10. Historia decyzji

| Data | Decyzja |
|------|---------|
| 2026-08 | GCP ARCO-ERA5, GraphCast Light 13 poziomów |
| 2026-08 | Restrukturyzacja `src/` + Colab |
| 2026-08 | Targety: t2m + msl + u10 + v10; tp na wejściu |
| 2026-08-17 | Pipeline end-to-end: preprocess + multi-target XGBoost |

---

## 11. Otwarte pytania

- [ ] `INCLUDE_TP_TARGET=True` — kiedy dodać tp jako 5. output?
- [ ] Horyzont: tylko +1 h czy multi-step?
- [ ] GNN: własna implementacja vs GraphCast/MeshGraphNet?

---

*Ostatnia aktualizacja: 2026-08-17.*
