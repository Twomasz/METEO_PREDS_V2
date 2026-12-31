# Stan projektu i decyzje

Krótkoterminowa prognoza pogody na siatce ERA5: Persistence, XGBoost, LSTM i GNN.
Główna hipoteza: czy strata dwukrokowa `L(T_n) + λ·L(T_{n+1})` poprawia GNN.

## Dane

- WeatherBench2 (GCP), lata 2018–2022. **Train 2018–2020, val 2021, test 2022.**
- `[t2m, msl, u10, v10]`, siatka 37 × 85 = 3145 węzłów, krok 3h.
- Pola stałe: maska ląd-morze i wysokość terenu.
- Hiperparametry wybieramy tylko na 2021. Rok 2022 służy wyłącznie do oceny końcowej.

## Struktura

```
config.py                  krok czasowy, zbiory, środowiska, profile, warianty
scripts/                   pobieranie: próbka lokalna i pełny zbiór na Drive
src/pipeline/download.py   jedyny moduł łączący się z GCP
src/pipeline/storage.py    walidacja danych, .tar, staging na SSD
src/pipeline/core.py       tensor stanów (T, N, V), skalery, miasta
src/pipeline/windows.py    wspólne starty prognoz i cechy czasu
src/pipeline/graph.py      graf i cechy krawędzi
src/pipeline/adapters/     widok danych dla każdego modelu
src/models/                GNN i LSTM
src/training/              wspólna pętla i trenery
src/evaluation/metrics.py  jedyny ewaluator i oba modele persistence
src/run_experiment.py      punkt wejścia
src/summarize.py           tabele i wykresy
tests/                     testy na danych syntetycznych, bez sieci
```

## Uruchamianie lokalne

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[download,dev]'
.venv/bin/python -m pytest
.venv/bin/python -m scripts.download_local_sample     # ok. 2.7 GB transferu, raz
.venv/bin/python -m src.run_experiment --profile smoke
```

Colab: `notebooks/01_download.ipynb` (raz), potem `notebooks/03_train.ipynb`.

## Decyzje metodologiczne

| Decyzja | Powód |
|---|---|
| Ocena na 5 miastach, w K / hPa / m/s | Wspólny cel wszystkich modeli. |
| Te same starty prognoz dla każdego modelu | Pełne 24h historii i 24h przyszłości; okna nie przechodzą między splitami. |
| Wszystkie modele przewidują przyrosty | Inaczej GNN miałby przewagę wynikającą z samej formy wyjścia. |
| Strata dzielona przez typowy przyrost | W zwykłym Z-score `msl` ma tylko ok. 5% udziału w stracie przyrostów 3h. |
| Dwa modele persistence | Dobowe jest dużo mocniejsze dla `t2m` przy +6h i +12h, zwykłe dla `msl`. |
| Checkpoint: średnia z +3h i +6h | Wybór tylko po +3h faworyzowałby wariant 1-step. |
| XGBoost i LSTM bezpośrednio per horyzont, GNN autoregresyjnie | XGBoost przewiduje tylko miasta, więc nie ma z czego zrobić kolejnego kroku. |
| XGBoost: jeden seed | Długi bieg i niewielka losowość. |

## Krok 1h

```bash
python -m scripts.download_full_drive --step-hours 1
python -m src.run_experiment --profile thesis --step-hours 1 --rollout-steps 4 --models gnn:rollout_lam1.0
```

Pliki i wyniki mają krok w nazwie, więc nie mieszają się z 3h. Przy 1h dwa kroki straty to
tylko +2h, a prognoza +24h wymaga 24 przejść modelu zamiast 8.

## Ograniczenia do opisania w pracy

- Brak warunków brzegowych. Gdynia leży 165 km od północnej krawędzi domeny, a zachodnia
  krawędź jest 809–1090 km od miast. Przy +24h część błędu pochodzi spoza obszaru.
- ERA5 to reanaliza: ocena mówi o zgodności z ERA5, nie z pomiarami stacji.
- GNN korzysta z rolloutu, a LSTM i XGBoost z modeli bezpośrednich.

## Do zrobienia

- [x] Pełne pobranie danych na Drive
- [x] Profil `dev`: graf `multiscale`, `hidden=64`, `lr=2e-3`, rollout λ=1 z rozgrzewką
- [ ] `thesis` na 2022: jeden bieg `notebooks/03_train.ipynb`
- [ ] Opcjonalnie: wariant Direct Multi-Horizon dla GNN

## Historia

| Data | Decyzja |
|---|---|
| 2026-08 | GCP zamiast CDS API; cele t2m, msl, u10, v10 |
| 2026-12-31 | Koniec strojenia, uzasadnienie w `docs/metodologia_i_wyniki.md` |
| 2026-12-30 | Refaktoryzacja: lata 2018–2022, krok jako parametr, wspólna ewaluacja, GNN z rolloutem |
