# Konwencje notebooków Colab

Notebook tylko uruchamia polecenia. Cała logika jest w `src/`, a konfiguracja w `config.py`.

## Układ

1. Markdown: cel i wymagania.
2. `pip install` (tylko brakujące pakiety; `torch` jest już w Colabie).
3. Montowanie Drive oraz `git clone` / `git pull` do `/content/masters`.
4. Polecenia `!python -m ...`.

## Zasady

- **Kod uruchamiamy z `/content/masters`, nigdy z Drive.** Na Drive są tylko dane i wyniki.
- Nie duplikujemy logiki w komórkach i nie wpisujemy ścieżek danych. Wyznacza je
  `resolve_environment()` w `config.py`.
- Trening nie łączy się z GCP. Robi to wyłącznie `src/pipeline/download.py`.
- Tokeny trzymamy w Colab Secrets (`GITHUB_TOKEN`), nigdy w komórce.
- Każde polecenie można powtórzyć: gotowe miesiące i ukończone biegi są pomijane.

| Notebook | Polecenia | Sesja |
|---|---|---|
| `01_download.ipynb` | `scripts.download_full_drive` | CPU, raz |
| `02_strojenie_dev.ipynb` | archiwum logów strojenia, nie uruchamiać | – |
| `03_train.ipynb` | `src.run_experiment --profile thesis`, `src.summarize` | GPU L4 |

## Typowe błędy

| Komunikat | Rozwiązanie |
|---|---|
| `Brak ... .tar` | Zamontuj Drive i uruchom `01_download.ipynb`. |
| `Oś czasu nie pasuje do zbioru` | Dane mają inne lata lub krok. Pobierz je ponownie. |
| `powstał z inną konfiguracją` | `--tag nazwa` zapisuje bieg obok, `--force` nadpisuje. |
| `CUDA out of memory` | `--micro-batch 8`. Zmniejsza zużycie pamięci bez zmiany wyniku. |
