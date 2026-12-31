# Specyfikacja Refaktoryzacji, Czyszczenia Projektu i Układu Eksperymentalnego

> **Przeznaczenie dokumentu:** Instrukcja architektoniczna i metodologiczna dla autora oraz agenta AI (Cursor) przed etapem planowania zmian w kodzie (`Plan Mode`).
> **Uwaga dla agenta AI:** Dokument ma charakter opisowy i koncepcyjny. Przed modyfikacją któregokolwiek modułu należy zweryfikować jego aktualną zawartość w repozytorium (w szczególności `src/pipeline/download.py`, `src/pipeline/cities.py`, `src/evaluation/metrics.py` oraz `src/demo_pipeline.py`), aby nie uszkodzić istniejących kontraktów API.

---

## 1. Kontekst i główny cel projektu magisterskiego

Projekt dotyczy krótkoterminowego prognozowania pogody na siatce reanalizy **ERA5 ($0.25^\circ \times 0.25^\circ$)** dla regionu Europy Środkowej (`BOUNDING_BOX = [56, 5, 47, 26]`, siatka $37 \times 85 = 3\,145$ węzłów) z krokiem czasowym **$\Delta t = 3\text{h}$** (`TEMPORAL_STRIDE = 3`).

Zestaw podstawowych zmiennych powierzchniowych (`CORE_VARS`) obejmuje 4 wielkości:
* `t2m` — temperatura na wysokości 2 m,
* `msl` — ciśnienie zredukowane do poziomu morza,
* `u10`, `v10` — składowe wiatru na wysokości 10 m.

### Cele badawcze i ograniczenia operacyjne
1. **Benchmark modeli:** Uczciwe porównanie przestrzenno-czasowych grafowych sieci neuronowych (**GNN**) z benchmarkiem rekurencyjnym (**LSTM**), tabelarycznym (**XGBoost GPU**) oraz modelem naiwnym (**Persistence**).
2. **Główna hipoteza badawcza (wielokrokowa funkcja straty):** Zbadanie, czy uczenie GNN z dwukrokową funkcją straty:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}(\hat{y}_{T_n}, y_{T_n}) + \lambda \mathcal{L}(\hat{y}_{T_{n+1}}, y_{T_{n+1}})$$
   poprawia zbieżność, stabilność autoregresyjną i dokładność prognozy względem klasycznego treningu jednokrokowego ($T_n$).
3. **Budżet obliczeniowy:** Cała faza eksperymentalna musi zamknąć się w **1–3 wieczorach (sesje po 4–8 godzin)** na maszynie **Google Colab Pro (preferowane GPU NVIDIA L4 24 GB)**, przy zachowaniu możliwości błyskawicznego debugowania całego pipeline'u lokalnie na laptopie w czasie poniżej 2–3 minut.

---

## 2. Porządkowanie i czyszczenie struktury repozytorium

Obecnie w repozytorium współistnieją dwa porządki: nowy, modularny pipeline oparty na GCP Zarr (`ERA5DataCore` + adaptery) oraz nieużywane pozostałości po dawnym podejściu opartym na Copernicus CDS API i plikach Parquet. Dodatkowo występują niespójności między `config.py` a `ROADMAP.md`.

### 2.1. Pliki i artefakty do usunięcia lub archiwizacji
Agent powinien przejrzeć wszystkie importy w projekcie i po potwierdzeniu braku zależności usunąć (lub przenieść do katalogu `_legacy/` wykluczonego z głównego pakietu):
* `src/download_cdsapi.py` — wycofany tor pobierania z CDS API.
* `src/preprocess.py` — wycofany pipeline oparty na plikach Parquet i poziomach ciśnienia.
* Zbędne pliki systemowe i cache kompilacji (`.DS_Store`, `__pycache__/`, `*.pyc`) — należy upewnić się, że plik `.gitignore` w głównym katalogu projektu blokuje ich ponowne dodawanie (oraz ignoruje lokalny katalog z danymi testowymi, np. `data_local/`).
* Plik `src/pyproject.toml` — zweryfikować jego położenie; standardowo `pyproject.toml` powinien znajdować się w **katalogu głównym repozytorium** (obok `config.py` i `src/`), tak aby instalacja edytowalna `pip install -e .` działała bez ręcznego manipulowania `sys.path`.

### 2.2. Reorganizacja skryptów treningowych i dokumentacji
* **Obecny `src/train.py`:** Nie jest śmieciem — to działający skrypt treningowy dla benchmarku XGBoost, ale jego ogólna nazwa wprowadza w błąd. Należy zmienić jego rolę/nazwę na dedykowany moduł treningowy XGBoost (np. `src/training/train_xgboost.py`), a obok utworzyć analogiczne, spójne moduły dla sieci neuronowych (`train_lstm.py`, `train_gnn.py`) oraz jeden wspólny punkt wejścia (np. `src/run_experiment.py`), który uruchamia wybrane modele według zadanego profilu.
* **Ujednolicenie `config.py` i `ROADMAP.md`:**
  * Należy rozstrzygnąć rozbieżność zakresu lat: `config.py` definiuje 4 lata (`2019–2022`: 2 train + 1 val + 1 test), natomiast `ROADMAP.md` opisuje 5 lat (`2019–2023`: 3 train + 1 val + 1 test). Uwaga: w `config.py` domyślny URL `WeatherBench2` obejmuje rok 2023 tylko do 10 stycznia! Jeśli zostajemy przy szybkim zbiorze WeatherBench2 (`1959-2022`), należy oficjalnie zatwierdzić lata **2018–2022 (3 lata train: 2018–2020, val: 2021, test: 2022)** lub **2019–2022 (2+1+1)** i zaktualizować `ROADMAP.md`.
  * Należy poprawić nazewnictwo horyzontu: przy `DOWNLOAD_TEMPORAL_STRIDE = 3` jeden krok indeksowy (`horizon = 1`) oznacza prognozę **+3h** (a dwa kroki $T_{n+1}$ oznaczają **+6h**), a nie `+1h`. Należy wyeliminować mylące komentarze i stałą `FORECAST_HORIZON_HOURS = 1`.
  * Nieużywane obecnie sekcje poziomów ciśnienia (`PRESSURE_PARAMS`, `PRESSURE_LEVELS`) należy wyraźnie oznaczyć w `config.py` jako rezerwowe/przyszłościowe albo przenieść na koniec pliku, aby nie sugerowały, że model ma 47 cech wejściowych na węzeł.

---

## 3. Separacja pobierania danych oraz przełącznik środowiska (`local` vs `colab`)

To kluczowy wymóg inżynierski: **kod pobierający dane musi być całkowicie odseparowany od kodu trenującego**, a przełączanie treningu pomiędzy lokalnym wycinkiem danych na laptopie a pełnym zbiorem na Google Colab musi odbywać się jednym parametrem (lub zmienną środowiskową / automatyczną detekcją), bez edytowania ścieżek w kodzie.

### 3.1. Całkowite oddzielenie fazy pobierania (Data Ingestion) od treningu
Żaden skrypt treningowy ani adapter nie może wywoływać połączeń z chmurą GCP (`gcsfs`). Tworzymy dwa niezależne skrypty/narzędzia pobierające (korzystające pod spodem ze wspólnej logiki w `src/pipeline/download.py`):

1. **Ścieżka A — Pełny zbiór serwerowy na Google Drive (`scripts/download_full_drive.py` + `notebooks/01_download.ipynb`):**
   * Uruchamiana **tylko raz** na darmowej sesji CPU w Google Colab.
   * Pobiera pełny zakres lat (np. 4–5 lat) i pełny `BOUNDING_BOX = [56, 5, 47, 26]` dla zmiennych `CORE_VARS` z krokiem 3h.
   * **Optymalizacja I/O pod Google Drive (archiwum `.tar`):** Zamiast czytać podczas treningu setki drobnych plików chunków Zarra bezpośrednio przez wolny system plików FUSE (`/content/drive/...`), skrypt pobierający powinien zapisać Zarr najpierw na lokalnym dysku maszyny (`/content/era5_core_4var.zarr`), dopasować i zapisać na latach treningowych plik `era5_core_scalers.json`, a na końcu spakować katalog Zarra (bez kompresji, dla maksymalnej szybkości) do pojedynczego pliku **`era5_core_4var.tar`** na Google Drive (`DATA_DIR`).
2. **Ścieżka B — Lokalny mikro-wycinek developerski (`scripts/download_local_sample.py`):**
   * Lekki skrypt uruchamiany lokalnie na laptopie autora (lub generujący małą paczkę do pobrania z Colaba).
   * Pobiera minimalny, ale kompletny strukturalnie wycinek danych: np. **3–4 miesiące danych** (albo krótki wycinek dla każdego ze splitów `train`/`val`/`test`, np. po 1 miesiącu z lat 2020, 2021, 2022) na tej samej lub mniejszej siatce zawierającej wszystkie 5 miast docelowych (`DOWNLOAD_BOUNDING_BOX` rozszerzony o bezpieczny bufor, np. `[56, 13, 48, 25]`, albo pełny `BOUNDING_BOX` — dla 3 miesięcy przy kroku 3h nawet pełna siatka waży zaledwie kilkanaście MB!).
   * Zapisuje dane do lokalnego folderu projektu (np. `./data_local/era5_sample.zarr` oraz `./data_local/era5_sample_scalers.json`). Dzięki temu lokalny test przechodzi przez identyczny kod `ERA5DataCore` i adapterów bez potrzeby montowania Google Drive.

### 3.2. Mechanizm przełączania środowiska i profili (`Environment` + `Profile`)
Należy wprowadzić w `config.py` (oraz w argumentach CLI / konfiguracji eksperymentu) dwa czytelne, ortogonalne ustawienia:

1. **Środowisko uruchomieniowe (`ENV_MODE`: `auto` | `local` | `colab`):**
   * W trybie `auto` kod sprawdza obecność środowiska Colab (np. istnienie `/content` lub modułu `google.colab`) albo zmienną środowiskową `MASTERS_ENV`.
   * **`local`:** wskazuje `DATA_DIR = ./data_local`, `RESULTS_DIR = ./results_local`, domyślnie wybiera urządzenie `cpu` / `mps` (Apple Silicon) / lokalne `cuda`.
   * **`colab`:** wskazuje trwały magazyn na Drive (`DRIVE_DIR = /content/drive/MyDrive/masters/...`), ale przed startem treningu uruchamia funkcję pomocniczą `stage_data_to_local_ssd()`, która w 2–4 sekundy rozpakowuje `era5_core_4var.tar` z Drive do szybkiego lokalnego katalogu `/content/local_data/` i ustawia `ERA5DataCore` na odczyt z lokalnego SSD. Natomiast `RESULTS_DIR` (checkpointy po epokach, wagi modeli, `metrics.json`) wskazuje bezpośrednio na Google Drive, aby utrata sesji nie kasowała wyników.
2. **Profil skali eksperymentu (`EXPERIMENT_PROFILE`: `smoke` | `dev` | `thesis`):**
   * **`smoke` (czas: 1–3 min, lokalnie lub Colab CPU/T4):** Ogranicza liczbę próbek (`max_samples`, np. 128 kroków), ustawia `epochs = 2`, `num_boost_round = 10`. Służy wyłącznie do weryfikacji, czy wszystkie 3 modele, funkcja straty $T_n + T_{n+1}$, odwracanie skali i zapis pliku `metrics.json` działają od początku do końca bez błędów kształtów tensorów.
   * **`dev` (czas: 20–40 min na Colab L4):** Pełna siatka, podzbiór czasowy obejmujący pełny cykl pór roku (np. 1–2 lata treningu, 0.5–1 rok walidacji), `epochs = 25`, 1 ziarno losowości (`seed`). Służy do doboru hiperparametrów (learning rate, liczba warstw GNN, waga $\lambda$).
   * **`thesis` (czas: 3–7h na Colab L4):** Pełny wieloletni zbiór danych, pełny rok kalendarzowy w zbiorze walidacyjnym i pełny rok kalendarzowy w zbiorze testowym (wymóg metodologiczny w meteorologii, by nie testować modelu tylko na jednej porze roku), `epochs = 50–80` z Early Stoppingiem, wielokrotne powtórzenia dla `seeds = [42, 123, 456]` w celu zaraportowania `Mean ± Std` w pracy magisterskiej.

### 3.3. Workflow pracy z VS Code / Cursor + Colab Pro
* Kod źródłowy `src/` **nie powinien** być ładowany podczas treningu z zamontowanego Google Drive (`/content/drive/...`), ponieważ opóźnienia synchronizacji FUSE psują działanie `%autoreload` i spowalniają importy.
* Rozwój kodu i profil `smoke` odbywają się lokalnie na laptopie na zbiorze `./data_local`.
* Po zatwierdzeniu zmian kod trafia przez `git push` do repozytorium Git. Notebook treningowy w Colabie (uruchamiany w przeglądarce lub przez oficjalną wtyczkę Google Colab w VS Code podpiętą do kernela L4) w pierwszej komórce wykonuje `git clone` / `git pull` do `/content/masters`, rozpakowuje dane z Drive do `/content/local_data` i uruchamia skrypt eksperymentu.

---

## 4. Wykryte błędy metodologiczne — obowiązkowe poprawki („Jabłka z Jabłkami”)

Poniższe błędy w obecnym kodzie zafałszowują wyniki lub uniemożliwiają porównanie modeli między sobą. Agent musi uwzględnić wszystkie 4 punkty w planie naprawczym.

### 4.1. Naprawa błędu w modelu odniesienia (`_persistence_baseline` w `train.py`)
* **Stan obecny (BŁĄD):** Funkcja bierze ostatni wiersz ze zbioru treningowego (`y_train[-1]`, czyli jeden zamrożony stan pogody z końca ostatniego roku treningowego) i powiela go przez `np.tile` na wszystkie kroki całego roku testowego. Powoduje to absurdalne porównanie (np. prognozowanie grudniowej temperatury w lipcu) i sztucznie zawyża błąd baseline'u.
* **Wymagana poprawka:** Dla prognozy o horyzoncie $h$ kroków ($\hat{y}_{t+h} = y_t$) model *Persistence* musi dla każdego kroku testowego $t$ pobierać **aktualną wartość zmiennej docelowej w tych samych węzłach miast z chwili $t$** (czyli bezpośrednio z wejścia testowego $X_t$). Warto wydzielić Persistence jako osobny, jawny ewaluator w `src/evaluation/`, tak aby był liczony raz i identycznie dla wszystkich modeli.

### 4.2. Wspólny cel ewaluacyjny: 5 miast w jednostkach fizycznych
* **Stan obecny (BŁĄD):**
  1. `XGBoostDatasetAdapter` przy fladze `USE_CITY_OUTPUTS = True` zwraca w `y` tylko 5 miast docelowych (`TARGET_CITIES`: Kraków, Wrocław, Poznań, Warszawa, Gdynia), natomiast `GNNDatasetAdapter` i `LSTMDataLoaderAdapter` ignorują tę flagę i zwracają całą siatkę ($3\,145$ węzłów).
  2. `train.py` oblicza RMSE i MAE na wartościach znormalizowanych (Z-score), nigdy nie wywołując `core.inverse_transform()`.
* **Wymagana poprawka:**
  1. **Oficjalnym protokołem oceny wszystkich modeli w pracy jest błąd prognozy na 5 miastach docelowych.** Siatka wokół Polski stanowi przestrzenny bufor kontekstowy dla układów barycznych.
  2. **Rozdzielenie wyjścia treningowego od wyjścia ewaluacyjnego:** GNN podczas treningu **musi** nadal przewidywać pełną siatkę ($3\,145 \times 4$), ponieważ potrzebuje pełnego pola przestrzennego do propagacji wiadomości oraz do autoregresyjnego kroku $T_n \rightarrow T_{n+1}$. Jednak w fazie walidacji (do porównań między modelami) oraz w fazie testowej z predykcji GNN wycinamy dokładnie te same 5 indeksów węzłów miast (`core.city_points`), na których uczony i oceniany jest XGBoost.
  3. **Powrót do jednostek fizycznych:** Przed obliczeniem końcowych metryk testowych (RMSE, MAE, opcjonalnie Bias / Skill Score względem Persistence) zarówno predykcje, jak i wartości prawdziwe dla każdej zmiennej muszą przejść przez `core.inverse_transform(..., var)`. Dodatkowo dla temperatury `t2m` (w ERA5 w Kelwinach — różnica skali przy RMSE jest identyczna dla K i °C, co warto odnotować) oraz ciśnienia `msl` (w ERA5 w Pa — warto przeliczyć w raporcie końcowym na hPa dzieląc przez 100 dla czytelności meteorologicznej) tabele w `metrics.json` powinny raportować czytelne jednostki fizyczne.

### 4.3. Przeprojektowanie adaptera i modelu LSTM (uniknięcie przeuczenia i wybuchu RAM)
* **Stan obecny (BŁĄD):** `LSTMDataLoaderAdapter` spłaszcza całą siatkę do jednego wektora o długości $4 \times 3\,145 = 12\,580$ cech na krok czasowy i materializuje wszystkie przesuwne okna naraz w tablicy `np.empty((n_samples, seq_len, 12580))`. Powoduje to ogromne zużycie RAM, a podanie ponad 12 tysięcy cech na wejście warstwy `nn.LSTM` tworzy dziesiątki milionów parametrów przy zaledwie kilku tysiącach kroków czasowych w treningu — gwarantując ciężkie przeuczenie.
* **Wymagana poprawka:** Przekształcić LSTM w **lokalny (węzłowy) benchmark czysto czasowy ze współdzielonymi wagami** (Node-wise / City-wise Shared LSTM):
  * Pojedyncza próbka dla LSTM to historia czasowa **jednego węzła/miasta** o kształcie `(seq_len, n_node_features)` (np. `seq_len = 8` kroków co 3h = ostatnie 24h historii lokalnej: 4 zmienne pogodowe + cechy czasu i unormowane współrzędne węzła) $\rightarrow$ wyjście to 4 zmienne w tym węźle w kroku $t+1$ (lub $t+1, t+2$).
  * Model można trenować na węzłach 5 miast (lub na losowo próbkowanych węzłach siatki ze współdzielonymi wagami dla lepszej regularyzacji), a testować na 5 miastach.
  * Taki model jest lekki pamięciowo, trenuje się na GPU w kilkadziesiąt sekund i stanowi metodologicznie czysty punkt odniesienia: sprawdza, ile da się wycisnąć z samej lokalnej historii czasowej punktu **bez informacji przestrzennej od sąsiadów** (idealny kontrast dla GNN).

### 4.4. Wyrównanie kontekstu czasowego i cech zegarowych (inspiracja GraphCast)
* **Stan obecny (BŁĄD):** GNN i XGBoost widzą na wejściu wyłącznie pojedynczą klatkę z chwili $t$, bez żadnej informacji o tym, czy temperatura i ciśnienie aktualnie rosną czy spadają, oraz bez informacji o porze doby i porze roku. Dla zmiennej `t2m` (silny cykl dobowy) brak godziny dnia zmusza model do zgadywania, czy jest 6:00 rano (zaraz ocieplenie), czy 18:00 po południu (zaraz ochłodzenie).
* **Wymagana poprawka:**
  * Dodać deterministyczne, cykliczne cechy czasu wyliczane ze znacznika `time` z ERA5:
    $$\sin\left(\frac{2\pi \cdot \text{hour}}{24}\right), \quad \cos\left(\frac{2\pi \cdot \text{hour}}{24}\right), \quad \sin\left(\frac{2\pi \cdot \text{dayofyear}}{365.25}\right), \quad \cos\left(\frac{2\pi \cdot \text{dayofyear}}{365.25}\right)$$
  * W GNN zastosować wejście wzorowane na GraphCast: podawać na każdy węzeł **dwa ostatnie stany dynamiczne $[X_{t-1}, X_t]$** (8 cech dynamicznych), statyczne współrzędne węzła (znormalizowane `lat`, `lon` — 2 cechy) oraz 4 cykliczne cechy czasu (łącznie 14 lekkich cech na węzeł).
  * W XGBoost podać cechy bieżącego pola przestrzennego z chwili $t$, wspomniane 4 cykliczne cechy czasu oraz lokalne opóźnienia/różnice ($X_t - X_{t-1}$, a także stan sprzed 24h) dla punktów miast, aby drzewo również znało trend zmian i fazę cyklu dobowego bez dwukrotnego powiększania pełnej macierzy 12 580 kolumn (lub opcjonalnie przetestować spłaszczone $[X_{t-1}, X_t]$, jeśli pamięć GPU dla `DMatrix` na L4 na to swobodnie pozwoli).

---

## 5. Poprawki techniczne i wydajnościowe w module grafowym i GNN

### 5.1. Naprawa błędów i wzbogacenie geometrii w `src/pipeline/graph.py`
1. **Fix `NameError`:** W funkcji `build_grid_edge_index` w gałęzi `elif mode == 'radius':` używana jest niezdefiniowana zmienna `n_nodes`. Należy zdefiniować `n_nodes = len(node_coords)` przed pętlą.
2. **Dodanie atrybutów krawędzi (`edge_attr`):** Obecnie graf zwraca wyłącznie połączenia `edge_index`. Przepływ atmosferyczny nad Polską jest silnie kierunkowy (przewaga cyrkulacji zachodniej), a siatka stopniowa nie ma równych odległości w kilometrach w pionie i poziomie. Funkcja budująca graf powinna zwracać parę `(edge_index, edge_attr)`, gdzie dla każdej skierowanej krawędzi $u \rightarrow v$ wektor `edge_attr` zawiera znormalizowane cechy geometryczne:
   * dystans Haversine $d_{uv}$ (przeskalowany np. przez maksymalny dystans krawędzi),
   * kierunkowe różnice położenia $\Delta \text{lat} = \text{lat}_v - \text{lat}_u$ oraz $\Delta \text{lon} \cdot \cos(\bar{\phi})$ (uwzględniające zbieżność południków ze szerokością geograficzną).
3. **Wariant do szybkiej ablacji (`mode='none'` lub `k=0`):** Umożliwić uruchomienie dokładnie tej samej architektury sieci neuronowej bez przesyłania wiadomości między sąsiadami (tylko pętle własne / MLP na węzłach), aby w pracy magisterskiej jednoznacznie udowodnić zysk płynący ze struktury grafowej.

### 5.2. Eliminacja wąskiego gardła I/O i pamięci w `src/pipeline/adapters/gnn.py`
1. **Wektoryzacja odczytu z Zarra:** Obecnie w metodzie `build()` wywołanie `block = ds.isel(...)` pozostaje leniwym obiektem Daska, a wewnątrz pętli po pojedynczych krokach czasowych `for local_t` wykonywane jest osobne `.isel(time=local_t).values` dla każdej zmiennej. Generuje to dziesiątki tysięcy małych operacji odczytu. Należy zmaterializować cały ciągły tensor `(T, N_nodes, N_vars)` w `float32` blokami dokładnie tak, jak robi to `flatten_timeseries_chunked` w `memory.py`.
2. **Leniwe cięcie okien na statycznym grafie (Lazy Windowing):** Cały wieloletni tensor `(T, 3145, 4)` w `float32` dla kroku 3h waży w pamięci RAM zaledwie ok. **150–230 MB**! Nie należy tworzyć w pętli Pythona tysięcy osobnych obiektów `torch_geometric.data.Data` z powielonymi referencjami. Zamiast tego:
   * `Dataset` powinien przechowywać **jeden** ciągły tensor stanów `(T, N_nodes, 4)` oraz tablicę znaczników czasu `timestamps`, a w `__getitem__(t)` wycinać w locie stany $X_{t-1}, X_t$ oraz targety $Y_{t+1}$ i $Y_{t+2}$ (potrzebne do eksperymentu $T_n + T_{n+1}$!).
   * Statyczne tensory grafu (`edge_index`, `edge_attr`, współrzędne węzłów) powinny być trzymane **raz** na urządzeniu GPU i obsługiwane przez zbatchowany forward modelu (albo lekki `collate` dla stałej topologii), co przyspiesza epokę treningową na karcie L4 kilkukrotnie.

---

## 6. Architektura GNN oraz projekt eksperymentu badawczego $T_n + T_{n+1}$

### 6.1. Rekomendowana architektura GNN (styl Encode–Process–Decode + Residual)
Aby model był lekki, stabilny i miał mocne uzasadnienie fizyczne w tekście pracy magisterskiej:
1. ** prognozowanie przyrostów (Residual / Delta Prediction):** Zamiast uczyć sieć odtwarzania pełnej wartości stanu od zera, sieć przewiduje zmianę stanu w ciągu 3 godzin:
   $$\hat{X}_{t+1} = X_t + \Delta \hat{X}_{t+1}$$
   Daje to na starcie dokładność zbliżoną do modelu *Persistence*, ogromnie przyspiesza zbieżność pierwszych epok i jest kluczowe dla stabilności przy składaniu kroków $T_n \rightarrow T_{n+1}$.
2. **Struktura sieci:**
   * **Encoder:** MLP mapujące cechy węzła (14 cech) do wymiaru ukrytego $H$ (np. $H \in \{64, 128\}$) oraz osobne MLP mapujące `edge_attr` (3 cechy) do przestrzeni ukrytej krawędzi.
   * **Processor:** $L$ warstw wymiany komunikatów uwzględniających atrybuty krawędzi (np. lekki blok typu *Message Passing / Interaction Network / GraphSAGE z cechami krawędzi / GATv2* z połączeniami rezydualnymi i `LayerNorm`). Przy siatce $0.25^\circ$ (~17–28 km) oraz kroku $\Delta t = 3\text{h}$ front atmosferyczny przemieszczający się z prędkością 35–50 km/h pokonuje 105–150 km, co odpowiada **4–6 skokom po siatce** — dlatego rekomendowana głębokość to **$L = 4\text{ do }6$ warstw**.
   * **Decoder:** MLP mapujące reprezentację węzła $H \rightarrow 4$ przyrosty zmiennych $[\Delta \text{t2m}, \Delta \text{msl}, \Delta \text{u10}, \Delta \text{v10}]$.

### 6.2. Implementacja eksperymentu $T_n + T_{n+1}$ (Rollout vs Direct)
Dataset dla GNN powinien zawsze zwracać dwa kolejne kroki docelowe: `y_step1` ($T_n = t+1$, czyli +3h) oraz `y_step2` ($T_{n+1} = t+2$, czyli +6h), a także znane deterministyczne cechy zegarowe dla chwili $t+1$.

1. **Tryb 1-krokowy (Baseline GNN, $\lambda = 0$):**
   * Model wykonuje jeden krok: $\hat{X}_{t+1} = \text{GNN}(X_{t-1}, X_t, \text{time}_t)$.
   * Strata liczona tylko dla $T_n$: $\mathcal{L} = \text{MSE}(\hat{X}_{t+1}, X_{t+1})$ (w przestrzeni znormalizowanej Z-score, aby wszystkie 4 zmienne miały porównywalną skalę gradientów!).
2. **Tryb 2-krokowy Autoregresyjny (Rollout GNN — główny eksperyment badawczy):**
   * Krok 1: $\hat{X}_{t+1} = \text{GNN}(X_{t-1}, X_t, \text{time}_t)$.
   * Krok 2: Predykcja z kroku 1 wraca na wejście modelu **bez odcinania gradientów** (`detach` wyłączony!), tworząc nową parę wejściową $[X_t, \hat{X}_{t+1}]$ z deterministycznymi cechami czasu $\text{time}_{t+1}$:
     $$\hat{X}_{t+2} = \text{GNN}(X_t, \hat{X}_{t+1}, \text{time}_{t+1})$$
   * Funkcja straty: $\mathcal{L}_{\text{total}} = \mathcal{L}(\hat{X}_{t+1}, X_{t+1}) + \lambda(e) \cdot \mathcal{L}(\hat{X}_{t+2}, X_{t+2})$.
   * **Curriculum Schedule dla $\lambda(e)$:** Umożliwić w konfiguracji opcję rozgrzewki (np. przez pierwsze 5 epok $\lambda = 0$, potem płynne lub skokowe włączenie $\lambda \in \{0.5, 1.0\}$), co chroni sieć przed niestabilnymi gradientami z drugiego kroku na samym początku uczenia, gdy $\hat{X}_{t+1}$ jest jeszcze losowe.
3. *(Opcjonalny lekki wariant kontrolny)* **Tryb Direct Multi-Horizon:** Decoder zwraca od razu 8 kanałów ($[\Delta \hat{X}_{t+1}, \Delta \hat{X}_{t+2}]$) w jednym przejściu sieci — koszt obliczeniowy identyczny jak w trybie 1-krokowym, pozwala w pracy ciekawie porównać *Autoregressive Rollout* z *Direct Multi-Task*.
4. **Wspólna ewaluacja wielokrokowa:** Podczas testu zarówno GNN trenowany 1-krokowo, jak i GNN trenowany na $T_n + T_{n+1}$ należy odpytać autoregresyjnie na kilka kroków w przód (np. +3h, +6h, +12h, +24h, czyli $k = 1, 2, 4, 8$ kroków) i wykreślić krzywą narastania błędu RMSE na 5 miastach. To tam zaleta treningu $T_n + T_{n+1}$ powinna być najbardziej widoczna.

---

## 7. Spójny format wyników i plan biegów na 3 wieczory

### 7.1. Ujednolicony zapis artefaktów (`RESULTS_DIR`)
Każdy uruchomiony eksperyment powinien zapisywać wyniki w podkatalogu nazwanym według schematu `{profile}_{model}_{variant}_seed{seed}` (np. `thesis_gnn_rollout_lam0.5_seed42`), zawierającym:
* najlepszy checkpoint wag modelu (wybierany po RMSE walidacyjnym liczonym na 5 miastach!),
* historię uczenia z każdej epoki (`history.csv`: czas epoki, `train_loss`, `val_loss`, `val_city_rmse` per zmienna — niezbędne do wygenerowania wykresów zbieżności do magisterki!),
* ustandaryzowany plik `metrics.json` zawierający błędy testowe (`rmse`, `mae`, `skill_vs_persistence`) w jednostkach fizycznych: zagregowane po 5 miastach oraz w rozbiciu na poszczególne miasta (Kraków vs Gdynia itp.) i horyzonty (+3h, +6h, +12h).

### 7.2. Harmonogram uruchomień na Colab Pro (karta L4)
1. **Faza przygotowawcza (lokalnie + darmowe CPU Colab):** Refaktoryzacja w Cursorze, pobranie lokalnego wycinka (`download_local_sample.py`), przejście testu `--profile smoke` dla wszystkich modeli lokalnie, jednorazowe przygotowanie `era5_core_4var.tar` na Google Drive.
2. **Wieczór 1 (Benchmark główny — ok. 2–4h na L4):** Uruchomienie profilu `dev` w celu zamrożenia hiperparametrów, a następnie profilu `thesis` dla: *Persistence*, *XGBoost GPU*, *LSTM (3 seedy)* oraz *GNN 1-step (3 seedy)*.
3. **Wieczór 2 (Hipoteza badawcza $T_n + T_{n+1}$ — ok. 3–5h na L4):** Trening *GNN Rollout ($T_n + T_{n+1}$)* na profilu `thesis` (porównanie np. stałego $\lambda=1.0$ vs rozgrzewka Curriculum, po 3 seedy) + wielokrokowa ewaluacja wszystkich wariantów GNN na horyzontach do +24h.
4. **Wieczór 3 (Ablacje i wykresy do pracy — ok. 2–3h na L4):** Krótka ablacja struktury grafowej (np. GNN bez krawędzi $k=0$ vs siatka 8-sąsiadów vs graf promieniowy z atrybutami kierunkowymi) oraz automatyczny skrypt agregujący wszystkie pliki `metrics.json` i `history.csv` do gotowych tabel LaTeX/Markdown i wykresów do rozdziału eksperymentalnego.

---

## 8. Sugerowana kolejność kroków dla Agenta AI w Cursorze

Podczas układania planu implementacji (`Plan Mode`) agent powinien podzielić pracę na małe, weryfikowalne etapy:
1. **Audyt i czyszczenie:** Zweryfikować wszystkie pozostałe pliki w `src/` (`download.py`, `cities.py`, `metrics.py`, `demo_pipeline.py`), przenieść `pyproject.toml` do katalogu głównego, usunąć martwe moduły CDS/Parquet, uzupełnić `.gitignore`.
2. **Konfiguracja i separacja danych:** Wprowadzić `ENV_MODE` (`local`/`colab`) oraz `EXPERIMENT_PROFILE` (`smoke`/`dev`/`thesis`) w `config.py`; wydzielić dwa skrypty pobierające (`download_local_sample.py` oraz `download_full_drive.py` z pakowaniem `.tar` i rozpakowywaniem na lokalne SSD w Colabie).
3. **Wspólny moduł ewaluacji i poprawa baseline'u:** Napisać jeden spójny ewaluator dla 5 miast z `inverse_transform` do jednostek fizycznych i poprawnym modelem *Persistence* ($\hat{y}_{t+h} = y_t$).
4. **Refaktoryzacja adapterów i cech czasu:** Dodać cechy $\sin/\cos$ pory doby i roku; poprawić `graph.py` (`n_nodes` + `edge_attr`); przebudować `lstm.py` na lekki model węzłowy; przebudować `gnn.py` na szybki, zwektoryzowany tensor z leniwym cięciem okien $(X_{t-1}, X_t) \rightarrow (Y_{t+1}, Y_{t+2})$.
5. **Modele i wspólny runner eksperymentów:** Zaimplementować rezydualny GNN z trybem 1-step oraz 2-step Rollout ($T_n + T_{n+1}$), spiąć wszystko wspólnym runnerem logującym `history.csv` i `metrics.json` oraz zweryfikować całość lokalnym biegiem `--profile smoke`.