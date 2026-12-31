# Metodologia i dobór parametrów — notatki do pracy

Stan na 2026-12-31. Skrót do rozwinięcia w rozdziale metodologicznym i eksperymentalnym.
Zawiera wyniki strojenia (`dev`, rok 2021). Wyników testowych (`thesis`, rok 2022) jeszcze nie ma.

## 1. Pytania badawcze

1. Czy GNN prognozuje lepiej niż modele bez jawnej struktury przestrzennej (LSTM, XGBoost)?
2. **Główna hipoteza:** czy strata dwukrokowa `L(t+3h) + λ·L(t+6h)` poprawia prognozę
   względem uczenia jednokrokowego, zwłaszcza na dłuższych horyzontach?
3. Ile wnosi sam graf (brak krawędzi, 8 sąsiadów, graf wieloskalowy)?

## 2. Dane

| Element | Wartość |
|---|---|
| Źródło | ERA5 z WeatherBench2 (Google Cloud, Zarr) |
| Zmienne | `t2m`, `msl`, `u10`, `v10` |
| Pola stałe | maska ląd-morze, wysokość terenu |
| Obszar | 47–56°N, 5–26°E, siatka 0,25°, 37 × 85 = 3145 węzłów |
| Krok | 3h, 14 608 chwil w latach 2018–2022 |
| Podział | train 2018–2020, val 2021, test 2022 |
| Miejsca oceny | węzły najbliższe miastom: Kraków, Wrocław, Poznań, Warszawa, Gdynia |

- Podział jest chronologiczny, a val i test to pełne lata, więc obejmują wszystkie pory roku.
- Każdy start prognozy ma pełne 24h historii i 24h przyszłości wewnątrz jednego splitu.
  Wszystkie modele są oceniane na identycznych startach.
- Próbkę danych (2021-06-01..10, 5 miast) porównano z ERA5 z Open-Meteo: różnice do 0,08 K,
  5 Pa i 0,07 m/s.

## 3. Przygotowanie danych

- Stany: Z-score z średnią i odchyleniem policzonymi tylko na train.
- Wszystkie modele uczone przewidują **przyrost** `X(t+h) - X(t)`, a nie wartość.
- Przyrost jest dzielony przez swoją typową wielkość (RMS przyrostów na train, osobno dla
  zmiennej i horyzontu).
- **Uzasadnienie:** w zwykłym Z-score zmienne nie ważą tyle samo. Udział w MSE przyrostów 3h
  (5 miast, 2018–2020): `msl` 5%, `t2m` 21%, `u10` 31%, `v10` 43%.
- Cechy czasu: sin/cos pory doby (UTC) i pory roku.

## 4. Modele

| Model | Wejście | Prognoza na +3/+6/+12/+24h |
|---|---|---|
| Persistence | stan z chwili t | ta sama wartość |
| Persistence dobowe | stan o tej samej porze ostatniej znanej doby | ta sama wartość |
| XGBoost | pełne pole z chwili t, czas, różnice 3–24h w miastach (12 704 cechy) | osobny model na zmienną i horyzont (16) |
| LSTM | 24h historii jednego węzła, 16 cech, bez sąsiadów | wszystkie horyzonty naraz |
| GNN | stany z t-3h i t na całej siatce, 16 cech na węzeł | autoregresyjnie, krok 3h |

**GNN** (encode–process–decode): enkodery MLP węzłów i krawędzi, 5 warstw wymiany komunikatów
(średnia, połączenia rezydualne, LayerNorm), dekoder MLP. 160 004 parametry przy `hidden=64`.
Cechy krawędzi: odległość oraz przesunięcie na północ i na wschód. Wyjście jest inicjowane
zerami, więc niewytrenowana sieć to dokładnie persistence.

**LSTM:** 2 warstwy, `hidden=128`, 225 424 parametry. Uczony na 5 miastach i 27 losowych węzłach
siatki, wagi wspólne dla wszystkich węzłów.

**XGBoost:** `max_depth=6`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.5`,
early stopping po 20 rundach. Parametry ustalone z góry, nie były strojone.

### Grafy

| Tryb | Krawędzie | Liczba krawędzi | Najdłuższa |
|---|---|---|---|
| `none` | brak | 0 | – |
| `8` | 8 sąsiadów | 24 432 | 34 km |
| `radius` | wszyscy w promieniu 60 km | 73 520 | 60 km |
| `multiscale` | 8 sąsiadów + 8 sąsiadów co 4 oczka | 46 728 | 134 km |

## 5. Uczenie i wybór modelu

- Strata GNN: MSE znormalizowanych przyrostów na całej siatce.
- Rollout: prognoza na +3h wraca na wejście bez odcinania gradientu,
  `L = L1 + λ·L2`. Wariant z rozgrzewką ma λ = 0 przez 5 epok.
- AdamW (`weight_decay=1e-4`), kosinusowe zmniejszanie `lr` do 5% wartości początkowej,
  obcinanie gradientu do normy 1, bfloat16 dla GNN.
- **Wybór epoki:** średnie znormalizowane RMSE 5 miast z +3h i +6h, na co piątym starcie z 2021.
  Wybór tylko po +3h faworyzowałby uczenie jednokrokowe.

| | `dev` (strojenie) | `thesis` (wynik końcowy) |
|---|---|---|
| Trening | 2019–2020 | 2018–2020 |
| Ocena | 2021 | 2022 |
| Epoki / early stopping | 25 / 8 | 60 / 12 |
| Startów na epokę (LSTM i GNN) | 2048 z 5832 | 3072 z 8752 |
| Seedy | 1 | 3 (XGBoost: 1) |

**Zasada:** parametry wybieramy tylko na roku 2021. Rok 2022 służy wyłącznie do oceny końcowej.

## 6. Metryki

- RMSE, MAE i bias w K, hPa i m/s, łącznie dla 5 miast oraz osobno dla każdego.
- Skill = 1 − RMSE modelu / RMSE odniesienia, względem obu persistence.
- Istotność w `dev`: parowany bootstrap blokowy różnicy RMSE, bloki 7-dniowe, 2000 losowań,
  95% CI. Bloki są potrzebne, bo sąsiednie prognozy są silnie skorelowane.

## 7. Wyniki strojenia (`dev`, 2021, 2904 starty, seed 42)

### RMSE na 5 miastach

| Model | t2m [K] +3/+6/+12/+24h | msl [hPa] | u10 [m/s] | v10 [m/s] |
|---|---|---|---|---|
| Persistence | 2,32 / 3,99 / 5,44 / 3,04 | 1,14 / 2,09 / 3,71 / 6,12 | 1,09 / 1,64 / 2,30 / 2,93 | 1,07 / 1,58 / 2,16 / 2,66 |
| Persistence dobowe | 3,03 / 3,03 / 3,03 / 3,04 | 6,12 / 6,12 / 6,12 / 6,12 | 2,93 / 2,93 / 2,93 / 2,93 | 2,66 / 2,66 / 2,66 / 2,66 |
| LSTM | 1,08 / 1,61 / 2,18 / 2,58 | 0,67 / 1,29 / 2,69 / 5,10 | 0,99 / 1,42 / 1,94 / 2,42 | 0,96 / 1,38 / 1,82 / 2,19 |
| XGBoost | 1,01 / 1,49 / **1,98** / **2,40** | 0,60 / 1,12 / 2,27 / 4,71 | 0,83 / 1,15 / 1,60 / 2,26 | 0,81 / 1,11 / 1,50 / 1,99 |
| GNN, graf `8` | 1,01 / 1,60 / 2,24 / 2,77 | 0,52 / 0,95 / 2,02 / 4,69 | 0,78 / 1,11 / 1,62 / 2,36 | 0,73 / 1,03 / 1,54 / 2,34 |
| GNN, graf `8`, `lr=5e-4` | 1,01 / 1,60 / 2,24 / 2,81 | 0,54 / 1,00 / 2,13 / 4,57 | 0,81 / 1,17 / 1,70 / 2,37 | 0,77 / 1,09 / 1,55 / 2,21 |
| GNN, graf `8`, `hidden=128` | 0,99 / 1,57 / 2,20 / 2,78 | 0,52 / 0,94 / 2,03 / 4,94 | 0,75 / 1,06 / 1,56 / 2,31 | 0,72 / 1,02 / 1,57 / 2,45 |
| **GNN, graf `multiscale`** | **0,95** / 1,51 / 2,14 / 2,68 | **0,49 / 0,87 / 1,77 / 3,82** | **0,70 / 0,96 / 1,38 / 2,08** | **0,69 / 0,93 / 1,30 / 1,91** |
| `multiscale`, `lr=2e-3` | 0,95 / 1,51 / 2,13 / 2,64 | 0,49 / 0,87 / 1,76 / 3,79 | 0,69 / 0,94 / 1,36 / 2,10 | 0,68 / 0,92 / 1,29 / 1,92 |
| `multiscale`, rollout λ=0,5 | 0,99 / 1,55 / 2,15 / 2,67 | 0,49 / 0,85 / 1,71 / 3,73 | 0,73 / 0,99 / 1,39 / 2,06 | 0,72 / 0,96 / 1,31 / 1,90 |
| `multiscale`, rollout λ=1 | 1,00 / 1,55 / 2,13 / 2,62 | 0,50 / 0,86 / 1,71 / 3,75 | 0,74 / 0,99 / 1,38 / 2,06 | 0,72 / 0,96 / 1,30 / 1,89 |
| `multiscale`, rollout λ=1 z rozgrzewką | 0,99 / 1,53 / 2,11 / 2,63 | 0,50 / 0,87 / 1,73 / 3,75 | 0,73 / 0,98 / 1,37 / 2,06 | 0,71 / 0,94 / 1,29 / 1,86 |
| `multiscale`, rollout λ=1 z rozgrzewką, `lr=2e-3` | 0,99 / 1,53 / 2,10 / 2,58 | 0,49 / 0,86 / 1,71 / 3,73 | 0,72 / 0,96 / 1,34 / 2,05 | 0,71 / 0,94 / 1,28 / 1,85 |

Pogrubienia dotyczą porównania modeli przy `lr=1e-3` i uczeniu jednokrokowym (pierwszy etap
strojenia). Przy `t2m` +6h XGBoost (1,49) i `multiscale` (1,51) są nierozróżnialne.

### Decyzje

| Parametr | Sprawdzone | Wybór | Podstawa (zmiana RMSE, 95% CI) |
|---|---|---|---|
| Graf | `8`, `multiscale` | **`multiscale`** | Lepszy o 3–19%. CI obejmuje zero tylko dla `t2m` +24h: −3,4% [−6,7; +0,2]. |
| `hidden` | 64, 128 | **64** | 128: przy +3h i +6h lepiej o 1–4%, przy +24h gorzej dla `msl` +5,5% [+2,6; +7,6] i `v10` +4,5% [+3,0; +6,1]. Epoka 2x dłuższa. |
| `lr` | 5e-4, 1e-3, 2e-3 | **2e-3** | 5e-4 (graf `8`): gorzej o 4–6% dla `msl`, `u10`, `v10` przy +3h i +6h. 2e-3 (`multiscale`): średnio lepiej o ok. 1% do +12h, przy +24h bez istotnej różnicy. Z rolloutem 2e-3 też jest lepsze: średnio o 0,7–1,1% na każdym horyzoncie. Wynik wyboru epoki: 1-step 0,4762 wobec 0,4826, rollout 0,4884 wobec 0,4931. |
| `batch_size` | 16, 24 (tylko czas) | **16** | Epoka rolloutu w `thesis`: 93 s wobec 94 s, pamięć 10,6 GB wobec 15,6 GB. Większy batch nie przyspiesza. |
| Rollout | λ=0,5; λ=1; λ=1 z rozgrzewką | **λ=1 z rozgrzewką** | Najlepszy wynik wyboru epoki wśród rolloutów (0,4931 wobec 0,4944 i 0,4969). Względem λ=1 bez rozgrzewki średnio −1,0% przy +3h i +6h, dalej bez istotnej różnicy. |

`hidden` porównano na grafie `8` i przeniesiono na `multiscale` bez powtarzania.

### Rollout względem uczenia jednokrokowego (wstępnie, jeden seed)

**Przy ostatecznych ustawieniach (`lr=2e-3` dla obu stron), λ=1 z rozgrzewką**, zmiana RMSE w %
[95% CI]:

| Horyzont | t2m | msl | u10 | v10 | Średnio |
|---|---|---|---|---|---|
| +3h | +4,2 [+3,4; +4,9] | +1,0 [+0,2; +1,8] | +4,1 [+3,4; +4,8] | +4,0 [+3,4; +4,6] | +3,5 [+3,1; +3,8] |
| +6h | +1,1 [+0,3; +1,9] | −0,9 [−1,9; +0,2] | +2,0 [+1,1; +2,8] | +1,9 [+1,1; +2,7] | +1,2 [+0,7; +1,7] |
| +12h | −1,4 [−2,3; −0,4] | −2,4 [−3,4; −1,5] | −1,4 [−2,4; −0,2] | −0,7 [−2,0; +0,6] | −1,4 [−2,0; −0,9] |
| +24h | −2,0 [−3,3; −0,9] | −1,4 [−2,5; −0,5] | −2,2 [−3,6; −0,9] | −3,3 [−5,0; −1,7] | −2,3 [−3,0; −1,6] |

Wcześniejsze porównanie wariantów przy `lr=1e-3`. Zmiana RMSE w % [95% CI], ten sam graf `multiscale`. „Średnio” to średnia po
zmiennych RMSE podzielonego przez RMSE persistence.

| Horyzont | λ=0,5 średnio | λ=1 średnio | λ=1 z rozgrzewką średnio |
|---|---|---|---|
| +3h | +3,3 [+2,9; +3,7] | +4,3 [+3,8; +4,9] | +3,3 [+3,0; +3,6] |
| +6h | +1,7 [+1,2; +2,2] | +2,0 [+1,4; +2,6] | +1,0 [+0,6; +1,4] |
| +12h | −0,4 [−1,2; +0,4] | −0,8 [−1,7; +0,1] | −1,3 [−1,8; −0,8] |
| +24h | −0,9 [−2,1; +0,2] | −1,5 [−2,6; −0,3] | −1,7 [−2,3; −1,1] |

λ=1 z rozgrzewką, osobno dla zmiennych:

| Horyzont | t2m | msl | u10 | v10 |
|---|---|---|---|---|
| +3h | +4,5 [+3,8; +5,1] | +1,5 [+0,8; +2,2] | +3,6 [+3,0; +4,1] | +3,5 [+2,9; +4,0] |
| +6h | +1,3 [+0,6; +2,0] | −0,7 [−1,7; +0,2] | +1,7 [+1,1; +2,3] | +1,3 [+0,6; +2,1] |
| +12h | −1,6 [−2,5; −0,7] | −2,4 [−3,4; −1,4] | −0,6 [−1,6; +0,4] | −0,9 [−2,0; +0,2] |
| +24h | −1,9 [−2,9; −0,8] | −1,7 [−2,8; −0,7] | −0,9 [−2,0; +0,3] | −2,3 [−3,8; −0,7] |

- Rollout **pogarsza prognozę na +3h i +6h, a lekko poprawia ją na +12h i +24h**. Hipoteza
  potwierdza się więc na razie tylko dla dłuższych horyzontów.
- Pogorszenie na +6h jest nieoczywiste, bo ten krok jest wprost w funkcji straty. Możliwe
  wyjaśnienie: przy 25 epokach rollout jest dalej od zbieżności. Rozstrzygnie to `thesis`.
- Zysk 1–3% jest mały i może być porównywalny z rozrzutem między seedami, którego nie znamy.
- Rollout nie usuwa zawyżania `t2m`: bias przy +24h to +0,51 K wobec +0,43 K bez rolloutu
  (`lr=2e-3`).
- Rollout ma ok. 1,8x dłuższą epokę (66 s wobec 37 s), więc przy tym samym czasie obliczeń model
  jednokrokowy mógłby trenować dłużej.

### GNN `multiscale` 1-step, `lr=1e-3`, względem XGBoosta (zmiana RMSE w %, 95% CI)

| Horyzont | t2m | msl | u10 | v10 |
|---|---|---|---|---|
| +3h | −6,0 [−8,1; −3,9] | −18,1 [−20,6; −15,3] | −16,0 [−18,3; −13,6] | −14,8 [−17,1; −12,7] |
| +6h | +1,2 [−1,9; +4,4] | −22,1 [−25,0; −19,0] | −16,5 [−18,9; −14,1] | −15,8 [−18,4; −13,3] |
| +12h | +8,5 [+3,3; +13,8] | −21,7 [−25,5; −17,9] | −13,6 [−15,4; −11,6] | −13,7 [−16,8; −10,4] |
| +24h | +11,6 [+5,6; +18,1] | −19,0 [−23,1; −14,6] | −7,9 [−10,7; −5,2] | −4,1 [−7,4; −0,6] |

### Obserwacje do omówienia

- **Zasięg grafu.** W kierunku wschód–zachód oczko ma ok. 17 km, więc 5 warstw grafu `8` sięga
  ok. 85 km, a `multiscale` ok. 340 km. Front o prędkości 35–50 km/h pokonuje w 3h 105–150 km.
  Zgadza się to z przewagą `multiscale`, przy tej samej liczbie parametrów, ale jej nie dowodzi:
  graf ma też prawie 2x więcej krawędzi.
- **Temperatura.** Od +12h XGBoost jest lepszy. GNN stopniowo zawyża `t2m`: bias +0,05 K przy
  +3h i +0,59 K przy +24h.
- **LSTM** wyraźnie przegrywa w ciśnieniu i wietrze przy +3h i +6h, a w temperaturze jest blisko
  pozostałych. Sugeruje to, że temperaturę w dużej mierze wyjaśnia lokalna historia i cykl dobowy.
- **Persistence dobowe** jest dla `t2m` dużo mocniejsze niż zwykłe przy +6h i +12h, więc samo
  zwykłe persistence zawyżałoby ocenę modeli.
- Najlepszą epoką każdego GNN była 24. lub 25. z 25, więc przy dłuższym treningu możliwa jest poprawa.

### Koszt (Colab, L4)

| Bieg `dev` | Czas treningu |
|---|---|
| XGBoost (16 modeli) | 29,7 min |
| LSTM | 0,1 min |
| GNN `8` / `8` z `hidden=128` / `multiscale` | 8,4 / 16,6 / 15,4 min |
| GNN `multiscale` z rolloutem, bez rozgrzewki / z rozgrzewką | 27,5 / 25,1 min |

## 8. Ograniczenia

- Strojenie na jednym seedzie. CI obejmuje zmienność pogody, ale nie losowość uczenia.
- Rok 2021 służył też do early stoppingu, więc wyniki `dev` są lekko optymistyczne.
- XGBoost i LSTM nie były strojone, a GNN tak. Trzeba to zaznaczyć przy porównaniu.
- XGBoost i LSTM mają osobne wyjście na każdy horyzont, a GNN dochodzi do niego krok po kroku.
  XGBoost i LSTM widzą 24h historii (XGBoost tylko w miastach), GNN dwa ostatnie stany.
- Brak warunków brzegowych. Gdynia leży 165 km od północnej krawędzi obszaru, a zachodnia krawędź
  809–1090 km od miast, więc przy +24h część błędu pochodzi spoza domeny.
- ERA5 to reanaliza. Wyniki mówią o zgodności z ERA5, nie z pomiarami stacji.
- Tylko zmienne powierzchniowe, bez poziomów ciśnienia.

## 9. Do uzupełnienia

- [x] `dev`, graf `multiscale`: trzy warianty rolloutu oraz `lr=2e-3` dla 1-step.
- [x] `dev`: rollout λ=1 z rozgrzewką przy `lr=2e-3`. Reguła ustalona przed biegiem: wynik
      wyboru epoki poniżej 0,4931 oznacza `lr=2e-3` dla obu stron hipotezy. Wynik: 0,4884.
- **Strojenie zakończone.** Ustawień nie zmieniamy po zobaczeniu wyników z 2022.
- [ ] `thesis` 2022: benchmark, hipoteza, ablacja grafu (średnia ± odchylenie z 3 seedów).
- [ ] Wersje bibliotek z sesji Colab.

## 10. Gdzie są źródła liczb

- Biegi: `_results/dev_3h_*` (`config.json`, `metrics.json`, `history.csv`, `predictions.npz`).
- Tabele i wykresy: `_results/summary_dev_3h/`.
- Logi: `notebooks/02_strojenie_dev.ipynb`.
- Przedziały ufności policzono jednorazowo z `predictions.npz`; tej analizy nie ma jeszcze w `src/`.
