

ciekawe rzeczy do opisu w pracy:
- dane z IMGW vs ERA5 vs inne datasety
- jak zapewniono spójnosć i konsystencję w danych 
  - wziecie surowych i runowanie na nich NWP np EMCWF w formie interpolacji
  - 4D-var data assimilation
- problem Big Data - nowoczesne metody przetwarzania dużych zbiorów danych
  - zarr, dask, xarray kontra starsze metody pandas i numpy
  - opis dlaczego Copernicus API sprawiło mi tyle problemów i dlaczego nie warto go uzywac w kontekscie BigData
- wykluczenie szumu, czułości na zmiany warunków początkowych
  - liczenie błedu jako sumy dwóch predykcji z T_n, T_n+1
  - pokazanie tego na przykładzie prognozowania pogody
