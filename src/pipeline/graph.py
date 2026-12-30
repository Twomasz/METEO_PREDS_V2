"""Statyczny graf siatki lat/lon z geometrycznymi cechami krawędzi."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0
KM_PER_DEG = np.pi * EARTH_RADIUS_KM / 180.0
NEIGHBORS_8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
GRAPH_MODES = ('8', 'radius', 'multiscale', 'none')


def haversine_km(lat1, lon1, lat2, lon2):
    """Odległość po ortodromie; działa na skalarach i tablicach."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.subtract(lon2, lon1)) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _grid_edges(n_lat: int, n_lon: int, stride: int) -> np.ndarray:
    """Krawędzie do 8 sąsiadów oddalonych o `stride` oczek."""
    i, j = np.meshgrid(np.arange(n_lat), np.arange(n_lon), indexing='ij')
    out = []
    for di, dj in NEIGHBORS_8:
        ti, tj = i + di * stride, j + dj * stride
        ok = (ti >= 0) & (ti < n_lat) & (tj >= 0) & (tj < n_lon)
        out.append(np.stack([(i * n_lon + j)[ok], (ti * n_lon + tj)[ok]]))
    return np.concatenate(out, axis=1)


def build_grid_graph(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    mode: str = '8',
    radius_km: float = 60.0,
    long_stride: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Zwraca `(edge_index, edge_attr)` dla skierowanych krawędzi u -> v.

    edge_index: (2, E), wiersz 0 = nadawca u, wiersz 1 = odbiorca v.
    edge_attr:  (E, 3) = [dystans, przesunięcie na północ, przesunięcie na wschód],
                wszystko w km podzielone przez najdłuższą krawędź. Przesunięcie na wschód
                zawiera cos(szerokości), czyli zbieżność południków.

    Tryby: '8' (sąsiedzi), 'radius' (wszyscy w promieniu), 'multiscale' ('8' plus 8 sąsiadów
    co `long_stride` oczek), 'none' (bez krawędzi, do ablacji).
    """
    n_lat, n_lon = len(latitudes), len(longitudes)
    lat, lon = (a.ravel() for a in np.meshgrid(latitudes, longitudes, indexing='ij'))

    if mode == 'none':
        return np.empty((2, 0), dtype=np.int64), np.empty((0, 3), dtype=np.float32)
    if mode == '8':
        edges = _grid_edges(n_lat, n_lon, 1)
    elif mode == 'multiscale':
        if long_stride < 2:
            raise ValueError('long_stride musi być >= 2.')
        edges = np.concatenate(
            [_grid_edges(n_lat, n_lon, 1), _grid_edges(n_lat, n_lon, long_stride)], axis=1)
    elif mode == 'radius':
        dist = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
        np.fill_diagonal(dist, np.inf)
        edges = np.stack(np.nonzero(dist <= radius_km))
    else:
        raise ValueError(f'Nieznany tryb grafu: {mode!r}, dostępne: {GRAPH_MODES}.')
    if edges.shape[1] == 0:
        raise ValueError(f'Graf {mode!r} nie ma krawędzi (radius_km={radius_km}).')

    u, v = edges
    dist = haversine_km(lat[u], lon[u], lat[v], lon[v])
    north = (lat[v] - lat[u]) * KM_PER_DEG
    east = (lon[v] - lon[u]) * KM_PER_DEG * np.cos(np.radians((lat[u] + lat[v]) / 2))
    attr = np.stack([dist, north, east], axis=1) / dist.max()
    return edges.astype(np.int64), attr.astype(np.float32)
