"""Resolve ERA5 grid points nearest to target cities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CityGridPoint:
    key: str
    name: str
    target_lat: float
    target_lon: float
    grid_lat: float
    grid_lon: float
    lat_idx: int
    lon_idx: int

    def flat_index_for(self, n_lon: int) -> int:
        return self.lat_idx * n_lon + self.lon_idx


def resolve_city_grid_points(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    cities: dict[str, dict[str, float | str]],
) -> list[CityGridPoint]:
    """
    Map each city to the nearest ERA5 0.25° grid cell in the loaded dataset.

    cities format: {'krakow': {'name': 'Kraków', 'lat': 50.06, 'lon': 19.94}, ...}
    """
    lats = np.asarray(latitudes, dtype=np.float64)
    lons = np.asarray(longitudes, dtype=np.float64)
    points: list[CityGridPoint] = []

    for key, meta in cities.items():
        target_lat = float(meta['lat'])
        target_lon = float(meta['lon'])
        name = str(meta.get('name', key))

        lat_idx = int(np.argmin(np.abs(lats - target_lat)))
        lon_idx = int(np.argmin(np.abs(lons - target_lon)))

        points.append(
            CityGridPoint(
                key=key,
                name=name,
                target_lat=target_lat,
                target_lon=target_lon,
                grid_lat=float(lats[lat_idx]),
                grid_lon=float(lons[lon_idx]),
                lat_idx=lat_idx,
                lon_idx=lon_idx,
            )
        )

    return points
