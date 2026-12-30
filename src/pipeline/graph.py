"""Static graph topology builders for GNN adapters."""

from __future__ import annotations

import math

import numpy as np
import torch


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def build_grid_edge_index(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    mode: str = '8',
    radius_km: float | None = None,
) -> torch.Tensor:
    """
    Build undirected edge_index for a regular lat/lon grid.

    mode='8': 8-connected spatial neighbors on the grid.
    mode='radius': connect pairs within radius_km (Haversine).
    """
    n_lat = len(latitudes)
    n_lon = len(longitudes)

    node_coords = []
    for lat in latitudes:
        for lon in longitudes:
            node_coords.append((float(lat), float(lon)))

    edges: set[tuple[int, int]] = set()

    if mode == '8':
        neighbor_offsets = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1),
        ]
        for i_lat in range(n_lat):
            for i_lon in range(n_lon):
                src = i_lat * n_lon + i_lon
                for d_lat, d_lon in neighbor_offsets:
                    j_lat, j_lon = i_lat + d_lat, i_lon + d_lon
                    if 0 <= j_lat < n_lat and 0 <= j_lon < n_lon:
                        dst = j_lat * n_lon + j_lon
                        edges.add((src, dst))
                        edges.add((dst, src))
    elif mode == 'radius':
        if radius_km is None:
            raise ValueError('radius_km is required when mode="radius".')
        for src in range(n_nodes):
            lat1, lon1 = node_coords[src]
            for dst in range(src + 1, n_nodes):
                lat2, lon2 = node_coords[dst]
                if haversine_km(lat1, lon1, lat2, lon2) <= radius_km:
                    edges.add((src, dst))
                    edges.add((dst, src))
    else:
        raise ValueError(f'Unsupported graph mode: {mode}')

    if not edges:
        raise RuntimeError('Graph construction produced zero edges.')

    edge_index = torch.tensor(list(edges), dtype=torch.long).t().contiguous()
    return edge_index
