"""Base adapter interface for model-specific dataset views."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.pipeline.core import ERA5DataCore


class BaseDatasetAdapter(ABC):
    """Common interface for adapters reading from ERA5DataCore."""

    def __init__(self, core: ERA5DataCore) -> None:
        self.core = core

    @abstractmethod
    def build(self, years: list[int], *args: Any, **kwargs: Any) -> Any:
        """Build model-specific dataset objects."""
