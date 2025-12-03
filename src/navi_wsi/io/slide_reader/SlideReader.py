from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional
import numpy as np


class SlideReader(ABC):
    def __init__(self, path: Path | str):
        self._path = path
        self.info = {}

    @abstractmethod
    def load(self):
        pass

    @abstractmethod
    def get_tile_grid_fixed(
        self, nx: int, ny: int, level: int,
        limit: tuple[int, int] | None = None
    ) -> list[tuple[int, int, int, int]]:
        pass

    @abstractmethod
    def get_tile_grid(
        self, tile_size: int, level: int, stride: Optional[int],
        limit: tuple[int, int] | None = None
    ) -> list[tuple[int, int, int, int]]:
        pass

    @abstractmethod
    def get_tile_grid_annotation_geojson(
        self, **kwargs: any
    ) -> dict[int, any] | None:
        pass

    @abstractmethod
    def read_region(
        self, region: tuple[int, int, int, int], level: int,
        size: tuple[int, int] | None = None
    ) -> np.ndarray:
        # (x,y,w,h)
        pass

    @abstractmethod
    def tissue_mask(self, **kwargs: any) -> any:
        pass

    @abstractmethod
    def get_tissue_mask(self) -> np.ndarray | None:
        pass

    @abstractmethod
    def is_valid_pos_mask(
        self, region: tuple[int, int, int, int], level: int
    ) -> bool:
        pass

    @abstractmethod
    def slide_thumbnail(self, **kwargs: any) -> any:
        pass

    @property
    def level_count(self):
        return self.info.get("level_count", 0)

    @property
    def level_dimensions(self):
        return self.info.get("level_dimensions", [])

    @property
    def level_bounds(self):
        return self.info.get("level_bounds", [])

    @property
    def level_downsamples(self):
        return self.info.get("level_downsamples", [])
