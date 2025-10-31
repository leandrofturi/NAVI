from typing import Optional
from pathlib import Path
import math
import numpy as np
from tiatoolbox.wsicore.wsireader import WSIReader
from skimage.transform import resize
from .SlideReader import SlideReader


class TIAToolboxReader(SlideReader):
    def __init__(self, path: Path | str):
        super().__init__(path)
        self._mask_reader = None


    def load(self):
        self._slide = WSIReader.open(self._path)

        self.info.update({
            "level_count": self._slide.info.level_count,
            "level_dimensions": self._slide.info.level_dimensions,
            "level_downsamples": self._slide.info.level_downsamples
        })


    def _norm_tile_grid(
            self, region: tuple[int, int, int, int], down: float,
            limit: tuple[int,int] | None = None
        ):
        
        (x, y, w, h) = region
        x0, y0 = int(round(x * down)), int(round(y * down))
        w0, h0 = int(round(w * down)), int(round(h * down))
        if limit is not None:
            w0 = min(int(limit[0]), max(1, w0))
            h0 = min(int(limit[1]), max(1, h0))
        return (x0, y0, w0, h0)


    def _apply_mask_reader(
            self, rects: list[tuple[int,int,int,int]], level_mask: int, fixed_grid: bool = False
        ):
        kept = []
        for (x, y, w, h) in rects:
            # coords nível de varredura -> nível level (baseline)
            w0 = max(1, w); h0 = max(1, h)
            m_arr = self._mask_reader.read_region((x, y), level_mask, (w0, h0))
            pos = (m_arr > 0).mean()
            if pos >= self.tissue_thresh:
                kept.append((x, y, w, h))
            elif fixed_grid:
                kept.append(None)
        return kept or rects


    def get_tile_grid_fixed(
            self, nx: int, ny: int, level: int,
            limit: tuple[int,int] | None = None
        ) -> list[tuple[int,int,int,int]]:
        """Divide o nível de varredura em nx x ny células exatas (sem faltar/duplicar)"""
        level_w, level_h = self.level_dimensions[level]
        down = float(self.level_downsamples[level])

        xs = [int(math.floor(i * level_w / nx)) for i in range(nx)] + [level_w]
        ys = [int(math.floor(j * level_h / ny)) for j in range(ny)] + [level_h]
        rects = []
        for j in range(ny):
            for i in range(nx):
                x0, x1 = xs[i], xs[i+1]
                y0, y1 = ys[j], ys[j+1]
                w, h = max(1, x1 - x0), max(1, y1 - y0)
                rects.append(self._norm_tile_grid((x0, y0, w, h), down, limit))

        if self._mask_reader:
            rects = self._apply_mask_reader(rects, level, fixed_grid=True)

        return rects
    

    def get_tile_grid(
            self, tile_size: int, level: int, stride: Optional[int],
            limit: tuple[int,int] | None = None
        ) -> list[tuple[int,int,int,int]]:
        """Gera lista de retângulos (x, y, w, h) que cobrem o nível de varredura"""
        level_w, level_h = self.level_dimensions[level]
        stride = stride or tile_size
        down = float(self.level_downsamples[level])

        xs = list(range(0, level_w, stride))
        ys = list(range(0, level_h, stride))
        rects = []
        for y in ys:
            for x in xs:
                w = tile_size if x + tile_size <= level_w else max(1, level_w - x)
                h = tile_size if y + tile_size <= level_h else max(1, level_h - y)
                rects.append(self._norm_tile_grid((x, y, w, h), down, limit))

        if self._mask_reader:
            rects = self._apply_mask_reader(rects, level)

        return rects


    def read_region(
        self, region: tuple[int, int, int, int], level: int,
    ) -> np.ndarray:
        return self._slide.read_region(
            (region[0], region[1]), level, (region[2], region[3])
        )


    def tissue_mask(self, **masker_kwargs: dict) -> any:
        self.tissue_thresh = float(masker_kwargs.get("tissue_thresh", 0.6))
        try:
            self._mask_reader = self._slide.tissue_mask(
                masker_kwargs.get("method", "otsu"), 
                masker_kwargs.get("resolution", 1.25), 
                masker_kwargs.get("units", "power")
            )
        except ValueError:
            self._mask_reader = self._slide.tissue_mask(
                masker_kwargs.get("method", "otsu"), 
                masker_kwargs.get("resolution", 0), 
                masker_kwargs.get("units", "level")
            )
        return self._mask_reader


    def slide_thumbnail(self, max_side: int = 1024) -> np.ndarray:
        level0_w, level0_h = self._slide.info.level_dimensions[0]

        try:
            level0_mpp = self._slide.info.mpp[0]
            res = level0_mpp * (level0_w / max_side)
            thumb_np = self._slide.slide_thumbnail(resolution=res, units="mpp")

            return thumb_np

        except ValueError:
            scale = max_side / max(level0_w, level0_h)
            size = (max(1, int(level0_h * scale)), max(1, int(level0_w * scale)), 3)

            thumb_np = self._slide.slide_thumbnail(units="level", resolution=0)
            thumb_np.shape
            thumb_np = resize(thumb_np, size, anti_aliasing=True)
            thumb_np = (thumb_np * 255).astype('uint8')

            return thumb_np
