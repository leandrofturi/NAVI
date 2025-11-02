from typing import Optional
from pathlib import Path
import math
import numpy as np
from tiatoolbox.wsicore.wsireader import WSIReader
from skimage.transform import resize
from .SlideReader import SlideReader


class TIAToolboxReader(SlideReader):
    def __init__(self, path: Path | str, **kwargs: any):
        super().__init__(path)
        self._mask_reader = None

    def load(self):
        print("carregando slide...", end=" ")
        self._slide = WSIReader.open(self._path)
        print("done!")

        self.info.update({
            "level_count": self._slide.info.level_count,
            "level_dimensions": self._slide.info.level_dimensions,
            "level_downsamples": self._slide.info.level_downsamples,
            "level_bounds": [(0, 0)] * self._slide.info.level_count
        })

    def _norm_tile_grid(
        self, region: tuple[int, int, int, int], down: float,
        limit: tuple[int, int] | None = None
    ):

        # down = down if down >= 1.0 else (1.0 / down)
        (x, y, w, h) = region
        x0, y0 = int(round(x * down)), int(round(y * down))
        w0, h0 = int(round(w * down)), int(round(h * down))
        if limit is not None:
            w0 = min(int(limit[0]), max(1, w0))
            h0 = min(int(limit[1]), max(1, h0))
        return (x0, y0, w0, h0)

    def _apply_mask_reader(
        self, rects: list[tuple[int, int, int, int]], level_mask: int,
        fixed_grid: bool = False
    ):
        print("aplicando tissue mask...", end=" ")
        kept = []
        pos_arr = []
        for (x, y, w, h) in rects:
            # coords nível de varredura -> nível level (baseline)
            w0 = max(1, w)
            h0 = max(1, h)
            m_arr = self._mask_reader.read_region((x, y), level_mask, (w0, h0))
            pos = (m_arr > 0).mean()
            pos_arr.append(pos)
            if pos >= self.tissue_thresh:
                kept.append((x, y, w, h))
            elif fixed_grid:
                kept.append(None)
        print("done!")

        n_kept = sum(x is not None for x in kept)
        print(f"{n_kept} tiles of {len(rects)}")

        if n_kept == 0:
            print("tissue mask vazia (Otsu nao detectou tecido).")
            print(f"({min(pos_arr):.3f}, {(sum(pos_arr) / len(pos_arr)):.3f}, "
                  f"{max(pos_arr):.3f}) < {self.tissue_thresh}")
            return rects
        return kept

    def get_tile_grid_fixed(
        self, nx: int, ny: int, level: int,
        limit: tuple[int, int] | None = None
    ) -> list[tuple[int, int, int, int]]:
        # Divide o nível de varredura em nx x ny células exatas (sem
        # faltar/duplicar)
        print("gerando tiles...", end=" ")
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
        print("done!")

        if self._mask_reader is not None:
            rects = self._apply_mask_reader(rects, level, fixed_grid=True)

        return rects

    def get_tile_grid(
        self, tile_size: int, level: int, stride: Optional[int],
        limit: tuple[int, int] | None = None
    ) -> list[tuple[int, int, int, int]]:
        # Gera lista de retângulos (x, y, w, h) que cobrem o nível de varredura
        print("gerando tiles...", end=" ")
        level_w, level_h = self.level_dimensions[level]
        stride = stride or tile_size
        down = float(self.level_downsamples[level])

        xs = list(range(0, level_w, stride))
        ys = list(range(0, level_h, stride))
        rects = []
        for y in ys:
            for x in xs:
                w = (
                    tile_size if x + tile_size <= level_w
                    else max(1, level_w - x)
                )
                h = (
                    tile_size if y + tile_size <= level_h
                    else max(1, level_h - y)
                )
                rects.append(self._norm_tile_grid((x, y, w, h), down, limit))
        print("done!")

        if self._mask_reader is not None:
            rects = self._apply_mask_reader(rects, level)

        return rects

    def get_tile_grid_annotation_geojson(
        self, anno_path: Path | str, rects: list[tuple[int, int, int, int]],
        thresh: float = 0.8
    ) -> dict[int, any] | None:
        return None

    def read_region(
        self, region: tuple[int, int, int, int], level: int,
    ) -> np.ndarray:
        return self._slide.read_region(
            (region[0], region[1]), level, (region[2], region[3])
        )

    def tissue_mask(self, **masker_kwargs: dict) -> any:
        print("carregando tissue mask...", end=" ")
        self.tissue_thresh = float(masker_kwargs.get("tissue_thresh", 0.6))
        # 4k
        self._tissue_max_side = int(masker_kwargs.get("tissue_max_side", 3840))

        try:
            level0_w, level0_h = self._slide.info.level_dimensions[0]
            level0_mpp = self._slide.info.mpp[0]
            res = level0_mpp * (
                max(level0_w, level0_h) / self._tissue_max_side
            )

            self._mask_reader = self._slide.tissue_mask(
                masker_kwargs.get("method", "otsu"),
                masker_kwargs.get("resolution", res),
                masker_kwargs.get("units", "mpp")
            )
            self._tissue_resolution = res
            self._tissue_units = "mpp"

        except ValueError:
            self._mask_reader = self._slide.tissue_mask(
                masker_kwargs.get("method", "otsu"),
                masker_kwargs.get("resolution", 0),
                masker_kwargs.get("units", "level")
            )
            self._tissue_resolution = 0
            self._tissue_units = "level"

        print("done!")
        return self._mask_reader

    def get_tissue_mask(self) -> np.ndarray | None:
        if self._mask_reader is not None:
            return self._mask_reader.slide_thumbnail(
                resolution=self._tissue_resolution, units=self._tissue_units
            ).astype(np.uint8)
        else:
            return None

    def slide_thumbnail(self, max_side: int = 1024) -> np.ndarray:
        print("gerando thumbnail...", end=" ")
        level0_w, level0_h = self._slide.info.level_dimensions[0]

        thumb_np = None
        try:
            level0_mpp = self._slide.info.mpp[0]
            res = level0_mpp * (max(level0_w, level0_h) / max_side)
            thumb_np = self._slide.slide_thumbnail(resolution=res, units="mpp")

        except Exception:
            scale = max_side / max(level0_w, level0_h)
            size = (
                max(1, int(level0_h * scale)),
                max(1, int(level0_w * scale)),
                3
            )

            thumb_np = self._slide.slide_thumbnail(units="level", resolution=0)
            thumb_np.shape
            thumb_np = resize(thumb_np, size, anti_aliasing=True)
            thumb_np = (thumb_np * 255).astype(np.uint8)

        print("done!")
        return thumb_np
