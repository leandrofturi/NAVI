import numpy as np
from aicspylibczi import CziFile
from .SlideReader import SlideReader
import math


class CziReader(SlideReader):
    def load(self):
        self._czi = CziFile(self._path)
        self._dims = self._czi.get_dims_shape()

        self._C = 0
        self._S = 0
        if 'R' in self._czi.dims:
            print("piramide nativa (dimensao R)")

        else:
            # Sem R: gere "níveis virtuais" por potências de 2 (igual deep zoom)
            # pare quando um dos lados ficar pequeno (<= 1024 px)
            target_min = 1024
            bbox = self._czi.get_scene_bounding_box(self._S)
            downs = [1]
            while max(bbox.w / downs[-1], bbox.h / downs[-1]) > target_min:
                downs.append(downs[-1] * 2)

            level_downsamples = downs
            level_dimensions = [
                (math.ceil(bbox.w / d), math.ceil(bbox.h / d)) for d in downs
            ]
            level_count = len(downs)
        
        self.info.update({
            "level_count": level_count,
            "level_dimensions": level_dimensions,
            "level_downsamples": level_downsamples
        })


    def read_region(
        self, region: tuple[int, int, int, int], level: int,
    ) -> np.ndarray:
        img = self._czi.read_mosaic(region, scale_factor=1.0, C=self._C)
        img = np.squeeze(img)
        return img


    def tissue_mask(self, *args: any, **kwargs: any) -> any:
        return None


    def slide_thumbnail(self, max_side: int = 1024) -> np.ndarray:
        ti = self._czi.get_all_mosaic_tile_bounding_boxes()
        scale = max_side / max(ti.w, ti.h)

        img = self._czi.read_mosaic(region=None, scale_factor=scale, C=self._C)
        img = np.squeeze(img)
        return img
