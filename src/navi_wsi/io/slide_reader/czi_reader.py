from typing import Optional
from pathlib import Path
import math
import json
import numpy as np
from shapely.geometry import shape, box
from shapely.strtree import STRtree
from collections import defaultdict
from aicspylibczi import CziFile
from tiatoolbox.tools.tissuemask import OtsuTissueMasker
from .SlideReader import SlideReader


class CziReader(SlideReader):
    def __init__(self, path: Path | str, **kwargs: any):
        super().__init__(path)
        self._C = kwargs.get("C", 0)
        self._S = kwargs.get("S", 0)
        self._virtual_level_target_min = int(
            kwargs.get("virtual_level_target_min", 1024)
        )
        self._mask_reader = None

    def load(self):
        print("carregando slide...", end=" ", flush=True)
        self._czi = CziFile(self._path)
        self._dims = self._czi.get_dims_shape()

        if 'R' in self._czi.dims:
            print("piramide nativa (dimensao R)")

        else:
            # Sem R: "níveis virtuais" por potências de 2 (igual deep zoom)
            # pare quando um dos lados ficar pequeno (<= 1024 px)
            target_min = self._virtual_level_target_min
            bbox = self._czi.get_scene_bounding_box(self._S)
            downs = [1]
            while max(bbox.w / downs[-1], bbox.h / downs[-1]) > target_min:
                downs.append(downs[-1] * 2)

            level_downsamples = downs
            level_dimensions = [
                (math.ceil(bbox.w / d), math.ceil(bbox.h / d)) for d in downs
            ]
            level_count = len(downs)
        print("done!")

        self.info.update({
            "level_count": level_count,
            "level_dimensions": level_dimensions,
            "level_downsamples": level_downsamples,
            "level_bounds": [(bbox.x, bbox.y)] * level_count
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
        print("aplicando tissue mask...", end=" ", flush=True)
        kept = []
        pos_arr = []
        for (x, y, w, h) in rects:
            # coords nível de varredura -> nível level (baseline)
            w0 = max(1, w)
            h0 = max(1, h)
            m_arr = self._tissue_mask_read_region((x, y), level_mask, (w0, h0))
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
        print("gerando tiles...", end=" ", flush=True)
        down = float(self.level_downsamples[level])

        bbox = self._czi.get_mosaic_scene_bounding_box(self._S)
        x_min = bbox.x
        y_min = bbox.y
        x_max = bbox.x + bbox.w
        y_max = bbox.y + bbox.h

        xs = (
            [int(math.floor(x_min + i * bbox.w / nx)) for i in range(nx)] +
            [int(x_max)]
        )
        ys = (
            [int(math.floor(y_min + j * bbox.h / ny)) for j in range(ny)] +
            [int(y_max)]
        )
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
        print("gerando tiles...", end=" ", flush=True)
        stride = stride or tile_size
        down = float(self.level_downsamples[level])

        bbox = self._czi.get_mosaic_scene_bounding_box(self._S)
        x_min = bbox.x
        y_min = bbox.y
        x_max = bbox.x + bbox.w
        y_max = bbox.y + bbox.h

        xs = list(range(int(x_min), int(x_max), stride))
        ys = list(range(int(y_min), int(y_max), stride))
        rects = []
        for y in ys:
            for x in xs:
                w = (
                    tile_size if x + tile_size <= x_max
                    else max(1, int(x_max - x))
                )
                h = (
                    tile_size if y + tile_size <= y_max
                    else max(1, int(y_max - y))
                )
                rects.append(self._norm_tile_grid((x, y, w, h), down, limit))
        print("done!")

        if self._mask_reader is not None:
            rects = self._apply_mask_reader(rects, level)

        return rects

    def get_tile_grid_annotation_geojson(
        self, geojson_path: Path | str, rects: list[tuple[int, int, int, int]],
        thresh: float = 0.5
    ) -> dict[int, any]:
        print(f"carregando '{Path(geojson_path).name}'...", end=" ",
              flush=True)
        with open(geojson_path, "r") as f:
            gj = json.load(f)

        geoms = []
        labels = []
        for feat in gj.get("features", []):
            g = shape(feat["geometry"])
            props = feat.get("properties", {}) or {}
            lab = (
                props.get("label") or props.get("class") or props.get("type")
                or props.get("objectType") or "unlabeled"
            )
            geoms.append(g)
            labels.append(lab)

        if len(geoms) == 0:
            return {}

        # agrupar por label e fazer união
        by_label = defaultdict(list)
        for g, lab in zip(geoms, labels):
            by_label[lab].append(g)

        label_union = {}
        for lab, gs in by_label.items():
            u = gs[0]
            for g in gs[1:]:
                u = u.union(g)
            label_union[lab] = u

        tree = STRtree(list(label_union.values()))
        union_geoms = list(label_union.values())
        union_labels = list(label_union.keys())

        def label_for_roi(x, y, w, h, thresh=thresh):
            roi_poly = box(x, y, x + w, y + h)
            roi_area = roi_poly.area
            if roi_area == 0:
                return None, 0.0

            # candidatos por bounding-box
            cand_idxs = tree.query(roi_poly)

            best_label = None
            best_frac = 0.0
            for idx in cand_idxs:
                g = union_geoms[idx]
                inter_area = g.intersection(roi_poly).area
                frac = inter_area / roi_area
                if frac > best_frac:
                    best_frac = frac
                    best_label = union_labels[idx]

            if best_frac >= thresh:
                return best_label, best_frac
            return None, best_frac

        bbox = self._czi.get_mosaic_scene_bounding_box(self._S)
        x_min = bbox.x
        y_min = bbox.y
        results = {}
        for i, _rect in enumerate(rects):
            if _rect is None:
                continue
            x, y, w, h = _rect
            lab, frac = label_for_roi(x - x_min, y - y_min, w, h)
            if lab:
                results[i] = {
                    "roi": (x, y, w, h),
                    "label": lab,
                    "coverage": frac
                }
        print("done!")
        print(f"{len(results)} rois of {len(rects)}")

        return results

    def read_region(
        self, region: tuple[int, int, int, int], level: int,
    ) -> np.ndarray:
        img = self._czi.read_mosaic(region, scale_factor=1.0, C=self._C)
        img = np.squeeze(img)
        return img

    def _tissue_mask_read_region(
        self, location: tuple[int, int], level: int, size: tuple[int, int]
    ) -> np.ndarray:
        x, y = location
        w, h = size
        level_x, level_y = self.info["level_bounds"][level]

        xd = int(round((x - level_x) * self._tissue_scale_factor))
        yd = int(round((y - level_y) * self._tissue_scale_factor))
        wd = max(1, int(round(w * self._tissue_scale_factor)))
        hd = max(1, int(round(h * self._tissue_scale_factor)))

        H, W = self._mask_reader.shape
        x1, y1 = np.clip([xd, yd], [0, 0], [W, H])
        x2, y2 = np.clip([xd + wd, yd + hd], [0, 0], [W, H])

        region = self._mask_reader[y1:y2, x1:x2]
        return ((~region).astype(np.uint8) * 255)  # checar

    def tissue_mask(self, **masker_kwargs: dict) -> any:
        print("carregando tissue mask...", end=" ", flush=True)
        self.tissue_thresh = float(masker_kwargs.get("tissue_thresh", 0.6))
        # 4k
        self._tissue_max_side = int(masker_kwargs.get("tissue_max_side", 3840))

        ti = self._czi.get_mosaic_scene_bounding_box(self._S)
        self._tissue_scale_factor = self._tissue_max_side / max(ti.w, ti.h)

        masker = OtsuTissueMasker()
        thumbnail = self.slide_thumbnail(scale=self._tissue_scale_factor)
        self._mask_reader = masker.fit_transform([thumbnail])[0]
        print("done!")

        return self._mask_reader

    def get_tissue_mask(self) -> np.ndarray | None:
        return self._mask_reader

    def slide_thumbnail(
        self, max_side: int = 1024, scale: float | None = None
    ) -> np.ndarray:
        print("gerando thumbnail...", end=" ", flush=True)
        ti = self._czi.get_mosaic_scene_bounding_box(self._S)
        if scale is None:
            scale = max_side / max(ti.w, ti.h)

        img = self._czi.read_mosaic(
            region=(ti.x, ti.y, ti.w, ti.h), scale_factor=scale, C=self._C
        )
        img = np.squeeze(img)
        print("done!")

        return img
