# flake8: noqa
import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import matplotlib as mpl
mpl.use("Agg", force=True)

import gc
import math
from pathlib import Path
from typing import Iterable, Optional
from collections import deque
import numpy as np
import matplotlib as mpl
from PIL import Image
from skimage.transform import resize
import gymnasium as gym
from gymnasium import spaces
from navi_wsi.io.slide_reader import SlideReader
from navi_wsi.io.slide_reader import get_image_reader
from navi_wsi.utils import load_labels_csv, show_banner
from navi_wsi.rl.rewards import tile_tissue_fraction


class WSIObservationEnv(gym.Env):
    """
    Ambiente de navegação em WSI:
      - Observação: (N_tiles, 6) por slide (nível de varredura)
        feat = [meanR, meanG, meanB, x_norm, y_norm, visited]
      - Ação: índice do tile para "zoom" (nível 0) e atualização local
      - Recompensa:
         * "tissue"       -> fração de tecido (a cada passo)
         * "final_label"  -> +1 (label positivo) ou -1 no final (sem recompensa
                             por passo)
         * "mixed"        -> "tissue" por passo + bônus final de label
      - Término: max_steps ou se todos tiles foram visitados
    """

    metadata = {"render_modes": ["path"]}

    action_names = {
        0: "zoom_in",
        1: "zoom_out",
        2: "up",
        3: "down",
        4: "left",
        5: "right",
        6: "jump"
    }

    def __init__(
        self,
        wsi_paths: list[str],
        *,
        tile_size: int = 512,
        max_steps: float = 0.2,  # se <= 1, area do slide. > 1, iterações
        reward_mode: str = "tissue",  # "tissue" | "final_label" | "mixed"
        slide_sampling: str = "random",  # "random" | "sequential"
        labels_csv: str | None = None,  # caminho p/ CSV com slide_path,label
        positive_labels: Iterable[str] = ("1", "true", "pos", "positive"),
        initial_features: float | None = None,
        tissue_mask_only: bool = True,
        tissue_mask_kwargs: Optional[dict] = None,
        label_reward_positive: float = 1.0,
        label_reward_negative: float = -1.0,
        seed: int | None = None,
        auto_save_dir: str = "steps",  # alterar se vários workers
    ):
        super().__init__()
        show_banner()
        assert len(wsi_paths) > 0, "Forneça ao menos um arquivo wsi"
        self.wsi_paths = wsi_paths

        # config principal
        self.zoom_levels: list[int] = []
        self.level: int = 0
        self.x: int = 0
        self.y: int = 0
        self.tile_size: int = int(tile_size)

        # RNG
        self.np_rng = np.random.default_rng(seed)

        # visitacao
        self._max_steps = max_steps
        self.slide_sampling = slide_sampling
        self._seq_ptr = 0
        self._order = np.arange(len(self.wsi_paths))
        if slide_sampling == "sequential":
            self.np_rng.shuffle(self._order)
        self.auto_save_dir = auto_save_dir
        self.visited_region: list[tuple[int, int, int, int]] = []  # x, y, w, h
        self._tile_rewards: list[float] = []
        self._last_thumb = None  # cache do thumbnail usado no render

        # recompensa / rotulos
        assert reward_mode in {"tissue", "final_label", "mixed"}
        self.reward_mode = reward_mode
        self.initial_features = initial_features
        self.label_reward_positive = float(label_reward_positive)
        self.label_reward_negative = float(label_reward_negative)
        self.positive_labels = set(str(x).lower() for x in positive_labels)
        self.labels_map = load_labels_csv(labels_csv) if labels_csv else {}

        self.observation_space = spaces.Dict({
            "image": spaces.Box(
                low=0, high=255, shape=(tile_size, tile_size, 3),
                dtype=np.uint8
            ),
            "zoom": spaces.Discrete(8),  # max 8 niveis possiveis
            "coords": spaces.Box(low=0, high=1, shape=(2,), dtype=np.float32),
        })
        self.action_space = spaces.Discrete(7)  # mover + zoom in/out

        # estado dinamico
        self.slide: Optional[SlideReader] = None
        self.slide_idx = -1        
        self.features: Optional[np.ndarray] = None
        self.visited: Optional[np.ndarray] = None
        self.steps = 0
        self.current_label: Optional[str] = None

        # tissue mask
        self.tissue_mask_only = bool(tissue_mask_only)
        self.tissue_mask_kwargs = dict(tissue_mask_kwargs or {})

    def _label_for_path(self, path: str) -> Optional[str]:
        if not self.labels_map:
            return None
        return (
            self.labels_map.get(path) or
            self.labels_map.get(os.path.basename(path))
        )

    def _geojson_for_path(self, path: str) -> dict[int, any] | None:
        _path = Path(path)
        base = _path.with_suffix('')
        folder = _path.parent
        geojson_files = list(folder.glob(base.name + '*.geojson'))

        maps = {}
        for f in geojson_files:
            map = self.slide.get_tile_grid_annotation_geojson(f, self.visited_region)
            maps.update(map)
        return maps

    def _pick_slide_idx(self):
        if self.slide_sampling == "sequential":
            idx = int(self._order[self._seq_ptr])
            self._seq_ptr = (self._seq_ptr + 1) % len(self._order)
            if self._seq_ptr == 0:
                self.np_rng.shuffle(self._order)  # nova epoca
            return idx
        return int(self.np_rng.integers(0, len(self.wsi_paths)))

    def _open_random_slide(self):
        # escolhe e abre slide
        self.slide_idx = self._pick_slide_idx()
        path = self.wsi_paths[self.slide_idx]
        print("slide path:", path)
        self.slide = get_image_reader(path)
        self.slide.load()

        if self._max_steps <= 1:
            level0_w, level0_h = self.slide.level_dimensions[0]
            level0_size = float(level0_w * level0_h) / float(self.tile_size)
            self.max_steps = math.ceil(self._max_steps * level0_size)
        else:
            self.max_steps = int(self._max_steps)
        print("max steps:", self.max_steps)

        self.zoom_levels = list(reversed(range(self.slide.level_count)))
        print("levels:", self.zoom_levels)

        if self.tissue_mask_only:
            self._mask_reader = (
                self.slide.tissue_mask(**self.tissue_mask_kwargs)
            )

        # rotulo do episodio
        self.current_label = self._label_for_path(path)
        # checa existencia de geojson anotado
        self.geojson_rects_label = self._geojson_for_path(path)
    
    def _snap_to_nearby_tissue(
        self,
        x: int,
        y: int,
        level_mask: int,
        max_radius: int = 3,  # em quantos steps ao redor procurar
    ) -> tuple[int, int]:
        level0_w, level0_h = self.slide.level_dimensions[0]
        down = self.slide.level_downsamples[self.level]
        step = int(self.tile_size * down)

        w = int(min(level0_w, self.tile_size * down))
        h = int(min(level0_h, self.tile_size * down))

        if self.slide.is_valid_pos_mask((x, y, w, h), level_mask):
            return x, y

        for r in range(1, max_radius + 1):
            for dx in (-r, 0, r):
                for dy in (-r, 0, r):
                    nx = max(0, x + dx * step)
                    ny = max(0, y + dy * step)
                    if self.slide.is_valid_pos_mask((nx, ny, w, h), level_mask):
                        return nx, ny

        return x, y

    def _get_obs(self):
        level0_w, level0_h = self.slide.level_dimensions[0]
        down = self.slide.level_downsamples[self.level]

        wd = int(min(level0_w, self.tile_size * down))
        hd = int(min(level0_h, self.tile_size * down))
        region = (self.x, self.y, wd, hd)
        patch = self.slide.read_region(
            region, self.level, (self.tile_size, self.tile_size)
        )
        size = (self.tile_size, self.tile_size, 3)
        patch = resize(
            patch, size, anti_aliasing=True, preserve_range=True
        ).astype(np.uint8)

        return {"image": patch, "zoom": self.level, "coords": region}

    def reset(self, *, seed=None, options=None):
        print("\n" + "═" * 60)
        super().reset(seed=seed)

        if seed is not None:
            self.np_rng = np.random.default_rng(seed)

        if self.slide is not None:
            out_png = f"obs{self.slide_idx}_step{self.steps}.png"
            self.render(save_path=out_png)
            print(f"figura salva em: {out_png}")
            self.slide = None

        self._open_random_slide()
        self.level = self.zoom_levels[0]
        self.x = self.y = 0
        self.steps = 0
        self._last_thumb = None  # limpa cache de thumbnail

        if self._mask_reader is not None:
            thumb_np = self.slide.get_tissue_mask()
            coords = np.argwhere(thumb_np > self.slide.tissue_thresh)
            if len(coords) > 0:
                idx = np.lexsort((coords[:, 1], coords[:, 0]))
                ty, tx = coords[idx[len(coords) // 2]]
                thumb_h, thumb_w = thumb_np.shape[:2]
                (W0, H0) = self.slide.level_dimensions[0]
                self.x = int(tx * (W0 / thumb_w))
                self.y = int(ty * (H0 / thumb_h))

        print(f"coords inicial: ({self.x}, {self.y})")
        print(f"level inicial: {self.level}")

        self.visited_region = []
        self._tile_rewards = []

        obs = self._get_obs()
        info = {
            "slide_path": self.wsi_paths[self.slide_idx],
            "label": self.current_label,
            "annotation_label": self.geojson_rects_label.get(
                self.slide_idx, None
            )
        }
        return obs, info

    def sample(self):
        return self.action_space.sample()

    def step(self, action):
        terminated = False
        truncated = False
        reward = 0.0

        # mudar zoom
        if action == 0:  # zoom in
            i = self.zoom_levels.index(self.level)
            i = (i + 1) % len(self.zoom_levels)
            self.level = self.zoom_levels[i]
        elif action == 1:  # zoom out
            i = self.zoom_levels.index(self.level)
            i = (i - 1) % len(self.zoom_levels)
            self.level = self.zoom_levels[i]

        down = self.slide.level_downsamples[self.level]
        step_size = int(self.tile_size * down)

        # mover
        level_x, level_y = self.slide.level_bounds[self.level]
        level_w, level_h = self.slide.level_dimensions[self.level]
        if action == 2:   # up
            self.y = max(level_y, self.y - step_size)
        elif action == 3: # down
            self.y += step_size
        elif action == 4: # left
            self.x = max(level_x, self.x - step_size)
        elif action == 5: # right
            self.x += step_size
        elif action == 6: # jump
            self.x = int(self.np_rng.integers(level_x, level_x + level_w))
            self.y = int(self.np_rng.integers(level_y, level_y + level_h))

        nx, ny = self._snap_to_nearby_tissue(
            self.x, self.y, self.level
        )
        _snaped = self.x != nx or self.y != ny
        self.x, self.y = nx, ny

        obs = self._get_obs()
        if self.reward_mode in {"tissue", "mixed"}:
            if obs["coords"] in self.visited_region:
                # penaliza re-visita
                reward += -0.1
            else:
                step_reward = tile_tissue_fraction(obs["image"])
                reward += step_reward

        # por rótulo (se aplicavel)
        if terminated and self.reward_mode in {"final_label", "mixed"}:
            if self.current_label is not None:
                lbl_ok = (
                    str(self.current_label).lower() in self.positive_labels
                )
                reward += (
                    self.label_reward_positive if lbl_ok
                    else self.label_reward_negative
                )
            elif action in self.geojson_rects_label:
                reward += self.label_reward_positive

        self.visited_region.append(obs["coords"])
        self._tile_rewards.append(reward)

        self.steps += 1
        if self.steps >= self.max_steps:
            terminated = True

        try:
            self.save_visit(self.steps, self.auto_save_dir, action, _snaped)
        except Exception as e:
            print(e)

        if terminated or truncated:
            out_png = f"obs{self.slide_idx}_step{self.steps}.png"
            self.render(save_path=out_png)
            print(f"figura salva em: {out_png}")

        info = {
            "slide_path": self.wsi_paths[self.slide_idx],
            "label": self.current_label,
            "annotation_label": self.geojson_rects_label.get(action, None)
        }
        return obs, reward, terminated, truncated, info

    def close(self):
        if self.slide is not None:
            self.slide = None
        gc.collect()

    def render(
        self, save_path: str = "images",
        fig_size=(8, 8), dpi: int = 150,
        overlay: Optional[str] = "reward",  # None | "reward"
        annotate: bool = False,
        max_side: int = 1024,
        show_mask: bool = True,
    ):
        """
        Desenha thumbnail do slide + tiles visitados (gradiente Start->End)
        Se overlay="reward", pinta cada tile com a recompensa normalizada
        (min-max entre tiles visitados/medidos).
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib import cm

        if self.slide is None or self.visited_region is None:
            raise RuntimeError("Chame render() após reset() e pelo menos um "
                               "step().")

        # thumbnail (cache)
        if self._last_thumb is None:
            level0_w, level0_h = self.slide.level_dimensions[0]
            scale = max_side / max(level0_w, level0_h)
            size = (
                max(1, int(level0_w * scale)),
                max(1, int(level0_h * scale))
            )

            thumb_np = self.slide.slide_thumbnail()
            thumb = Image.fromarray(thumb_np, mode="RGB")
            thumb = thumb.resize(size, Image.BILINEAR)
            self._last_thumb = thumb

        thumb = self._last_thumb

        level0_w, level0_h = self.slide.level_dimensions[0]
        level0_x, level0_y = self.slide.level_bounds[0]
        sx = thumb.size[0] / level0_w
        sy = thumb.size[1] / level0_h

        fig, ax = plt.subplots(figsize=fig_size)
        ax.imshow(thumb)

        if show_mask:
            down = self.slide.level_downsamples[self.zoom_levels[0]]
            msz = int(self.tile_size * down)
            rects = self.slide.get_tile_grid_fixed(
                msz, msz, self.zoom_levels[0]
            )
            self.visited_region.extend(rects)
            self._tile_rewards.extend([None] * len(rects))

        if (
            overlay == "reward" and hasattr(self, "_tile_rewards") and
            self._tile_rewards is not None
        ):
            vals = np.array(self._tile_rewards.copy())
            mask = ~np.isnan(vals)
            if mask.any():
                vmin = float(np.min(vals[mask]))
                vmax = float(np.max(vals[mask]))
                denom = (vmax - vmin) if (vmax - vmin) > 1e-8 else 1.0
                norm = np.zeros_like(vals, dtype=np.float32)
                norm[mask] = (vals[mask] - vmin) / denom
                cmap = cm.get_cmap("magma")
                for i, (x, y, w, h) in enumerate(self.visited_region):
                    x0 = (x - level0_x) * sx
                    y0 = (y - level0_y) * sy
                    w0 = w * sx
                    h0 = h * sy
                    if mask[i]:
                        fc = cmap(float(norm[i]))
                        rect = patches.Rectangle(
                            (x0, y0), w0, h0, linewidth=0.75,
                            edgecolor="black", facecolor=fc, alpha=0.35
                        )
                    else:
                        rect = patches.Rectangle(
                            (x0, y0), w0, h0, linewidth=0.5,
                            edgecolor="black", facecolor="none", alpha=0.8
                        )
                    ax.add_patch(rect)
                    if annotate and mask[i]:
                        ax.text(
                            x0 + w0/2, y0 + h0/2, f"{norm[i]:.2f}",
                            ha="center", va="center", fontsize=6,
                            color="black",
                            bbox=dict(fc="white", alpha=0.6, lw=0)
                        )

                sm = mpl.cm.ScalarMappable(
                    cmap=cmap, norm=mpl.colors.Normalize(vmin=0.0, vmax=1.0)
                )
                sm.set_array([])
                cbar = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.01)
                cbar.set_label("Recompensa normalizada", fontsize=8)

        cmap_path = cm.get_cmap("viridis", len(self.visited_region))
        for step, (x, y, w, h) in enumerate(self.visited_region):
            x0 = (x - level0_x) * sx
            y0 = (y - level0_y) * sy
            w0 = w * sx
            h0 = h * sy
            rect = patches.Rectangle(
                (x0, y0), w0, h0, linewidth=1.25,
                edgecolor=cmap_path(step), facecolor="none"
            )
            ax.add_patch(rect)
        ax.text(5, 20, "Start", color=cmap_path(0), fontsize=10,
                weight="bold", bbox=dict(fc="white", alpha=0.6))
        ax.text(100, 20, "End", color=cmap_path(len(self.visited_region)-1),
                fontsize=10, weight="bold",
                bbox=dict(fc="white", alpha=0.6))

        ax.set_axis_off()
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    def get_tile_rect(self, idx: int):
        """Retorna (x, y, w, h) no nível de varredura (self.level)."""
        if self.visited_region is None:
            raise RuntimeError("Tiles ainda não gerados (chame reset()).")
        return self.visited_region[int(idx)]

    def save_visit(
        self,
        step_idx: int,
        out_dir: str,
        action: int,
        snaped: bool,
        *,
        save_tile: bool = True,
        save_path_overlay: bool = True,
        max_keep_steps: int = 500,
        overlay: str | None = "reward",  # None | "reward"
        annotate: bool = False,  # valor normalizado no tile se overlay=reward
        dpi: int = 150,
    ):
        """
        Salva artefatos da visita corrente:
        - tile em zoom (step_XXX_tile_YYYYY.png) se save_tile=True
        - lâmina com caminho acumulado (path_XXX.png) se save_path_overlay=True

        Mantém no máximo 'max_keep_steps' passos por out_dir (ring buffer).
        Se 'overlay' == "reward", usa a renderização com recompensa normalizada
        """
        os.makedirs(out_dir, exist_ok=True)

        # ring buffer por diretório
        if not hasattr(self, "_visit_rings"):
            self._visit_rings = {}  # dict[str, deque[list[str]]]
        ring = self._visit_rings.setdefault(out_dir, deque())

        saved_paths = []
        obs = self._get_obs()

        if save_tile:
            tile_img = obs["image"]
            tile_img = Image.fromarray(tile_img, mode="RGB")
            snaped
            tile_path = os.path.join(
                out_dir,
                f"step_{int(step_idx):03d}-"
                f"{WSIObservationEnv.action_names[action]}"
                f"{'-snaped' if snaped else ''}"
                ".png"
            )
            tile_img.save(tile_path)
            saved_paths.append(tile_path)

        if save_path_overlay:
            overlay_path = os.path.join(
                out_dir, f"path_{int(step_idx):03d}.png"
            )
            self.render(
                save_path=overlay_path, dpi=dpi, overlay=overlay,
                annotate=annotate, show_mask=False
            )
            saved_paths.append(overlay_path)

        ring.append(saved_paths)

        # apaga steps antigos acima do limite
        if max_keep_steps is not None:
            while len(ring) > int(max_keep_steps):
                old_files = ring.popleft()
                for fp in old_files:
                    try:
                        if os.path.exists(fp):
                            os.remove(fp)
                    except Exception:
                        pass

        return saved_paths
