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
import gymnasium as gym
from gymnasium import spaces
from navi_wsi.io.slide_reader import SlideReader
from navi_wsi.io.slide_reader import get_image_reader
from navi_wsi.utils import load_labels_csv, show_banner
from navi_wsi.rl.rewards import tile_rgb_reward, tile_tissue_fraction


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

    def __init__(
        self,
        wsi_paths: list[str],
        *,
        scan_level: int | None = None,
        tile_size: int = 512,
        stride: int | None = None,
        obs_downsample: int = 64,
        max_steps: float = 0.2,  # se <= 1, area do slide. > 1, iterações
        reward_mode: str = "tissue",  # "tissue" | "final_label" | "mixed"
        slide_sampling: str = "random",  # "random" | "sequential"
        fixed_grid: tuple[int, int] | None = None,
        labels_csv: str | None = None,  # caminho p/ CSV com slide_path,label
        positive_labels: Iterable[str] = ("1", "true", "pos", "positive"),
        initial_features: float | None = None,
        tissue_reward_scale: float = 1.0,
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

        # RNG
        self.np_rng = np.random.default_rng(seed)

        # Config principal
        self.user_scan_level = scan_level
        self.tile_size = int(tile_size)
        self.stride = int(stride) if stride is not None else None
        self.obs_downsample = int(obs_downsample)
        self._in_max_steps = max_steps
        self.max_steps = int(max_steps)

        # Visitação
        self.slide_sampling = slide_sampling
        self._seq_ptr = 0
        self._order = np.arange(len(self.wsi_paths))
        self.np_rng.shuffle(self._order)
        self.auto_save_dir = auto_save_dir

        # Recompensa / rótulos
        assert reward_mode in {"tissue", "final_label", "mixed"}
        self.reward_mode = reward_mode
        self.initial_features = initial_features
        self.tissue_reward_scale = float(tissue_reward_scale)
        self.label_reward_positive = float(label_reward_positive)
        self.label_reward_negative = float(label_reward_negative)
        self.positive_labels = set(str(x).lower() for x in positive_labels)
        self.labels_map = load_labels_csv(labels_csv) if labels_csv else {}

        # Dimensão de feature fixa do estado
        self.feat_dim = 6  # [R,G,B,xn,yn,visited]
        # Espaços placeholders (corrigidos no reset)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(1, self.feat_dim), dtype=np.float32
        )
        self.action_space = spaces.Discrete(1)

        self.fixed_grid = fixed_grid
        if self.fixed_grid is not None:
            nx, ny = self.fixed_grid
            self._n_actions = int(nx) * int(ny)
            # fixa o espaço de ação desde já
            self.action_space = spaces.Discrete(self._n_actions)

            if self._in_max_steps <= 1:
                self.max_steps = math.ceil(
                    self._in_max_steps * self._n_actions
                )

        # Estado dinâmico
        self.slide: Optional[SlideReader] = None
        self.slide_idx = -1
        self.level_scan = None
        self.level_zoom = 0  # alto detalhe (nível 0)
        self.rects: Optional[list[tuple[int, int, int, int]]] = None
        self.features: Optional[np.ndarray] = None
        self.visited: Optional[np.ndarray] = None
        self.steps = 0
        self.current_label: Optional[str] = None

        # Tissue mask
        self.tissue_mask_only = bool(tissue_mask_only)
        self.tissue_mask_kwargs = dict(tissue_mask_kwargs or {})

        # Para visualização do caminho
        self._visited_order: list[int] = []
        self._last_thumb = None  # cache do thumbnail usado no render

        # if self.tissue_mask_only and self.fixed_grid:
        #    print("tissue_mask_only desabilitado pelo fixed_grid")
        #    self.tissue_mask_only = False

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
            map = self.slide.get_tile_grid_annotation_geojson(f, self.rects)
            maps.update(map)
        return maps

    def _pick_slide_idx(self):
        if self.slide_sampling == "sequential":
            idx = int(self._order[self._seq_ptr])
            self._seq_ptr = (self._seq_ptr + 1) % len(self._order)
            if self._seq_ptr == 0:
                self.np_rng.shuffle(self._order)  # nova época
            return idx
        return int(self.np_rng.integers(0, len(self.wsi_paths)))

    def _open_random_slide(self):
        # Escolhe e abre slide
        self.slide_idx = self._pick_slide_idx()
        path = self.wsi_paths[self.slide_idx]
        print("slide path:", path)
        self.slide = get_image_reader(path)
        self.slide.load()

        # Seleção de níveis
        n_levels = self.slide.level_count
        if self.user_scan_level is None:
            self.level_scan = min(2, n_levels - 1)
        else:
            self.level_scan = max(0, min(self.user_scan_level, n_levels - 1))
        print("level:", self.level_scan)

        # if self.tissue_mask_only and not self.fixed_grid:
        if self.tissue_mask_only:
            self._mask_reader = (
                self.slide.tissue_mask(**self.tissue_mask_kwargs)
            )

        # Grid de tiles no nível de varredura
        w_scan, h_scan = self.slide.level_dimensions[self.level_scan]
        if self.fixed_grid is not None:
            nx, ny = self.fixed_grid
            self.rects = self.slide.get_tile_grid_fixed(nx, ny, 0)
        else:
            self.rects = self.slide.get_tile_grid(
                self.tile_size, 0, self.stride
            )
        self._pos = np.array(
            [(r[0], r[1]) if r is not None else (np.nan, np.nan)
             for r in self.rects]
        )
        self._mask_sample_rects = np.array(
            [a is not None for a in self.rects], dtype=np.int8
        )

        n_tiles = len(self.rects)
        assert n_tiles > 0, "Nenhum tile gerado - ajuste tile_size/stride."
        if self.fixed_grid is not None:
            assert n_tiles == self._n_actions  # espaço de ação já foi fixado
        else:
            # Como n_tiles varia neste modo, ajuste os spaces aqui
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(n_tiles, self.feat_dim),
                dtype=np.float32
            )
            self.action_space = spaces.Discrete(n_tiles)

            if self._in_max_steps <= 1:
                self.max_steps = math.ceil(self._in_max_steps * n_tiles)

        # Rótulo do episódio
        self.current_label = self._label_for_path(path)

        # Checa existência de geojson anotado
        self.geojson_rects_label = self._geojson_for_path(path)

        # Extrai features iniciais (RGB médio) do nível 0 com downsample
        print(f"extraindo features iniciais...", end=" ", flush=True)
        feats = np.zeros((n_tiles, self.feat_dim), dtype=np.float32)
        if self.initial_features is not None:
            feats.fill(self.initial_features)
        else:
            for i, rect in enumerate(self.rects):
                if rect is None:
                    continue
                region = self.slide.read_region(rect, self.level_scan)
                small = np.resize(
                    region, (self.obs_downsample, self.obs_downsample, 3)
                )
                mr, mg, mb, xn, yn = tile_rgb_reward(
                    small, rect, (w_scan, h_scan)
                )
                feats[i, :] = (mr, mg, mb, xn, yn, 0.0)

        self.features = feats
        self.visited = np.zeros((n_tiles,), dtype=bool)
        self.steps = 0
        self._visited_order = []
        print("done!")

        # Recompensa imediata por tile
        self._tile_rewards = np.full((n_tiles,), np.nan, dtype=np.float32)

        # limpa cache de thumbnail
        self._last_thumb = None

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
        info = {
            "slide_path": self.wsi_paths[self.slide_idx],
            "label": self.current_label,
            "annotation_label": self.geojson_rects_label.get(
                self.slide_idx, None
            )
        }
        return self.features.copy(), info

    def _is_allowed(self, action):
        return self.rects[action] is not None

    def sample(self):
        return self.action_space.sample(mask=self._mask_sample_rects)

    def step(self, action):
        action = int(action)
        assert 0 <= action < self.action_space.n, \
            f"Ação {action} fora do intervalo 0-{self.action_space.n}."

        terminated = False
        truncated = False
        reward = 0.0
        tile_r = None

        # guarda ordem de visita
        if not self.visited[action]:
            self._visited_order.append(action)

        if not self._is_allowed(action):
            info = {
                "blocked_action": True,
                "reason": "filtered by Otsu",
            }
            return self.features.copy(), 0.0, False, False, info

        if self.reward_mode in {"tissue", "mixed"}:
            if self.visited[action]:
                # penaliza re-visita
                reward += -0.1
            else:
                rect = self.rects[action]
                region = self.slide.read_region(rect, self.level_scan)
                frac = tile_tissue_fraction(region)
                step_reward = self.tissue_reward_scale * frac
                reward += step_reward
                tile_r = step_reward

                # atualização local RGB + visited
                mr, mg, mb, _, _ = tile_rgb_reward(region)
                self.features[action, 0:3] = (mr, mg, mb)
                self.features[action, 5] = 1.0

                # atualização global simples p/ não visitados
                not_visited_idx = np.where(~self.visited)[0]
                if not_visited_idx.size > 0:
                    cx, cy = rect[0], rect[1]
                    tile_size = max(rect[2], rect[3])
                    dist = np.linalg.norm(
                        self._pos - np.array([cx, cy]), axis=1
                    )
                    # quanto menor a distancia, maior o peso
                    proximity = np.exp(-dist / tile_size)
                    proximity /= np.nanmax(proximity) + 1e-6
                    proximity[np.isnan(proximity)] = 1e-6
                    # self.features[not_visited_idx, 0:3] = (
                    #     0.9 * self.features[not_visited_idx, 0:3] +
                    #     0.1 * np.array([mr, mg, mb])[None, :]
                    # )
                    self.features[not_visited_idx, 0:3] = (
                        (
                            (0.9 * proximity[not_visited_idx, None]) *
                            self.features[not_visited_idx, 0:3]
                        ) +
                        (
                            (0.1 * proximity[not_visited_idx, None]) *
                            np.array([mr, mg, mb])[None, :]
                        )
                    )

        # registre recompensa desse tile (se houve)
        if tile_r is not None:
            self._tile_rewards[action] = float(tile_r)

        # marca como visitado (independente do modo)
        self.visited[action] = True

        self.steps += 1
        if self.steps >= self.max_steps or self.visited.all():
            terminated = True

        # por rótulo (se aplicável)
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

        try:
            self.save_visit(self.steps, action, self.auto_save_dir)
        except Exception as e:
            print(e)
            pass

        if terminated or truncated:
            out_png = f"obs{self.slide_idx}_step{self.steps}.png"
            self.render(save_path=out_png)
            print(f"figura salva em: {out_png}")

        info = {
            "slide_path": self.wsi_paths[self.slide_idx],
            "label": self.current_label,
            "annotation_label": self.geojson_rects_label.get(action, None)
        }
        return self.features.copy(), reward, terminated, truncated, info

    def close(self):
        if self.slide is not None:
            self.slide = None
        gc.collect()

    def render(
        self, save_path: str = "images",
        fig_size=(8, 8), dpi: int = 150,
        overlay: Optional[str] = "reward",  # None | "reward"
        annotate: bool = False,
        max_side: int = 1024
    ):
        """
        Desenha thumbnail do slide + tiles visitados (gradiente Start->End)
        Se overlay="reward", pinta cada tile com a recompensa normalizada
        (min-max entre tiles visitados/medidos).
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib import cm

        if self.slide is None or self.rects is None:
            raise RuntimeError("Chame render() após reset() e pelo menos um "
                               "step().")

        # mapeia os rects do level_scan -> nivel 0
        rects_draw = []
        # down = float(self.slide.level_downsamples[self.level_scan])
        for rect in self.rects:
            rects_draw.append(rect)
            # (x, y, w, h) = rect
            # x0, y0 = int(round(x * down)), int(round(y * down))
            # w0, h0 = int(round(w * down)), int(round(h * down))
            # rects_draw.append((x0, y0, w0, h0))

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
        # if self._mask_reader is not None:
        #     sx = sx * (self.slide._tissue_max_side / max_side)
        #     sy = sy * (self.slide._tissue_max_side / max_side)

        fig, ax = plt.subplots(figsize=fig_size)
        ax.imshow(thumb)

        if (
            overlay == "reward" and hasattr(self, "_tile_rewards") and
            self._tile_rewards is not None
        ):
            vals = self._tile_rewards.copy()
            mask = ~np.isnan(vals)
            if mask.any():
                vmin = float(np.min(vals[mask]))
                vmax = float(np.max(vals[mask]))
                denom = (vmax - vmin) if (vmax - vmin) > 1e-8 else 1.0
                norm = np.zeros_like(vals, dtype=np.float32)
                norm[mask] = (vals[mask] - vmin) / denom
                cmap = cm.get_cmap("magma")
                for i, rect in enumerate(rects_draw):
                    if rect is None:
                        continue
                    (x, y, w, h) = rect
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

        visited_order = self._visited_order or []
        if len(visited_order) > 0:
            cmap_path = cm.get_cmap("viridis", len(visited_order))
            for step, idx in enumerate(visited_order):
                _rect = rects_draw[idx]
                if _rect is None:
                    continue
                (x, y, w, h) = _rect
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
            ax.text(100, 20, "End", color=cmap_path(len(visited_order)-1),
                    fontsize=10, weight="bold",
                    bbox=dict(fc="white", alpha=0.6))

        ax.set_axis_off()
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    def get_tile_rect(self, idx: int):
        """Retorna (x, y, w, h) no nível de varredura (self.level_scan)."""
        if self.rects is None:
            raise RuntimeError("Tiles ainda não gerados (chame reset()).")
        return self.rects[int(idx)]

    def save_visit(
        self,
        step_idx: int,
        tile_idx: int,
        out_dir: str,
        *,
        save_tile: bool = False,
        save_path_overlay: bool = True,
        tile_limit: tuple[int, int] | None = (1024, 1024),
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

        if save_tile:
            rect = self.rects[tile_idx]
            if rect is not None:
                tile_img = self.slide.read_region(rect, self.level_scan)
                tile_img = Image.fromarray(tile_img, mode="RGB")
                tile_path = os.path.join(
                    out_dir,
                    f"step_{int(step_idx):03d}_tile_{int(tile_idx):05d}.png"
                )
                tile_img.save(tile_path)
                saved_paths.append(tile_path)

        if save_path_overlay:
            overlay_path = os.path.join(
                out_dir, f"path_{int(step_idx):03d}.png"
            )
            self.render(
                save_path=overlay_path, dpi=dpi, overlay=overlay,
                annotate=annotate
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
