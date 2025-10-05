import matplotlib as mpl
mpl.use("Agg", force=True)

import os
import glob
import gc
import math
from typing import Iterable, Optional
from collections import deque
import csv
import numpy as np
from PIL import Image
import gymnasium as gym
from gymnasium import spaces
from tiatoolbox.wsicore.wsireader import WSIReader
from tiatoolbox.tools.tissuemask import MorphologicalMasker


def list_svs(path_or_glob: str, recursive: bool = True) -> list[str]:
    """
    Aceita:
      - caminho de pasta (lista *.svs dentro)
      - padrão glob (*.svs)
    Retorna lista ordenada de caminhos existentes.
    """
    paths = []
    if os.path.isdir(path_or_glob):
        if recursive:
            for root, _, files in os.walk(path_or_glob):
                for f in files:
                    if f.lower().endswith(".svs"):
                        paths.append(os.path.join(root, f))
        else:
            paths = glob.glob(os.path.join(path_or_glob, "*.svs"))
    else:
        paths = glob.glob(path_or_glob, recursive=recursive)
    return sorted(paths)


def _tile_grid_fixed(level_w: int, level_h: int, nx: int, ny: int):
    """Divide o nível de varredura em nx x ny células exatas (sem faltar/duplicar)"""
    xs = [int(math.floor(i * level_w / nx)) for i in range(nx)] + [level_w]
    ys = [int(math.floor(j * level_h / ny)) for j in range(ny)] + [level_h]
    rects = []
    for j in range(ny):
        for i in range(nx):
            x0, x1 = xs[i], xs[i+1]
            y0, y1 = ys[j], ys[j+1]
            w, h = max(1, x1 - x0), max(1, y1 - y0)
            rects.append((x0, y0, w, h))
    return rects


def _tile_grid(level_w: int, level_h: int, tile_size: int, stride: Optional[int]) -> list[tuple[int,int,int,int]]:
    """Gera lista de retângulos (x, y, w, h) que cobrem o nível de varredura"""
    stride = stride or tile_size
    xs = list(range(0, level_w, stride))
    ys = list(range(0, level_h, stride))
    rects = []
    for y in ys:
        for x in xs:
            w = tile_size if x + tile_size <= level_w else max(1, level_w - x)
            h = tile_size if y + tile_size <= level_h else max(1, level_h - y)
            rects.append((x, y, w, h))
    return rects


def _pil_to_np_rgb(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"))


def _mean_rgb(arr_uint8: np.ndarray) -> tuple[float, float, float]:
    # arr: HxWx3 uint8
    m = arr_uint8.reshape(-1, 3).mean(axis=0)
    return float(m[0]), float(m[1]), float(m[2])


def _tissue_fraction(arr_uint8_rgb: np.ndarray) -> float:
    """
    Estimativa simples de tecido via HSV:
    Pixels com saturação/valor "saudáveis" contam como tecido.
    """
    arr = arr_uint8_rgb.astype(np.float32) / 255.0
    cmax = arr.max(axis=-1)
    cmin = arr.min(axis=-1)
    delta = cmax - cmin
    S = np.where(cmax == 0, 0.0, delta / (cmax + 1e-8))
    V = cmax
    # Saturação S > 0.10 (não é cinza/muito apagado)
    # Brilho V > 0.15 (não é escuro demais)
    # Brilho V < 0.98 (não é branco/quase saturado)
    mask = (S > 0.10) & (V > 0.15) & (V < 0.98)
    return float(mask.mean())


def _load_labels_csv(labels_csv: str) -> dict[str, str]:
    """
    Lê CSV com colunas: slide_path,label
    Retorna dict que aceita lookup por path completo OU basename.
    """
    labels_map = {}
    with open(labels_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert "slide_path" in reader.fieldnames and "label" in reader.fieldnames, \
            "CSV deve ter colunas: slide_path,label"
        for row in reader:
            sp = row["slide_path"]
            lb = row["label"]
            if sp:
                labels_map[sp] = lb
                labels_map[os.path.basename(sp)] = lb
    return labels_map


class WSIObservationEnv(gym.Env):
    """
    Ambiente de navegação em WSI:
      - Observação: (N_tiles, 6) por slide (nível de varredura)
        feat = [meanR, meanG, meanB, x_norm, y_norm, visited]
      - Ação: índice do tile para "zoom" (nível 0) e atualização local
      - Recompensa:
         * "tissue"       -> fração de tecido (a cada passo)
         * "final_label"  -> +1 (label positivo) ou -1 no final (sem recompensa por passo)
         * "mixed"        -> "tissue" por passo + bônus final de label
      - Término: max_steps ou se todos tiles foram visitados
    """

    metadata = {"render_modes": ["path"]}

    def __init__(
        self,
        svs_paths: list[str],
        *,
        scan_level: int | None = None,
        tile_size: int = 512,
        stride: int | None = None,
        obs_downsample: int = 64,
        zoom_read_limit: tuple[int, int] = (1024, 1024),
        max_steps: float = 0.2,  # se <= 1, area do slide. > 1, iterações
        reward_mode: str = "tissue",  # "tissue" | "final_label" | "mixed"
        slide_sampling: str = "random",  # "random" | "sequential"
        fixed_grid: tuple[int,int] | None = None,
        labels_csv: str | None = None,  # caminho p/ CSV com slide_path,label
        positive_labels: Iterable[str] = ("1", "true", "pos", "positive"),
        tissue_reward_scale: float = 1.0,
        tissue_mask_only: bool = True,
        tissue_thresh: float = 0.20,
        tissue_mask_method: str = "otsu",  # "otsu" ou "morphological"
        tissue_mask_resolution: float = 1.25,
        tissue_mask_units: str = "power",  # "power" ou "mpp"
        tissue_mask_kwargs: Optional[dict] = None,
        label_reward_positive: float = 1.0,
        label_reward_negative: float = -1.0,
        seed: int | None = None,
        auto_save_dir: str = "steps",  # alterar se vários workers
    ):
        super().__init__()
        assert len(svs_paths) > 0, "Forneça ao menos um arquivo .svs"
        self.svs_paths = svs_paths

        # RNG
        self.np_rng = np.random.default_rng(seed)

        # Config principal
        self.user_scan_level = scan_level
        self.tile_size = int(tile_size)
        self.stride = int(stride) if stride is not None else None
        self.obs_downsample = int(obs_downsample)
        self.zoom_read_limit = (int(zoom_read_limit[0]), int(zoom_read_limit[1]))
        self._in_max_steps = max_steps
        self.max_steps = int(max_steps)

        # Visitação
        self.slide_sampling = slide_sampling
        self._seq_ptr = 0
        self._order = np.arange(len(self.svs_paths))
        self.np_rng.shuffle(self._order)
        self.auto_save_dir = auto_save_dir

        # Recompensa / rótulos
        assert reward_mode in {"tissue", "final_label", "mixed"}
        self.reward_mode = reward_mode
        self.tissue_reward_scale = float(tissue_reward_scale)
        self.label_reward_positive = float(label_reward_positive)
        self.label_reward_negative = float(label_reward_negative)
        self.positive_labels = set(str(x).lower() for x in positive_labels)
        self.labels_map = _load_labels_csv(labels_csv) if labels_csv else {}

        # Dimensão de feature fixa do estado
        self.feat_dim = 6  # [R,G,B,xn,yn,visited]
        # Espaços placeholders (corrigidos no reset)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(1, self.feat_dim), dtype=np.float32)
        self.action_space = spaces.Discrete(1)

        self.fixed_grid = fixed_grid
        if self.fixed_grid is not None:
            nx, ny = self.fixed_grid
            self._n_actions = int(nx) * int(ny)
            # fixa o espaço de ação desde já
            self.action_space = spaces.Discrete(self._n_actions)

            if self._in_max_steps <= 1:
                self.max_steps = math.ceil(self._in_max_steps * self._n_actions)

        # Estado dinâmico
        self.slide: Optional[WSIReader] = None
        self.slide_idx = -1
        self.level_scan = None
        self.level_zoom = 0  # alto detalhe (nível 0)
        self.rects: Optional[list[tuple[int,int,int,int]]] = None
        self.features: Optional[np.ndarray] = None
        self.visited: Optional[np.ndarray] = None
        self.steps = 0
        self.current_label: Optional[str] = None

        # Tissue mask
        self.tissue_mask_only = bool(tissue_mask_only)
        self.tissue_thresh = float(tissue_thresh)
        self.tissue_mask_method = str(tissue_mask_method)
        self.tissue_mask_resolution = float(tissue_mask_resolution)
        self.tissue_mask_units = str(tissue_mask_units)
        self.tissue_mask_kwargs = dict(tissue_mask_kwargs or {})

        # Para visualização do caminho
        self._visited_order: list[int] = []
        self._last_thumb = None  # cache do thumbnail usado no render

    def _label_for_path(self, path: str) -> Optional[str]:
        if not self.labels_map:
            return None
        return self.labels_map.get(path) or self.labels_map.get(os.path.basename(path))


    def _pick_slide_idx(self):
        if self.slide_sampling == "sequential":
            idx = int(self._order[self._seq_ptr])
            self._seq_ptr = (self._seq_ptr + 1) % len(self._order)
            if self._seq_ptr == 0:
                self.np_rng.shuffle(self._order)  # nova época
            return idx
        return int(self.np_rng.integers(0, len(self.svs_paths)))


    def _open_random_slide(self):
        # Escolhe e abre slide
        self.slide_idx = self._pick_slide_idx()
        path = self.svs_paths[self.slide_idx]
        self.slide = WSIReader.open(path)

        # Seleção de níveis
        n_levels = self.slide.info.level_count
        if self.user_scan_level is None:
            self.level_scan = min(2, n_levels - 1)
        else:
            self.level_scan = max(0, min(self.user_scan_level, n_levels - 1))

        self._mask_reader = None
        if self.tissue_mask_only:
            self._mask_reader = self.slide.tissue_mask(
                method=self.tissue_mask_method,
                resolution=self.tissue_mask_resolution,
                units=self.tissue_mask_units,
                **self.tissue_mask_kwargs,
            )

        # Grid de tiles no nível de varredura
        w_scan, h_scan = self.slide.info.level_dimensions[self.level_scan]
        if self.fixed_grid is not None:
            nx, ny = self.fixed_grid
            rects = _tile_grid_fixed(w_scan, h_scan, nx, ny)
        else:
            rects = _tile_grid(w_scan, h_scan, self.tile_size, self.stride)
            assert len(rects) > 0, "Nenhum tile gerado - ajuste tile_size/stride."  

        if self.tissue_mask_only and self._mask_reader is not None:
            down = float(self.slide.info.level_downsamples[self.level_scan])
            kept = []
            for (x, y, w, h) in rects:
                # coords nível de varredura -> nível 0 (baseline)
                x0 = int(round(x * down)); y0 = int(round(y * down))
                w0 = max(1, int(round(w * down))); h0 = max(1, int(round(h * down)))
                m = self._mask_reader.read_region((x0, y0), 0, (w0, h0))
                m_arr = np.asarray(m)
                # if m_arr.ndim == 3:
                #     m_arr = m_arr[..., 0]
                pos = (m_arr > 0).mean()
                if pos >= self.tissue_thresh:
                    kept.append((x, y, w, h))
            rects = kept or rects
            assert len(rects) > 0, "Filtro removeu todos os tiles — reduza tissue_thresh."

        n_tiles = len(rects)
        if self.fixed_grid is not None:
            assert n_tiles == self._n_actions  # espaço de ação já foi fixado no __init__
        else:
            # Como n_tiles varia neste modo, ajuste os spaces aqui
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(n_tiles, self.feat_dim), dtype=np.float32
            )
            self.action_space = spaces.Discrete(n_tiles)

            if self._in_max_steps <= 1:
                self.max_steps = math.ceil(self._in_max_steps * n_tiles)    

        self.rects = rects

        # Extrai features iniciais (RGB médio) do nível 0 com downsample
        feats = np.zeros((n_tiles, self.feat_dim), dtype=np.float32)
        down = float(self.slide.info.level_downsamples[self.level_scan])
        for i, (x, y, w, h) in enumerate(self.rects):
            x0 = int(round(x * down)); y0 = int(round(y * down))
            w0 = max(1, int(round(w * down))); h0 = max(1, int(round(h * down)))
            region = self.slide.read_region((x0, y0), 0, (w0, h0))
            region = Image.fromarray(region, mode="RGB")
            small = region.resize((self.obs_downsample, self.obs_downsample), Image.BILINEAR)
            mr, mg, mb = _mean_rgb(_pil_to_np_rgb(small))
            mr, mg, mb = mr/255.0, mg/255.0, mb/255.0

            xn = (x + w/2) / max(1, w_scan)
            yn = (y + h/2) / max(1, h_scan)
            feats[i, :] = (mr, mg, mb, xn, yn, 0.0)

        self.features = feats
        self.visited = np.zeros((n_tiles,), dtype=bool)
        self.steps = 0
        self._visited_order = []

        # Recompensa imediata por tile
        self._tile_rewards = np.full((n_tiles,), np.nan, dtype=np.float32)

        # Rótulo do episódio
        self.current_label = self._label_for_path(path)

        # limpa cache de thumbnail
        self._last_thumb = None


    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_rng = np.random.default_rng(seed)
        if self.slide is not None:
            self.slide = None
        self._open_random_slide()
        info = {"slide_path": self.svs_paths[self.slide_idx], "label": self.current_label}
        return self.features.copy(), info


    def step(self, action):
        action = int(action)
        assert 0 <= action < self.action_space.n, "Ação fora do intervalo."

        terminated = False
        truncated = False
        reward = 0.0
        tile_r = None

        # guarda ordem de visita
        if not self.visited[action]:
            self._visited_order.append(action)

        if self.reward_mode in {"tissue", "mixed"}:
            if self.visited[action]:
                # penaliza re-visita
                reward += -0.1
            else:
                (x, y, w, h) = self.rects[action]
                down = float(self.slide.info.level_downsamples[self.level_scan])
                x0, y0 = int(round(x * down)), int(round(y * down))
                w0, h0 = int(round(w * down)), int(round(h * down))
                rw = min(self.zoom_read_limit[0], max(1, w0))
                rh = min(self.zoom_read_limit[1], max(1, h0))
                region0 = self.slide.read_region((x0, y0), 0, (rw, rh))
                region0 = Image.fromarray(region0, mode="RGB")
                arr0 = _pil_to_np_rgb(region0)
                frac = _tissue_fraction(arr0)
                step_reward = self.tissue_reward_scale * frac
                reward += step_reward
                tile_r = step_reward

                # atualização local RGB + visited
                mr, mg, mb = _mean_rgb(arr0)
                mr, mg, mb = mr/255.0, mg/255.0, mb/255.0
                self.features[action, 0:3] = (mr, mg, mb)
                self.features[action, 5] = 1.0

                # atualização global simples p/ não visitados
                not_visited_idx = np.where(~self.visited)[0]
                if not_visited_idx.size > 0:
                    self.features[not_visited_idx, 0:3] = (
                        0.9 * self.features[not_visited_idx, 0:3] + 0.1 * np.array([mr, mg, mb])[None, :]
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
                lbl_ok = str(self.current_label).lower() in self.positive_labels
                reward += self.label_reward_positive if lbl_ok else self.label_reward_negative

        try:
            self.save_visit(self.steps, action, self.auto_save_dir, tile_limit=self.zoom_read_limit)
        except Exception:
            pass
    
        info = {}
        return self.features.copy(), reward, terminated, truncated, info


    def close(self):
        if self.slide is not None:
            self.slide = None
        gc.collect()

    def render(self, save_path: str = "images",
            fig_size=(8, 8), dpi: int = 150,
            overlay: Optional[str] = "reward",  # None | "reward"
            annotate: bool = False):  # escreve o valor normalizado no tile
        """
        Desenha thumbnail do slide + tiles visitados (gradiente Start->End)
        Se overlay="reward", pinta cada tile com a recompensa normalizada (min-max entre tiles visitados/medidos).
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib import cm

        if self.slide is None or self.rects is None:
            raise RuntimeError("Chame render() após reset() e pelo menos um step().")

        # thumbnail (cache)
        if self._last_thumb is None:
            level0_w, level0_h = self.slide.info.level_dimensions[0]
            max_side = 1024
            scale = max_side / max(level0_w, level0_h)
            size = (max(1, int(level0_w * scale)), max(1, int(level0_h * scale)))
            
            thumb_np = self.slide.slide_thumbnail()
            thumb = Image.fromarray(thumb_np, mode="RGB")
            thumb = thumb.resize(size, Image.BILINEAR)
            self._last_thumb = thumb

        thumb = self._last_thumb

        down = float(self.slide.info.level_downsamples[self.level_scan])
        level0_w, level0_h = self.slide.info.level_dimensions[0]
        sx = thumb.size[0] / level0_w
        sy = thumb.size[1] / level0_h

        fig, ax = plt.subplots(figsize=fig_size)
        ax.imshow(thumb)

        if overlay == "reward" and hasattr(self, "_tile_rewards") and self._tile_rewards is not None:
            vals = self._tile_rewards.copy()
            mask = ~np.isnan(vals)
            if mask.any():
                vmin = float(np.min(vals[mask]))
                vmax = float(np.max(vals[mask]))
                denom = (vmax - vmin) if (vmax - vmin) > 1e-8 else 1.0
                norm = np.zeros_like(vals, dtype=np.float32)
                norm[mask] = (vals[mask] - vmin) / denom
                cmap = cm.get_cmap("magma")
                for i, (x, y, w, h) in enumerate(self.rects):
                    x0 = (x * down) * sx; y0 = (y * down) * sy
                    w0 = (w * down) * sx; h0 = (h * down) * sy
                    if mask[i]:
                        fc = cmap(float(norm[i]))
                        rect = patches.Rectangle((x0, y0), w0, h0,
                                                linewidth=0.75, edgecolor="black",
                                                facecolor=fc, alpha=0.35)
                    else:
                        rect = patches.Rectangle((x0, y0), w0, h0,
                                                linewidth=0.5, edgecolor="black",
                                                facecolor="none", alpha=0.8)
                    ax.add_patch(rect)
                    if annotate and mask[i]:
                        ax.text(x0 + w0/2, y0 + h0/2, f"{norm[i]:.2f}",
                                ha="center", va="center", fontsize=6,
                                color="black", bbox=dict(fc="white", alpha=0.6, lw=0))

                sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin=0.0, vmax=1.0))
                sm.set_array([])
                cbar = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.01)
                cbar.set_label("Recompensa normalizada", fontsize=8)

        visited_order = self._visited_order or []
        if len(visited_order) > 0:
            cmap_path = cm.get_cmap("viridis", len(visited_order))
            for step, idx in enumerate(visited_order):
                x, y, w, h = self.rects[idx]
                x0 = (x * down) * sx; y0 = (y * down) * sy
                w0 = (w * down) * sx; h0 = (h * down) * sy
                rect = patches.Rectangle((x0, y0), w0, h0,
                                        linewidth=1.25, edgecolor=cmap_path(step),
                                        facecolor="none")
                ax.add_patch(rect)
            ax.text(5, 20, "Start", color=cmap_path(0), fontsize=10, weight="bold",
                    bbox=dict(fc="white", alpha=0.6))
            ax.text(100, 20, "End", color=cmap_path(len(visited_order)-1), fontsize=10, weight="bold",
                    bbox=dict(fc="white", alpha=0.6))

        ax.set_axis_off()
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


    def get_tile_rect(self, idx: int):
        """Retorna (x, y, w, h) no nível de varredura (self.level_scan)."""
        if self.rects is None:
            raise RuntimeError("Tiles ainda não gerados (chame reset()).")
        return self.rects[int(idx)]


    def get_tile_image(self, idx: int, *, limit: tuple[int,int] | None = None):
        """
        Lê e retorna o tile (PIL.Image) no nível 0 (zoom), respeitando 'limit' (w,h).
        """
        if self.slide is None:
            raise RuntimeError("Slide não aberto.")
        x, y, w, h = self.get_tile_rect(idx)
        down = float(self.slide.info.level_downsamples[self.level_scan])
        x0, y0 = int(round(x * down)), int(round(y * down))
        w0, h0 = int(round(w * down)), int(round(h * down))
        if limit is not None:
            w0 = min(int(limit[0]), max(1, w0))
            h0 = min(int(limit[1]), max(1, h0))
        img = self.slide.read_region((x0, y0), 0, (w0, h0))
        img = Image.fromarray(img, mode="RGB")
        return img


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
        annotate: bool = False,  # escreve valor normalizado no tile se overlay="reward"
        dpi: int = 150,
    ):
        """
        Salva artefatos da visita corrente:
        - tile em zoom (step_XXX_tile_YYYYY.png), se save_tile=True
        - lâmina com caminho acumulado (path_XXX.png), se save_path_overlay=True

        Mantém no máximo 'max_keep_steps' passos por out_dir (ring buffer).
        Se 'overlay' == "reward", usa a renderização com recompensa normalizada.
        """
        os.makedirs(out_dir, exist_ok=True)

        # ring buffer por diretório
        if not hasattr(self, "_visit_rings"):
            self._visit_rings = {}  # dict[str, deque[list[str]]]
        ring = self._visit_rings.setdefault(out_dir, deque())

        saved_paths = []

        if save_tile:
            tile_img = self.get_tile_image(tile_idx, limit=tile_limit)
            tile_path = os.path.join(out_dir, f"step_{int(step_idx):03d}_tile_{int(tile_idx):05d}.png")
            tile_img.save(tile_path)
            saved_paths.append(tile_path)

        if save_path_overlay:
            overlay_path = os.path.join(out_dir, f"path_{int(step_idx):03d}.png")
            self.render(save_path=overlay_path, dpi=dpi, overlay=overlay, annotate=annotate)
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
