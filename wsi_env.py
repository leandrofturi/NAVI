import os, glob
import math
from typing import Iterable, Optional
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import cm
from PIL import Image
import gymnasium as gym
from gymnasium import spaces
import openslide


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
        max_steps: int = 20,
        reward_mode: str = "tissue",  # "tissue" | "final_label" | "mixed"
        slide_sampling: str = "random",  # "random" | "sequential"
        fixed_grid: tuple[int,int] | None = None,
        labels_csv: str | None = None,  # caminho p/ CSV com slide_path,label
        positive_labels: Iterable[str] = ("1", "true", "pos", "positive"),
        tissue_reward_scale: float = 1.0,
        label_reward_positive: float = 1.0,
        label_reward_negative: float = -1.0,
        seed: int | None = None,
        output_path: str = None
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
        self.max_steps = int(max_steps)

        # Visitação
        self.slide_sampling = slide_sampling
        self._seq_ptr = 0
        self._order = np.arange(len(self.svs_paths))
        self.np_rng.shuffle(self._order)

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

        # Estado dinâmico
        self.slide: Optional[openslide.OpenSlide] = None
        self.slide_idx = -1
        self.level_scan = None
        self.level_zoom = 0  # alto detalhe (nível 0)
        self.rects: Optional[list[tuple[int,int,int,int]]] = None
        self.features: Optional[np.ndarray] = None
        self.visited: Optional[np.ndarray] = None
        self.steps = 0
        self.current_label: Optional[str] = None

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
        self.slide = openslide.OpenSlide(path)

        # Seleção de níveis
        n_levels = self.slide.level_count
        if self.user_scan_level is None:
            self.level_scan = min(2, n_levels - 1)
        else:
            self.level_scan = max(0, min(self.user_scan_level, n_levels - 1))

        # Grid de tiles no nível de varredura
        w_scan, h_scan = self.slide.level_dimensions[self.level_scan]
        if self.fixed_grid is not None:
            nx, ny = self.fixed_grid
            rects = _tile_grid_fixed(w_scan, h_scan, nx, ny)
            n_tiles = len(rects)
            assert n_tiles == self._n_actions  # espaço de ação já foi fixado no __init__
        else:
            rects = _tile_grid(w_scan, h_scan, self.tile_size, self.stride)    
            n_tiles = len(rects)
            assert n_tiles > 0, "Nenhum tile gerado - ajuste tile_size/stride."

            # Como n_tiles varia neste modo, ajuste os spaces aqui
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(n_tiles, self.feat_dim), dtype=np.float32
            )
            self.action_space = spaces.Discrete(n_tiles)

        self.rects = rects

        # Extrai features iniciais (RGB médio) do nível 0 com downsample
        feats = np.zeros((n_tiles, self.feat_dim), dtype=np.float32)
        down = float(self.slide.level_downsamples[self.level_scan])
        for i, (x, y, w, h) in enumerate(self.rects):
            x0 = int(round(x * down)); y0 = int(round(y * down))
            w0 = max(1, int(round(w * down))); h0 = max(1, int(round(h * down)))
            region = self.slide.read_region((x0, y0), 0, (w0, h0)).convert("RGB")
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

        # Rótulo do episódio
        self.current_label = self._label_for_path(path)

        # limpa cache de thumbnail
        self._last_thumb = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_rng = np.random.default_rng(seed)
        if self.slide is not None:
            self.slide.close()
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

        # guarda ordem de visita
        if not self.visited[action]:
            self._visited_order.append(action)

        if self.reward_mode in {"tissue", "mixed"}:
            if self.visited[action]:
                # penaliza re-visita levemente
                reward += -0.01
            else:
                (x, y, w, h) = self.rects[action]
                down = float(self.slide.level_downsamples[self.level_scan])
                x0, y0 = int(round(x * down)), int(round(y * down))
                w0, h0 = int(round(w * down)), int(round(h * down))
                rw = min(self.zoom_read_limit[0], max(1, w0))
                rh = min(self.zoom_read_limit[1], max(1, h0))
                region0 = self.slide.read_region((x0, y0), 0, (rw, rh)).convert("RGB")
                arr0 = _pil_to_np_rgb(region0)
                frac = _tissue_fraction(arr0)
                reward += self.tissue_reward_scale * frac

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

        info = {}
        return self.features.copy(), reward, terminated, truncated, info

    def close(self):
        if self.slide is not None:
            self.slide.close()
            self.slide = None

    def render(self, mode: str = "path", save_path: Optional[str] = None, fig_size=(8, 8), dpi: int = 150):
        """
        Desenha thumbnail do slide + tiles visitados (gradiente Start->End).
        """
        assert mode == "path", "Render suporta apenas mode='path' neste ambiente."
        
        if self.slide is None or self.rects is None:
            raise RuntimeError("Chame render() após reset() e pelo menos um step().")

        # thumbnail (cacheia para repetidas renderizações)
        if self._last_thumb is None:
            # Thumbnail a partir do nível 0 para 1024px no maior lado
            level0_w, level0_h = self.slide.level_dimensions[0]
            max_side = 1024
            scale = max_side / max(level0_w, level0_h)
            size = (max(1, int(level0_w * scale)), max(1, int(level0_h * scale)))
            self._last_thumb = self.slide.get_thumbnail(size).convert("RGB")
        thumb = self._last_thumb

        # fatores para mapear coords do nível scan → thumbnail (que é do nível 0)
        down = float(self.slide.level_downsamples[self.level_scan])
        level0_w, level0_h = self.slide.level_dimensions[0]
        sx = thumb.size[0] / level0_w
        sy = thumb.size[1] / level0_h

        # colormap do caminho
        visited_order = self._visited_order or []
        n_vis = len(visited_order)

        fig, ax = plt.subplots(figsize=fig_size)
        ax.imshow(thumb)

        if n_vis > 0:
            cmap = cm.get_cmap("viridis", n_vis)
            for step, idx in enumerate(visited_order):
                x, y, w, h = self.rects[idx]
                x0 = (x * down) * sx
                y0 = (y * down) * sy
                w0 = (w * down) * sx
                h0 = (h * down) * sy
                rect = patches.Rectangle(
                    (x0, y0), w0, h0,
                    linewidth=1.25,
                    edgecolor=cmap(step),
                    facecolor="none"
                )
                ax.add_patch(rect)

            # legendinha Start/End
            ax.text(5, 20, "Start", color=cmap(0), fontsize=10, weight="bold", bbox=dict(fc="white", alpha=0.6))
            ax.text(100, 20, "End", color=cmap(n_vis - 1), fontsize=10, weight="bold", bbox=dict(fc="white", alpha=0.6))

        ax.set_axis_off()
        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()
