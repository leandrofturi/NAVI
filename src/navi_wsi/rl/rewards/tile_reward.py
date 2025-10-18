import numpy as np


def _mean_rgb(arr_uint8: np.ndarray) -> tuple[float, float, float]:
    # arr: HxWx3 uint8
    m = arr_uint8.reshape(-1, 3).mean(axis=0)
    return float(m[0]), float(m[1]), float(m[2])


def tile_rgb_reward(
    arr_uint8_rgb: np.ndarray,
    region: tuple[int, int, int, int] = (0, 0, 0, 0),  # (x,y,w,h)
    region_limits: tuple[int, int] = (1, 1)  # (w,h)
):
    mr, mg, mb = _mean_rgb(arr_uint8_rgb)
    mr, mg, mb = mr/255.0, mg/255.0, mb/255.0
    xn = (region[0] + region[2]/2) / max(1, region_limits[0])
    yn = (region[1] + region[3]/2) / max(1, region_limits[1])
    return mr, mg, mb, xn, yn


def tile_tissue_fraction(arr_uint8_rgb: np.ndarray) -> float:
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
