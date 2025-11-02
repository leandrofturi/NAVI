import sys
import numpy as np
from aicspylibczi import CziFile
from PIL import Image
import matplotlib.pyplot as plt
from skimage.color import rgb2hsv
from skimage.filters import threshold_otsu
from tiatoolbox.tools.tissuemask import OtsuTissueMasker


import matplotlib
matplotlib.use("TkAgg")


path = sys.argv[1]  # "PAD/E264810.czi"
path = "/home/lfurlam/Documentos/PAD/E264810.czi"

czi = CziFile(path)

dimensions = czi.get_dims_shape()
print(dimensions)
czi.dims


###############################################################################
# Lâmina inteira
###############################################################################

max_side = 1024
ti = czi.get_mosaic_bounding_box()
scale = max_side / max(ti.w, ti.h)

img = czi.read_mosaic(region=None, scale_factor=scale, C=0)
img = np.squeeze(img)
img = Image.fromarray(img, mode="RGB")

plt.imshow(img)
plt.axis("off")
plt.show()


max_side = 1024
ti = czi.get_mosaic_scene_bounding_box(1)
scale = max_side / max(ti.w, ti.h)

img = czi.read_mosaic((ti.x, ti.y, ti.w, ti.h), scale_factor=scale, C=0)
img = np.squeeze(img)
img = Image.fromarray(img, mode="RGB")

plt.imshow(img)
plt.axis("off")
plt.show()


###############################################################################
# Otsu tissue mask
###############################################################################

scale_factor = 0.05  # 2% do tamanho original para ficar rápido
thumb_rgb = czi.read_mosaic(
    (ti.x, ti.y, ti.w, ti.h), scale_factor=scale_factor, C=0,
    background_color=(255, 255, 255)
)
thumb_rgb = np.squeeze(thumb_rgb)
thumb_rgb.shape


def project_for_tissue(thumb_rgb: np.ndarray) -> np.ndarray:
    thumb_hsv = rgb2hsv(thumb_rgb)  # 0..1
    s = (thumb_hsv[..., 1] * 255).astype(np.uint8)
    v = (thumb_hsv[..., 2] * 255).astype(np.uint8)
    return np.maximum(s, 255 - v)


def otsu_tissue_mask_with_bg(thumb_rgb: np.ndarray) -> np.ndarray:
    proj = project_for_tissue(thumb_rgb).astype(np.uint8)
    thr = threshold_otsu(proj)
    mask = proj > thr

    return mask


mask = otsu_tissue_mask_with_bg(thumb_rgb)

rgb = thumb_rgb.astype(np.uint8)
overlay = rgb.copy()
overlay[mask] = [255, 0, 0]
blended = (0.6 * rgb + 0.4 * overlay).astype(np.uint8)

plt.imshow(Image.fromarray(blended, mode="RGB"))
plt.axis("off")
plt.show()


masker = OtsuTissueMasker()
masks = masker.fit_transform([thumb_rgb])[0]

rgb = thumb_rgb.astype(np.uint8)
overlay = rgb.copy()
overlay[mask] = [255, 0, 0]
blended = (0.6 * rgb + 0.4 * overlay).astype(np.uint8)

plt.imshow(Image.fromarray(blended, mode="RGB"))
plt.axis("off")
plt.show()
