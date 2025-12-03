import sys
import numpy as np
from tiatoolbox.wsicore.wsireader import WSIReader
import matplotlib.pyplot as plt
from PIL import Image
from skimage.transform import resize

import matplotlib
matplotlib.use("TkAgg")


slide_path = sys.argv[1]  # "CMB-MEL/MSB-00045-01-02.svs"
slide_path = (
    "/home/lfurlam/Documentos/TCGA-SKCM/download/PKG-Biobank_CMB-MEL_v5/"
    "CMB-MEL/MSB-06084-01-02.svs"
)

slide = WSIReader.open(slide_path)

print("")
print("Níveis disponíveis:", slide.info.level_count)
print("Dimensão em cada nível:", slide.info.level_dimensions)
print("Downsampling por nível:", slide.info.level_downsamples)


###############################################################################
# Lâmina inteira
###############################################################################

mask = slide.tissue_mask(
    method="otsu",
    resolution=2.66,
    units="mpp"
)
thumb_np = mask.slide_thumbnail()
thumb = slide.slide_thumbnail()

plt.subplot(1, 2, 1)
plt.imshow(thumb_np)
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(thumb)
plt.axis("off")
plt.show()


coords = np.argwhere(thumb_np > 0.4)
first_y, first_x = coords.min(axis=0)
print(first_x, first_y)


region = slide.read_rect(
    location=(first_x, first_y),
    size=(512, 512),
    resolution=1.25,
    units="power",
)

plt.imshow(region)
plt.axis("off")
plt.show()


###############################################################################
# Região
###############################################################################

thumb_np = mask.slide_thumbnail(
    resolution=1.25, units="power"
)
coords = np.argwhere(thumb_np > 0.4)
ty, tx = coords[np.lexsort((coords[:, 1], coords[:, 0]))[len(coords) // 2]]
thumb_h, thumb_w = thumb_np.shape[:2]
(W0, H0) = slide.info.level_dimensions[0]
x = int(tx * (W0 / thumb_w))
y = int(ty * (H0 / thumb_h))

print(x, y)

region = slide.read_region(
    location=(x, y),
    level=0,
    size=(3048, 3048)
)

region = Image.fromarray(region, mode="RGB")

plt.imshow(region)
plt.axis("off")
plt.show()

