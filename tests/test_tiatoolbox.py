import sys
import numpy as np
from tiatoolbox.wsicore.wsireader import WSIReader
import matplotlib.pyplot as plt
from PIL import Image

import matplotlib
matplotlib.use("TkAgg")


slide_path = sys.argv[1]  # "CMB-MEL/MSB-00045-01-02.svs"
slide_path = (
    "/home/lfurlam/Documentos/TCGA-SKCM/download/PKG-Biobank_CMB-MEL_v5/"
    "CMB-MEL/MSB-00045-01-02.svs"
)

slide = WSIReader.open(slide_path)

print("")
print("Níveis disponíveis:", slide.info.level_count)
print("Dimensão em cada nível:", slide.info.level_dimensions)
print("Downsampling por nível:", slide.info.level_downsamples)


###############################################################################
# Região
###############################################################################

region = slide.read_region(
    location=(30000, 30000),  # coordenada x,y (pixels)
    level=0,                  # nível de resolução (0 = full res)
    size=(1024, 1024)           # tamanho da janela (largura, altura)
)

region_rect = slide.read_rect(
    location=(30000, 30000),      # x, y em px na base
    size=(1024, 1024),            # largura, altura do recorte desejado
    resolution=0,               # alvo de resolução
    units="level",                  # unidade da resolução
)

region_rect == region

region = Image.fromarray(region, mode="RGB")

plt.imshow(region)
plt.axis("off")
plt.show()


###############################################################################
# Lâmina inteira
###############################################################################

level0_w, level0_h = slide.info.level_dimensions[0]
level0_mpp = slide.info.mpp[0]
max_side = 1024
res = level0_mpp * (level0_w / max_side)

thumb_np = slide.slide_thumbnail(resolution=res, units="mpp")
thumb_np.shape
thumb = Image.fromarray(thumb_np, mode="RGB")
thumb.size

plt.imshow(thumb)
plt.axis("off")
plt.show()


###############################################################################
# OTSU
###############################################################################

mask = slide.tissue_mask()
thumb_np = mask.slide_thumbnail().astype(np.uint8)
coords = np.argwhere(thumb_np > 0)
first_y, first_x = coords[0]   # (linha, coluna)
print(first_x, first_y)
