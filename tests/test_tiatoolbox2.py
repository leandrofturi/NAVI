import sys
import numpy as np
from tiatoolbox.wsicore.wsireader import WSIReader
import matplotlib.pyplot as plt
from PIL import Image
from skimage.transform import resize

import matplotlib
matplotlib.use("TkAgg")


slide_path = sys.argv[1]  # "CMB-MEL/MSB-00045-01-02.svs"
slide_path = "/home/lfurlam/Documentos/NDB-UFES An oral cancer and leukoplakia dataset composed of histopathological images and patient data/images/0000.png"

slide = WSIReader.open(slide_path)

print("")
print("Níveis disponíveis:", slide.info.level_count)
print("Dimensão em cada nível:", slide.info.level_dimensions)
print("Downsampling por nível:", slide.info.level_downsamples)


################################################################################
# Região
################################################################################

region = slide.read_region(
    location=(30, 30),  # coordenada x,y (pixels)
    level=0,                  # nível de resolução (0 = full res)
    size=(1024, 1024)           # tamanho da janela (largura, altura)
)

region_rect = slide.read_rect(
    location=(30, 30),      # x, y em px na base
    size=(1024, 1024),            # largura, altura do recorte desejado
    resolution=0,               # alvo de resolução
    units="level",                  # unidade da resolução
)

region_rect == region

region = Image.fromarray(region, mode="RGB")

plt.imshow(region)
plt.axis("off")
plt.show()


################################################################################
# Lâmina inteira
################################################################################

level0_w, level0_h = slide.info.level_dimensions[0]
max_side = 1024
scale = max_side / max(level0_w, level0_h)
size = (max(1, int(level0_h * scale)), max(1, int(level0_w * scale)), 3)

thumb_np = slide.slide_thumbnail(units="level", resolution=0)
thumb_np.shape
thumb_np = resize(thumb_np, size, anti_aliasing=True)
thumb_np = (thumb_np * 255).astype('uint8')

thumb = Image.fromarray(thumb_np, mode="RGB")
thumb.size

plt.imshow(thumb)
plt.axis("off")
plt.show()
