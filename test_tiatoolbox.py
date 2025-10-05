import sys
from tiatoolbox.wsicore.wsireader import WSIReader
import matplotlib.pyplot as plt

import matplotlib
matplotlib.use("TkAgg")


path = sys.argv[1]  # "PAD/E264810.czi"

wsi = WSIReader.open(path)
print(wsi)
print(wsi.info)


################################################################################
# Região
################################################################################

# Pega um retângulo a partir de (x, y) no nível nativo, com tamanho (w, h)
# e reamostra para ~0.5 µm/px (bem nítido) ou 2.0 µm/px (mais leve).
region = wsi.read_rect(
    location=(10000, 10000),      # x, y em px na base
    size=(1024, 1024),            # largura, altura do recorte desejado
    resolution=0.5,               # alvo de resolução
    units="mpp",                  # unidade da resolução
)
plt.imshow(region)
plt.axis("off")
plt.show()


################################################################################
# Lâmina inteira
################################################################################

thumb = wsi.slide_thumbnail(resolution=5.0, units="mpp")
plt.imshow(thumb)
plt.axis("off")
plt.show()
