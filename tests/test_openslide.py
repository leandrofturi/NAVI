import sys
import openslide
import matplotlib.pyplot as plt

import matplotlib
matplotlib.use("TkAgg")


slide_path = sys.argv[1]  # "CMB-MEL/MSB-00045-01-02.svs"
slide_path = (
    "/home/lfurlam/Documentos/TCGA-SKCM/download/"
    "PKG-Biobank_CMB-MEL_v5/CMB-MEL/MSB-00045-01-02.svs"
)

slide = openslide.OpenSlide(slide_path)

for k, v in slide.properties.items():
    print(f"{k}: {v}")

print("")
print("Níveis disponíveis:", slide.level_count)
print("Dimensão em cada nível:", slide.level_dimensions)
print("Downsampling por nível:", slide.level_downsamples)


###############################################################################
# Região
###############################################################################

region = slide.read_region(
    location=(30000, 30000),  # coordenada x,y (pixels)
    level=0,                  # nível de resolução (0 = full res)
    size=(512, 512)           # tamanho da janela (largura, altura)
)

region = region.convert("RGB")

plt.imshow(region)
plt.axis("off")
plt.show()


###############################################################################
# Lâmina inteira
###############################################################################

level = slide.level_count - 1
print("Nível escolhido:", level)
print("Dimensão:", slide.level_dimensions[level])

thumbnail = slide.read_region(
    location=(0, 0),
    level=level,
    size=slide.level_dimensions[level]
).convert("RGB")

plt.figure(figsize=(10, 10))
plt.imshow(thumbnail)
plt.axis("off")
plt.show()
