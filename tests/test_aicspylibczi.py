import sys
import numpy as np
from aicspylibczi import CziFile
from PIL import Image
import matplotlib.pyplot as plt

import matplotlib
matplotlib.use("TkAgg")


path = sys.argv[1]  # "PAD/E264810.czi"
path = "/home/lfurlam/Documentos/PAD/E264810.czi"

czi = CziFile(path)

dimensions = czi.get_dims_shape()
print(dimensions)
# 'A': (0, 3)
#   - Dimensão de amostras (Samples por pixel)
#   - Geralmente 3 = RGB (ou canais de cor no mesmo pixel)
#   - Eixo mais interno (último), usado para armazenar as amostras de cor

# 'X': (0, 2056)
#   - Dimensão espacial horizontal (largura da imagem)
#   - 0 até 2056 - largura ~ 2056 pixels

# 'Y': (0, 2464)
#   - Dimensão espacial vertical (altura da imagem)
#   - 0 até 2464 - altura ~ 2464 pixels

# 'C': (0, 1)
#   - Canal (Channel)
#   - Intervalo 0–1 -> apenas 1 canal presente (pode ser, por exemplo, uma fluorescência específica)
#   - Em imagens multicanais, seria algo como (0, 3) para 3 canais

# 'M': (0, 294)
#   - Mosaic index (tile index)
#   - Cada “tile” é uma peça de um mosaico grande
#   - O número varia por cena, indicando quantos blocos cada uma possui

# 'S': (0, 1)
#   - Scene index (índice da cena)
#   - Cada dicionário retornado representa uma cena (S=0, S=1, ...)
#   - Assim, o primeiro dicionário tem S=(0,1), o segundo S=(1,2), etc.

czi.dims
# 'SCMYXA'
# Ordem interna dos eixos no arquivo:
#   S = Scene
#   C = Channel
#   M = Mosaic
#   Y = Height
#   X = Width
#   A = Samples por pixel (ex: RGB)

czi.size
# (-1, -1, -1, -1, -1, -1)
# Retorna -1 quando as dimensões não são uniformes entre cenas (ex: cada cena tem um número diferente de mosaicos)
# Se todas as cenas fossem do mesmo tamanho, mostraria o tamanho real de cada dimensão



################################################################################
# Região
################################################################################


bboxes = czi.get_all_mosaic_tile_bounding_boxes()
tiles = []
for idx, (key, box) in enumerate(bboxes.items()):
    x, y, w, h = box.x, box.y, box.w, box.h
    kwargs = {"region": (x, y, w, h), "scale_factor": 1.0, "C": 0}
    tiles.append(kwargs)


tile = czi.read_mosaic(**tiles[100])  # sem S/M!
tile = np.squeeze(tile)
tile.shape
img = Image.fromarray(tile, mode="RGB")
img.size

plt.imshow(img)
plt.axis("off")
plt.show()



img, shp = czi.read_image(A=2, X=1024, Y=1024, C=0, S=0, M=200)
img.shape
img = np.squeeze(img)
img = Image.fromarray(img, mode="RGB")
img.size

plt.imshow(img)
plt.axis("off")
plt.show()


################################################################################
# Lâmina inteira
################################################################################

max_side = 1024
ti = czi.get_all_mosaic_tile_bounding_boxes()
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
