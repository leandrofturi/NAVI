import os
import sys
from pathlib import Path
from navi_wsi.io.slide_reader import export_patches


output_path = Path("runs/patches")
output_path.mkdir(parents=True, exist_ok=True)
current_directory = Path.cwd()
os.chdir(str(output_path))

wsi_path = sys.argv[1]

manifest = export_patches(
    wsi_path=wsi_path,
    out_dir=f"{wsi_path.split('/')[-1].split('.')[0]}",
    tile_size=512,
    overlap=256,
    use_tissue_mask=True,
)
print("Manifest salvo em:", manifest)

os.chdir(str(current_directory))
