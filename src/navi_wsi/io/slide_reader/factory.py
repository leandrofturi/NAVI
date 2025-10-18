from pathlib import Path
from tiatoolbox.wsicore.wsireader import WSIReader
from tiatoolbox.utils.exceptions import FileNotSupportedError
from .tiatoolbox_reader import TIAToolboxReader
from .czi_reader import CziReader


def get_image_reader(path):
    ext = Path(path).suffix.lower()
    if ext == ".czi":
        return CziReader(path)
    try:
        WSIReader.verify_supported_wsi(path)
        return TIAToolboxReader(path)
    except FileNotSupportedError:
        raise ValueError(f"Formato não suportado: {ext}")
