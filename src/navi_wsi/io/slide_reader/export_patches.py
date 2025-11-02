import csv
from pathlib import Path
from PIL import Image
from .factory import get_image_reader


def export_patches(
    wsi_path: str | Path,
    out_dir: str | Path,
    level: int = None,
    tile_size: int = 512,
    overlap: int = 256,
    use_tissue_mask: bool = True,
    mask_kwargs: dict = {},
    img_format: str = "png",  # jpg tambem funciona
    jpeg_quality: int = 92,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reader = get_image_reader(wsi_path)
    reader.load()
    if use_tissue_mask:
        reader.tissue_mask(**mask_kwargs)

    stride = tile_size - overlap  # 512 - 256 = 256
    _levels = range(reader.level_count)
    if level is not None:
        _levels = [level]
    print(f"Levels: {_levels}")

    for _level in _levels:
        rects = reader.get_tile_grid(
            tile_size=tile_size, level=_level, stride=stride
        )

        stem = Path(wsi_path).stem
        manifest_path = out_dir / f"{stem}_manifest.csv"
        with open(manifest_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=[
                "wsi_id", "level", "x", "y", "w", "h", "tile_size", "stride",
                "filename"
            ])
            writer.writeheader()

            for (x, y, w, h) in rects:
                patch = reader.read_region((x, y, w, h), _level)
                img = Image.fromarray(patch[:, :, :3])
                fname = f"{stem}_L{_level}_x{x}_y{y}_w{w}_h{h}.{img_format}"
                save_kwargs = {}
                if img_format.lower() == "jpg":
                    save_kwargs["quality"] = jpeg_quality
                    save_kwargs["optimize"] = True
                img.save(out_dir / fname, **save_kwargs)

                writer.writerow({
                    "wsi_id": stem, "level": _level,
                    "x": x, "y": y, "w": w, "h": h,
                    "tile_size": tile_size, "stride": stride,
                    "filename": fname
                })

        return manifest_path
