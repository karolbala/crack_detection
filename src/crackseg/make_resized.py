"""Shrink whole images from a manifest to one fixed size (the way the Zenodo dataset authors trained)
and write a manifest of the resized copies - a baseline to compare with native-resolution tiles.

Each image keeps its original split. The mask is shrunk with INTER_AREA (fraction of crack pixels
in each new pixel) and binarised with --mask_min_cover: 0 = a new pixel is a crack if it covers
any crack at all, so thin cracks survive the ~7-9x shrink as 1-2 px lines.

Output manifest columns (compatible with CrackDataset): dataset, id, image, mask, split, parent_id,
has_crack, crack_ratio, height, width, mask_format, shape_ok, img_channels, plus group/uav_height_m/device.

Run from the project root, e.g.:
    python -m crackseg.make_resized --manifest manifests/zenodo_uav.csv --data_dir data/raw/zenodo \
        --out_dir data/resized/zenodo_uav_512 --out_manifest manifests/zenodo_uav_resized512.csv --workers 4
"""

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from crackseg.make_tiles import binarize, META_COLUMNS

logger = logging.getLogger(__name__)


def resize_one(job: dict) -> dict:
    """shrink one image + mask to (size, size), write them, return the manifest row"""
    row, cfg = job["row"], job["cfg"]
    data_dir, out_dir, size = Path(cfg["data_dir"]), Path(cfg["out_dir"]), cfg["size"]

    img = cv2.imread(str(data_dir / row["image"]), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(data_dir / row["mask"]), cv2.IMREAD_UNCHANGED)
    if img is None or mask is None:
        raise FileNotFoundError(f"cannot read {row['image']} or {row['mask']}")
    mask = binarize(mask, str(row["mask_format"]))
    if img.shape[:2] != mask.shape[:2]:
        raise ValueError(f"size mismatch image/mask for {row['id']}")

    # zmniejszenie całego zdjęcia do kwadratu size x size (proporcje NIE są zachowane - jak przy image_size=512)
    img_s = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    cover = cv2.resize(mask.astype(np.float32) / 255.0, (size, size), interpolation=cv2.INTER_AREA)  # ułamek pęknięcia w pikselu
    mask_s = np.where(cover > cfg["mask_min_cover"], 255, 0).astype(np.uint8)

    img_rel = Path(row["split"]) / "images" / f"{row['id']}.{cfg['img_ext']}"
    mask_rel = Path(row["split"]) / "masks" / f"{row['id']}.png"
    (out_dir / img_rel).parent.mkdir(parents=True, exist_ok=True)
    (out_dir / mask_rel).parent.mkdir(parents=True, exist_ok=True)
    if cfg["overwrite"] or not (out_dir / img_rel).exists():
        params = [cv2.IMWRITE_JPEG_QUALITY, cfg["jpeg_quality"]] if cfg["img_ext"] == "jpg" else []
        cv2.imwrite(str(out_dir / img_rel), img_s, params)
        cv2.imwrite(str(out_dir / mask_rel), mask_s)

    ratio = float((mask_s > 0).mean())
    return {
        "dataset": cfg["dataset_name"], "id": row["id"],
        "image": img_rel.as_posix(), "mask": mask_rel.as_posix(), "split": row["split"],
        "parent_id": row["id"], "has_crack": ratio > 0, "crack_ratio": round(ratio, 6),
        **{k: row[k] for k in META_COLUMNS if k in row},
        "orig_height": img.shape[0], "orig_width": img.shape[1],
        "height": size, "width": size, "mask_format": "0255", "shape_ok": True, "img_channels": 3,
    }


def make_resized(manifest: Path, data_dir: Path, out_dir: Path, size: int = 512, mask_min_cover: float = 0.0,
                 img_ext: str = "jpg", jpeg_quality: int = 95, workers: int = 1, overwrite: bool = False) -> pd.DataFrame:
    if size % 32:
        raise ValueError(f"size must be divisible by 32, got {size}")
    src = pd.read_csv(manifest, dtype={"mask_format": str}).sort_values("id").reset_index(drop=True)
    cfg = {"data_dir": str(data_dir), "out_dir": str(out_dir), "size": size, "mask_min_cover": mask_min_cover,
           "img_ext": img_ext, "jpeg_quality": jpeg_quality, "overwrite": overwrite,
           "dataset_name": f"{src['dataset'].iloc[0]}_resized{size}"}
    jobs = [{"row": r, "cfg": cfg} for r in src.to_dict("records")]

    rows = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for k, r in enumerate(ex.map(resize_one, jobs, chunksize=4), 1):
                rows.append(r)
                if k % 200 == 0:
                    logger.info("resized %d / %d images", k, len(jobs))
    else:
        for k, job in enumerate(jobs, 1):
            rows.append(resize_one(job))
            if k % 200 == 0:
                logger.info("resized %d / %d images", k, len(jobs))

    df = pd.DataFrame(rows).sort_values(["split", "id"]).reset_index(drop=True)
    assert df["id"].is_unique, "duplicate ids"
    return df


if __name__ == "__main__":
    from crackseg.logging_utils import setup_logging
    setup_logging()

    ap = argparse.ArgumentParser(description="Shrink whole images to one size (baseline like the dataset authors)")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--out_manifest", type=Path, required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--mask_min_cover", type=float, default=0.0,
                    help="piksel maski = pęknięcie, gdy udział pęknięcia > tej wartości (0 = jakikolwiek)")
    ap.add_argument("--img_ext", choices=("jpg", "png"), default="jpg")
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    df = make_resized(a.manifest, a.data_dir, a.out_dir, a.size, a.mask_min_cover,
                      a.img_ext, a.jpeg_quality, a.workers, a.overwrite)
    a.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out_manifest, index=False)
    logger.info("saved %s: %d images\n%s", a.out_manifest, len(df),
                df.groupby("split")["crack_ratio"].describe()[["count", "mean"]].to_string())
