"""Cut full-resolution images from a manifest into fixed-size tiles and write a tile manifest.

Every tile inherits the split of its source image, so tiles of one photo never end up in two
splits (no leakage between neighbouring tiles). Train tiles overlap (train_stride < tile),
val/test tiles do not (eval_stride = tile), so every val/test pixel is evaluated exactly once.

Tile manifest columns (compatible with CrackDataset): dataset, id, image, mask, split,
parent_id, y, x, has_crack, crack_ratio, height, width, mask_format, shape_ok, img_channels,
plus metadata copied from the source manifest (group, uav_height_m, device) if present.

Run from the project root, e.g.:
    python -m crackseg.make_tiles --manifest manifests/zenodo_uav.csv --data_dir data/raw/zenodo \
        --out_dir data/tiles/zenodo_uav --out_manifest manifests/zenodo_uav_tiles.csv --workers 8
"""

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

META_COLUMNS = ("group", "uav_height_m", "device")      # przepisywane z manifestu źródłowego, jeśli istnieją


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    """start offsets along one axis; the last tile is shifted to the border so the whole axis is covered"""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def binarize(mask: np.ndarray, mask_format: str) -> np.ndarray:
    """mask of any supported format -> uint8 0/255"""
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask_format in ("0255", "gray"):
        return np.where(mask > 127, 255, 0).astype(np.uint8)
    if mask_format == "01":
        return np.where(mask > 0, 255, 0).astype(np.uint8)
    raise ValueError(f"unsupported mask_format {mask_format}")


def tile_one(job: dict) -> list[dict]:
    """cut one source image into tiles, write them, return tile rows"""
    row, cfg = job["row"], job["cfg"]
    data_dir, out_dir = Path(cfg["data_dir"]), Path(cfg["out_dir"])
    tile = cfg["tile"]
    stride = cfg["train_stride"] if row["split"] == "train" else cfg["eval_stride"]

    img = cv2.imread(str(data_dir / row["image"]), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(data_dir / row["mask"]), cv2.IMREAD_UNCHANGED)
    if img is None or mask is None:
        raise FileNotFoundError(f"cannot read {row['image']} or {row['mask']}")
    mask = binarize(mask, str(row["mask_format"]))
    if img.shape[:2] != mask.shape[:2]:
        raise ValueError(f"size mismatch image/mask for {row['id']}")

    h, w = img.shape[:2]
    if h < tile or w < tile:                                  #padding
        ph, pw = max(0, tile - h), max(0, tile - w)
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        h, w = img.shape[:2]

    split_dir = out_dir / row["split"]
    (split_dir / "images").mkdir(parents=True, exist_ok=True)
    (split_dir / "masks").mkdir(parents=True, exist_ok=True)


    rng = np.random.default_rng([cfg["seed"], job["index"]])
    img_ext = cfg["img_ext"]
    rows = []
    for y in tile_starts(h, tile, stride):
        for x in tile_starts(w, tile, stride):
            m = mask[y:y + tile, x:x + tile]
            ratio = float((m > 0).mean())
            has_crack = ratio > 0
            if row["split"] == "train" and not has_crack and rng.random() > cfg["neg_keep"]:
                continue                                      # część pustych kafli treningowych odrzucamy
            tid = f"{row['id']}__y{y:05d}_x{x:05d}"
            img_rel = Path(row["split"]) / "images" / f"{tid}.{img_ext}"
            mask_rel = Path(row["split"]) / "masks" / f"{tid}.png"
            if cfg["overwrite"] or not (out_dir / img_rel).exists():
                params = [cv2.IMWRITE_JPEG_QUALITY, cfg["jpeg_quality"]] if img_ext == "jpg" else []
                cv2.imwrite(str(out_dir / img_rel), img[y:y + tile, x:x + tile], params)
                cv2.imwrite(str(out_dir / mask_rel), m)
            rows.append({
                "dataset": cfg["dataset_name"], "id": tid,
                "image": img_rel.as_posix(), "mask": mask_rel.as_posix(), "split": row["split"],
                "parent_id": row["id"], "y": y, "x": x,
                "has_crack": has_crack, "crack_ratio": round(ratio, 6),
                **{k: row[k] for k in META_COLUMNS if k in row},
                "height": tile, "width": tile, "mask_format": "0255", "shape_ok": True, "img_channels": 3,
            })
    return rows


def make_tiles(manifest: Path, data_dir: Path, out_dir: Path, tile: int = 512, train_stride: int = 384,
               eval_stride: int | None = None, neg_keep: float = 1.0, img_ext: str = "jpg",
               jpeg_quality: int = 95, workers: int = 1, seed: int = 42, overwrite: bool = False) -> pd.DataFrame:
    eval_stride = eval_stride or tile
    if tile % 32:
        raise ValueError(f"tile must be divisible by 32, got {tile}")
    src = pd.read_csv(manifest, dtype={"mask_format": str}).sort_values("id").reset_index(drop=True)

    leak = src.groupby("id")["split"].nunique()
    if (leak > 1).any():
        raise ValueError(f"source images in more than one split: {leak[leak > 1].index.tolist()[:5]}")

    cfg = {"data_dir": str(data_dir), "out_dir": str(out_dir), "tile": tile, "train_stride": train_stride,
           "eval_stride": eval_stride, "neg_keep": neg_keep, "img_ext": img_ext, "jpeg_quality": jpeg_quality,
           "seed": seed, "overwrite": overwrite, "dataset_name": f"{src['dataset'].iloc[0]}_tiles"}
    jobs = [{"row": r, "cfg": cfg, "index": i} for i, r in enumerate(src.to_dict("records"))]

    rows = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for k, part in enumerate(ex.map(tile_one, jobs, chunksize=4), 1):
                rows += part
                if k % 100 == 0:
                    logger.info("tiled %d / %d images", k, len(jobs))
    else:
        for k, job in enumerate(jobs, 1):
            rows += tile_one(job)
            if k % 100 == 0:
                logger.info("tiled %d / %d images", k, len(jobs))

    df = pd.DataFrame(rows).sort_values(["split", "id"]).reset_index(drop=True)
    # kontrola: każde zdjęcie źródłowe ma kafle tylko w jednym splicie
    assert (df.groupby("parent_id")["split"].nunique() == 1).all(), "tiles of one image in several splits"
    assert df["id"].is_unique, "duplicate tile ids"
    return df


if __name__ == "__main__":
    from crackseg.logging_utils import setup_logging
    setup_logging()

    ap = argparse.ArgumentParser(description="Cut images from a manifest into tiles (run from the project root)")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--out_manifest", type=Path, required=True)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--train_stride", type=int, default=384, help="krok kafli treningowych (< tile = nakładka)")
    ap.add_argument("--eval_stride", type=int, default=None, help="krok kafli val/test (domyślnie = tile, bez nakładki)")
    ap.add_argument("--neg_keep", type=float, default=1.0, help="ułamek pustych kafli treningowych do zachowania")
    ap.add_argument("--img_ext", choices=("jpg", "png"), default="jpg")
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    df = make_tiles(a.manifest, a.data_dir, a.out_dir, a.tile, a.train_stride, a.eval_stride, a.neg_keep,
                    a.img_ext, a.jpeg_quality, a.workers, a.seed, a.overwrite)
    a.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out_manifest, index=False)
    summary = df.pivot_table(index="split", columns="has_crack", values="id", aggfunc="count", fill_value=0)
    logger.info("saved %s: %d tiles\n%s", a.out_manifest, len(df), summary.to_string())
