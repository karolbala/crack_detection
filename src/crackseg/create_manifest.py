from typing import List, Literal
import logging
from pathlib import Path, PureWindowsPath
import argparse
import numpy as np
import cv2
import pandas as pd


'''
manifest structure;
dataset - collector name (e.g. deep_crack, zenodo_uav)
id - simple sample (image-mask) identifier (key)
image - relative image path from /data dir
mask - relative mask path from /data dir
split - train / val / test; official split kept
height - sample height
width - sample width
mask_format - how mask encodes class - "01", "0255" or "gray"
group, uav_height_m, device - optional, only for datasets that provide them (zenodo_uav)


code should be run from base project directory
'''
FileType = Literal["*.png", "*.jpg", "*.tiff", "*.jpeg"]

logger = logging.getLogger(__name__)


def pair_sample_by_id(img_dir: Path, mask_dir: Path, img_filetype: FileType, mask_filetype: FileType) -> List[tuple[Path, Path]]:
    '''Pairs samples by id's, returns warning for orphan samples'''


    pairs = []
    all_img_paths = sorted(img_dir.glob(img_filetype))
    all_mask_paths = sorted(mask_dir.glob(mask_filetype))
    imgs = {i.stem: i for i in all_img_paths}
    masks = {m.stem: m for m in all_mask_paths}

    matching_ids = imgs.keys() & masks.keys()
    img_orphans = imgs.keys() - masks.keys()  # obrazy bez maski
    mask_orphans = masks.keys() - imgs.keys()  # maski bez obrazu

    if img_orphans:
        logger.warning("%d images without mask: %s", len(img_orphans), sorted(img_orphans)[:10])
    if mask_orphans:
        logger.warning("%d masks without image: %s", len(mask_orphans), sorted(mask_orphans)[:10])

    for sample_id in sorted(matching_ids):
        img = imgs[sample_id]
        mask = masks[sample_id]
        pairs.append((sample_id, img, mask))
        logger.debug("paired %s", sample_id)

    logger.info("%s: paired %d samples", img_dir, len(pairs))
    return pairs



def inspect_sample(img: Path, mask: Path) -> dict:
    '''Returns pair metadata (size, mask format etc.)'''

    img_cv2 = cv2.imread(str(img), cv2.IMREAD_UNCHANGED)
    mask_cv2 = cv2.imread(str(mask), cv2.IMREAD_UNCHANGED)
    if img_cv2 is None:
        raise FileNotFoundError(f"failed to load image {img}")
    if mask_cv2 is None:
        raise FileNotFoundError(f"failed to load mask {mask}")


    #size
    img_height, img_width = img_cv2.shape[:2]
    shape_ok = img_cv2.shape[:2] == mask_cv2.shape[:2]


    #number of channels
    img_channels = 1 if img_cv2.ndim == 2 else img_cv2.shape[2]

    #mask format
    values = np.unique(mask_cv2)
    values_set = set(values.tolist())
    if values_set <= {0,1}:
        mask_format = "01"
    elif values_set <= {0,255}:
        mask_format = "0255"
    else:
        mask_format = "gray"


    return {
        "height": img_height,
        "width": img_width,
        "mask_format": mask_format,
        "shape_ok": shape_ok,
        "img_channels": img_channels
    }


def assign_split(ids_list, val_frac = 0.15, test_frac = 0 , seed = 42):  #test docelowo 0 bo mam podzielone na wejściu (tne tylko traina)
    ids_sorted = sorted(ids_list)
    permutations = np.random.default_rng(seed).permutation(len(ids_sorted))
    test = round(test_frac * len(ids_sorted))
    val = round(val_frac * len(ids_sorted))

    shuffled = [ids_sorted[i] for i in permutations]
    test_ids = shuffled[:test]
    val_ids = shuffled[test:test + val]
    train_ids = shuffled[test + val:]

    splits = {i: "test" for i in test_ids}
    splits |= {i: "val" for i in val_ids}   #łączenie słowników
    splits |= {i: "train" for i in train_ids}

    return [splits[i] for i in ids_list]   #returning list for furhter pandas processing (not treating id columnd as index)



def deep_crack(data_dir: Path):   #collector
    '''returns list with complex inforamtion about DeepCrack dataset initial split'''
    out = []
    for split in ("train", "test"):
        pairs = pair_sample_by_id(data_dir / f"{split}_img", data_dir / f"{split}_lab", "*.jpg", "*.png")
        out += [(sid, img, mask, split) for sid, img, mask in pairs]
    return out


# Multi-Source Pavement Crack Segmentation Dataset (Zenodo, v1.0.0) - tylko UAV 10-50 m
ZENODO_UAV_GROUPS = (
    "uav_10_Meter", "uav_15_Meter", "uav_20_Meter", "uav_25_Meter", "uav_30_Meter",
    "uav_35_Meter", "uav_40_Meter", "uav_45_Meter", "uav_50_Meter",
)


def _index_files(root: Path, pattern: str, parent_name: str | None = None) -> dict[str, Path]:
    """file name -> path for all files under root matching pattern (optionally only in folders named parent_name)"""
    out = {}
    for p in root.rglob(pattern):
        if parent_name is None or p.parent.name.lower() == parent_name.lower():
            out[p.name] = p
    return out


def zenodo_uav(data_dir: Path, groups=ZENODO_UAV_GROUPS):   #collector
    """Official train/val/test split of the authors (splits/final_split_all_groups.csv), filtered to UAV groups.

    Files are found by name anywhere under data_dir, so the archives can be unpacked in any layout.
    Rows whose files are missing (archive not downloaded/unpacked) are skipped with a warning per group.
    """
    split_csvs = list(data_dir.rglob("final_split_all_groups.csv"))
    if not split_csvs:
        raise FileNotFoundError(f"final_split_all_groups.csv not found under {data_dir} - unpack splits.zip there")
    meta = pd.read_csv(split_csvs[0])
    meta = meta[meta["group"].isin(groups)]

    images = _index_files(data_dir, "*.jpg")
    masks = _index_files(data_dir, "*.png", parent_name="Masks")

    out, missing = [], {}
    for row in meta.itertuples(index=False):
        img = images.get(PureWindowsPath(row.image_path).name)      # just a name not full path
        mask = masks.get(PureWindowsPath(row.mask_path).name)
        if img is None or mask is None:
            missing[row.group] = missing.get(row.group, 0) + 1
            continue
        extra = {"group": row.group, "uav_height_m": row.uav_height_m, "device": row.device}
        out.append((row.image_id, img, mask, row.split, extra))

    if missing:
        logger.warning("skipped samples with missing files (archive not unpacked?): %s", missing)
    if not out:
        raise ValueError(f"no samples found under {data_dir} for groups {groups}")
    logger.info("zenodo_uav: %d samples, groups: %s", len(out),
                pd.Series([e["group"] for *_, e in out]).value_counts().to_dict())
    return out


COLLECTORS = {"deep_crack": deep_crack, "zenodo_uav": zenodo_uav}


def build_manifests(dataset, data_dir: Path, val_frac = 0.15, test_frac = 0, seed = 45):
    '''builds csv with comprehensive inforamtion about dataset'''
    samples = dataset(data_dir)
    rows = []
    for k, (sid, img, mask, split, *extra) in enumerate(samples, 1):     # extra = opcjonalny słownik metadanych z kolektora
        rows.append({"dataset": dataset.__name__,
                     "id": sid,
                     "image": img.relative_to(data_dir).as_posix(),
                     "mask": mask.relative_to(data_dir).as_posix(),
                     "split": split,
                     **(extra[0] if extra else {}),
                     **inspect_sample(img, mask)})
        if k % 200 == 0:
            logger.info("inspected %d / %d", k, len(samples))

    df = pd.DataFrame(rows)
    no_split = df["split"].isna()
    if no_split.all():
        # zbiór bez podziału -> losujemy train/val/test
        df["split"] = assign_split(df["id"].tolist(), val_frac=val_frac, test_frac=test_frac, seed=seed)
    elif not (df["split"] == "val").any():
        # oficjalny podział train/test -> val tylko z train, test bez zmian
        is_train = df["split"] == "train"
        df.loc[is_train, "split"] = assign_split(df.loc[is_train, "id"].tolist(), val_frac=val_frac, seed=seed)

    # else: pełny oficjalny podział train/val/test -> nic nie losujemy

    return df.sort_values(["split", "id"]).reset_index(drop=True)





if __name__ == "__main__":
    from crackseg.logging_utils import setup_logging
    setup_logging()

    ap = argparse.ArgumentParser(description="Build a dataset manifest (run from the project root)")
    ap.add_argument("dataset", choices=COLLECTORS)
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    df = build_manifests(COLLECTORS[args.dataset], args.data_dir)

    bad = df[~df["shape_ok"]]
    if not bad.empty:
        raise SystemExit(f"{len(bad)} pairs with image/mask size mismatch, e.g. {bad['id'].tolist()[:5]} - manifest not saved")
    if df["id"].duplicated().any():
        raise SystemExit("duplicate ids - manifest not saved")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    logger.info("saved %s: %d rows, splits %s, mask formats %s", args.out, len(df),
                df["split"].value_counts().to_dict(), df["mask_format"].value_counts().to_dict())
    if "group" in df:
        logger.info("per group/split:\n%s", df.pivot_table(index="group", columns="split", values="id", aggfunc="count").to_string())