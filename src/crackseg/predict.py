import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
import cv2 as cv

from crackseg.inference import predict_tiled, predict_resized, load_model


IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

def list_available_images(path: Path) -> List[Path]:
    '''Albo 1 plik albo folder'''
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)  #posortowana lista wszytkich zdjec z wybranym rozszerzeniem



def load_image(path: Path) -> np.ndarray | None:
    '''zdjęcie jako RGB uint8; None, jeśli nie da się wczytać'''
    img = cv.imread(str(path))
    if img is None:
        return None
    return cv.cvtColor(img, cv.COLOR_BGR2RGB)


def save_outputs(out: Path, name: str, prob: np.ndarray, threshold: float) -> np.ndarray:
    '''zapis prawdopodobieństwa (0-255) i maski (0/255) jako PNG o nazwie zdjęcia; zwraca maskę'''
    mask = prob > threshold
    cv.imwrite(str(out / "prob" / f"{name}.png"), (prob * 255).astype(np.uint8))
    cv.imwrite(str(out / "mask" / f"{name}.png"), mask.astype(np.uint8) * 255)
    return mask

def write_params(out: Path, params: dict) -> None:
    '''parametry przebiegu obok wyników - żeby dało się go odtworzyć'''
    params = {**params, "date": datetime.now().isoformat(timespec="seconds")}
    (out / "params.json").write_text(json.dumps(params, indent=2, ensure_ascii=False, default=str),
                                     encoding="utf-8")

def run(ckpt: str, input: str, out: str, threshold: float = 0.5,
        tile: int = 512, stride: int = 384, batch: int = 4, resize: int = 0) -> None:
    '''zdjęcia -> model -> predykcja każdego zdjęcia -> zapis masek i params.json'''
    out = Path(out)
    (out / "prob").mkdir(parents=True, exist_ok=True)
    (out / "mask").mkdir(parents=True, exist_ok=True)

    images = list_available_images(Path(input))
    print(f"zdjęć: {len(images)}")

    model, device = load_model(ckpt)
    write_params(out, {"ckpt": ckpt, "input": input, "threshold": threshold,
                       "tile": tile, "stride": stride, "batch": batch, "resize": resize, "device": device,
                       "n_images": len(images)})

    for i, path in enumerate(images, 1):
        t0 = time.time()
        img = load_image(path)
        if img is None:
            print(f"pominięte (nie da się wczytać): {path.name}")
            continue
        if resize:                                   # model uczony na całych zdjęciach zmniejszonych do resize x resize
            prob = predict_resized(model, img, device, size=resize)
        else:                                        # model uczony na kaflach w natywnej rozdzielczości
            prob = predict_tiled(model, img, device, tile=tile, stride=stride, batch=batch)
        mask = save_outputs(out, path.stem, prob, threshold)
        print(f"{i}/{len(images)} {path.name}: {time.time() - t0:.1f} s, pęknięcia {mask.mean() * 100:.3f}% px")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="inferencja modelu pęknięć na zdjęciach")
    parser.add_argument("--ckpt", required=True, help="checkpoint Lightning (.ckpt)")
    parser.add_argument("--input", required=True, help="zdjęcie albo folder ze zdjęciami")
    parser.add_argument("--out", required=True, help="folder wyników")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--stride", type=int, default=384)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--resize", type=int, default=0,
                        help="0 = kafle (domyślnie); np. 512 = całe zdjęcie zmniejszone do 512x512 (model z make_resized)")
    return parser


def main():
    args = build_parser().parse_args()
    run(**vars(args))      # nazwy argumentów CLI = nazwy parametrów run()


if __name__ == "__main__":
    main()
