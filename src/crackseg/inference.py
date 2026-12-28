import torch
import albumentations as A
import numpy as np
from crackseg.model import CrackSegModel
from crackseg.make_tiles import tile_starts
import cv2



_NORMALIZE = A.Normalize() #mean/std z imagenet (obiekt transformacji, tak jak w treningu)

def load_model(ckpt, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CrackSegModel.load_from_checkpoint(ckpt, map_location=device)
    model.eval()  # w trybie eval - statystyki z treniengu, nie średnia z batcha

    return model, device

def preprocess(img):
    return _NORMALIZE(image = img)["image"]



def gaussian(size, sigma=0.3):

    ''' okno gaussowskie - lepsza predykcja na środku (pewniejsza, przy brzegach rozmywamy)'''
    ax = np.linspace(-1, 1, size)
    g = np.exp(-ax**2/(2*sigma**2))
    return np.outer(g, g).astype(np.float32)




@torch.no_grad()                                 # bez gradientów: mniej pamięci, szybciej
def predict_tiled(model, img: np.ndarray, device: str, tile: int = 512, stride: int = 384,
                  batch: int = 4) -> np.ndarray:
    '''dzielenie na kafle + predykcja i jedna mapa prawdopodobieństw RGB uint8 (h, w, 3) -> mapa prawdopodobieństwa (h, w), kafle z nakładką sklejane oknem Gaussa'''
    h, w = img.shape[:2]
    img_p = cv2.copyMakeBorder(img, 0, max(0, tile - h), 0, max(0, tile - w), cv2.BORDER_REFLECT)
    x = preprocess(img_p)
    H, W = x.shape[:2]

    window = gaussian(tile)
    prob_sum = np.zeros((H, W), np.float32)      # suma prawdopodobieństw * wag
    w_sum = np.zeros((H, W), np.float32)         # suma wag
    coords = [(y, x0) for y in tile_starts(H, tile, stride) for x0 in tile_starts(W, tile, stride)]

    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        tiles = np.stack([x[y:y + tile, x0:x0 + tile] for y, x0 in chunk])        # (b, tile, tile, 3)
        t = torch.from_numpy(tiles).permute(0, 3, 1, 2).to(device)                # (b, 3, tile, tile)
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):        # fp16 jak w treningu
            logits = model(t)
        probs = torch.sigmoid(logits.float())[:, 0].cpu().numpy()                 # (b, tile, tile)  sigmoid przy przejściu z logitów na 01
        for (y, x0), p in zip(chunk, probs):
            prob_sum[y:y + tile, x0:x0 + tile] += p * window
            w_sum[y:y + tile, x0:x0 + tile] += window

    return (prob_sum / w_sum)[:h, :w]            # średnia ważona, bez paddingu


@torch.no_grad()
def predict_resized(model, img: np.ndarray, device: str, size: int = 512) -> np.ndarray:
    '''wariant "jak autorzy": całe zdjęcie zmniejszone do size x size -> predykcja -> wynik powiększony
    z powrotem do rozmiaru zdjęcia (dla modelu uczonego przez make_resized)'''
    h, w = img.shape[:2]
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)     # te same proporcje co w treningu
    t = torch.from_numpy(preprocess(small)).permute(2, 0, 1)[None].to(device)   # (1, 3, size, size)
    with torch.autocast(device_type="cuda", enabled=device == "cuda"):
        logits = model(t)
    prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)          # piksele zgodne z oryginałem
