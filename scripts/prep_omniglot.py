"""Download Omniglot and build omniglot28.npz, as Repositorio Paper/data/omniglot_resized/resize_images.py does.

The authors copy images_background and images_evaluation into one folder (50 alphabets, 1623
characters, 20 drawings each) and run Image.open(f).resize((28, 28), resample=Image.LANCZOS). The
same call is made here, on the same files. Note: the PNGs are 1-bit (mode "1"), and for that mode
Pillow ignores the requested filter and uses nearest neighbour; this happens in their script too.

Output: pixels (1623, 20, 28, 28) uint8 with the values tf.image.decode_png gives (0 or 255),
characters ("alphabet/character", sorted), and the SHA-256 of the downloaded zips.
"""

import argparse
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

URL = "https://raw.githubusercontent.com/brendenlake/omniglot/master/python/{}.zip"
PARTS = ("images_background", "images_evaluation")


def download(cache):
    cache.mkdir(parents=True, exist_ok=True)
    blobs = {}
    for part in PARTS:
        path = cache / f"{part}.zip"
        if not path.is_file():
            print(f"Descargando {URL.format(part)}", flush=True)
            with urllib.request.urlopen(URL.format(part), timeout=120) as response:
                data = response.read()
            path.with_suffix(".tmp").write_bytes(data)
            path.with_suffix(".tmp").replace(path)
        blobs[part] = path.read_bytes()
    return blobs


def build(blobs):
    drawings = {}
    for part, blob in blobs.items():
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            for name in archive.namelist():
                parts = name.split("/")
                if len(parts) != 4 or not parts[3].endswith(".png"):
                    continue  # images_background/<alphabet>/<character>/<file>.png
                _, alphabet, character, filename = parts
                with archive.open(name) as f:
                    image = Image.open(io.BytesIO(f.read()))
                    image = image.resize((28, 28), resample=Image.LANCZOS)  # resize_images.py
                    pixels = np.array(image.convert("L"), dtype=np.uint8)  # mode "1" -> 0/255
                drawings.setdefault(f"{alphabet}/{character}", {})[filename] = pixels
    characters = sorted(drawings)
    counts = {len(drawings[c]) for c in characters}
    if len(characters) != 1623 or counts != {20}:
        raise ValueError(f"Se esperaban 1623 caracteres con 20 dibujos; hay {len(characters)} y {counts}")
    pixels = np.stack([np.stack([drawings[c][f] for f in sorted(drawings[c])]) for c in characters])
    return pixels, characters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/omniglot28.npz"))
    parser.add_argument("--cache", type=Path, help="Carpeta para los zip (por defecto, junto a --out).")
    args = parser.parse_args()
    if args.out.is_file():
        print(f"Ya existe {args.out}; no se vuelve a generar.")
        return
    blobs = download(args.cache or args.out.parent / "omniglot_zip")
    pixels, characters = build(blobs)
    sha = {part: hashlib.sha256(blob).hexdigest() for part, blob in blobs.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp.npz")
    np.savez_compressed(tmp, pixels=pixels, characters=np.array(characters),
                        zip_sha256=np.array([f"{p}:{h}" for p, h in sha.items()]))
    tmp.replace(args.out)
    print(f"{args.out}: {pixels.shape}, valores {sorted(np.unique(pixels).tolist())[:4]}...; sha256 {sha}")


if __name__ == "__main__":
    main()
