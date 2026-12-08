"""Search rotations and translations of a key mask for minimum overlap."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

from release_data import ROOT, records


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


SEED = 20261208


def place(key, qid):
    y0, x0 = np.nonzero(key)
    y0 -= (y0.min() + y0.max()) // 2
    x0 -= (x0.min() + x0.max()) // 2
    rng = np.random.default_rng(int(digest([SEED, qid])[:16], 16))
    best, ties = key.size + 1, 0
    # Three integer shears are bijections of the pixel lattice. No interpolation,
    # padding, trimming, or pixel-count correction is needed after rotation.
    for deg in range(0, 360, 2):
        quarter = (deg + 45) // 90
        x, y = [(x0,y0), (-y0,x0), (-x0,-y0), (y0,-x0)][quarter % 4]
        angle = np.deg2rad(deg - 90 * quarter)
        shear = -np.tan(angle / 2)
        x = x + np.rint(shear*y).astype(int)
        y = y + np.rint(np.sin(angle)*x).astype(int)
        x = x + np.rint(shear*y).astype(int)
        x -= x.min()
        y -= y.min()
        h, w = y.max()+1, x.max()+1
        if h > key.shape[0] or w > key.shape[1]:
            continue
        mask = np.zeros((h,w), dtype=np.float32)
        mask[y,x] = 1
        assert int(mask.sum()) == len(x)
        corr = np.rint(fftconvolve(key.astype('f'), mask[::-1,::-1], mode='valid')).astype(int)
        value = int(corr.min())
        if value > best:
            continue
        if value < best:
            best, ties = value, 0
        candidates = np.argwhere(corr == best)
        count = len(candidates)
        ties += count
        if rng.integers(ties) < count:
            dy, dx = candidates[rng.integers(count)]
            result = np.zeros_like(key)
            result[y+dy,x+dx] = True
            transform = dict(angle=deg, left=int(dx), top=int(dy))
    assert result.sum() == key.sum() and (result & key).sum() == best
    return result, transform, best, ties



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query_id")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    regions = {r["query_id"]: r for r in records("regions.jsonl")}
    if args.query_id not in regions:
        parser.error("Unknown query ID")
    masks = regions[args.query_id]["masks"]
    def load(name):
        with Image.open(ROOT / "metadata/masks" / masks[name]) as image:
            return np.asarray(image) > 0
    mask, transform, overlap, ties = place(load("holder") | load("aspect"), args.query_id)
    with args.output.open("xb") as stream:
        Image.fromarray(mask).save(stream, format="PNG")
    print(json.dumps(dict(transform=transform, area=int(mask.sum()), overlap=overlap, tied_placements=ties)))


if __name__ == "__main__":
    main()
