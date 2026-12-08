"""Render the four visual conditions from the source frames and reviewed masks."""
import argparse
import hashlib
import io
from pathlib import Path

from PIL import Image, ImageChops

from release_data import ROOT, records


def render(rgb, masks):
    key = ImageChops.lighter(masks["holder"], masks["aspect"])
    gray = Image.new("RGB", rgb.size, (128, 128, 128))
    return {
        "V_full": rgb,
        "V_key": Image.composite(gray, rgb, key),
        "V_sham": Image.composite(rgb, gray, key),
        "V_equal_area": Image.composite(gray, rgb, masks["equal_area"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=ROOT / "datasets/frames")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/regions")
    args = parser.parse_args()
    files = {r["image_sha256"]: r["filename"] for r in records("frames.jsonl")}
    queries = {r["id"]: files[r["image_sha256"]] for r in records("queries.jsonl")}
    total = 0
    for row in records("regions.jsonl"):
        qid = row["query_id"]
        with Image.open(args.frames / queries[qid]) as frame:
            rgb = frame.convert("RGB")
        masks = {}
        for kind, name in row["masks"].items():
            with Image.open(ROOT / "metadata/masks" / name) as mask:
                masks[kind] = mask.convert("L").point(lambda p: 255 if p else 0)
        folder = args.output / qid
        folder.mkdir(parents=True, exist_ok=True)
        for condition, image in render(rgb, masks).items():
            encoded = io.BytesIO()
            image.save(encoded, format="PNG", compress_level=6)
            payload = encoded.getvalue()
            if hashlib.sha256(payload).hexdigest() != row["variant_sha256"][condition]:
                raise ValueError(f"Rendered PNG differs from the reference for {qid} {condition}")
            (folder / (condition + ".png")).write_bytes(payload)
            total += 1
    print(f"Verified {total} visual inputs")


if __name__ == "__main__":
    main()

