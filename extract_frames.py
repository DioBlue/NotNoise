"""Reconstruct the released PNGs from the matching Internet Archive video files."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_frame(path, frame, strict):
    with Image.open(path) as image:
        pixels = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        if image.size != (frame["width"], frame["height"]) or pixels != frame["pixel_sha256"]:
            raise ValueError(f"Frame pixel mismatch for {path.name} at PTS {frame['pts']}")
    exact = file_hash(path) == frame["image_sha256"]
    if strict and not exact:
        raise ValueError(f"PNG encoding mismatch for {path.name}")
    return exact


def extract(args, film, frames):
    candidates = sorted(args.videos.rglob(film["filename"]))
    video = next((p for p in candidates if p.is_file() and p.stat().st_size == film["size_bytes"]
                  and file_hash(p) == film["sha256"]), None)
    if video is None:
        raise ValueError(f"Missing matching source for {film['title']}: {film['download_url']}")
    groups = defaultdict(list)
    exact_count = 0
    for frame in frames:
        dest = args.output / frame["filename"]
        if dest.exists():
            exact_count += verify_frame(dest, frame, args.strict_png)
        else:
            groups[(frame["copyts"], frame["input_seek_seconds"], frame["time_base"])].append(frame)
    for (copyts, seek, time_base), group in groups.items():
        group.sort(key=lambda f: f["pts"])
        selection = "+".join(f"eq(pts,{frame['pts']})" for frame in group)
        command = [args.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-threads", "2"]
        if copyts:
            command.append("-copyts")
        if seek is not None:
            command.extend(["-ss", str(seek)])
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            subprocess.run(command + ["-i", str(video), "-map", "0:v:0", "-an", "-vf",
                           f"settb={time_base},select='{selection}'", "-fps_mode", "vfr",
                           "-frames:v", str(len(group)), "-c:v", "png", "-threads", "2",
                           str(Path(tmp) / "%04d.png")], check=True)
            paths = sorted(Path(tmp).glob("*.png"))
            if len(paths) != len(group):
                raise ValueError(f"Decoded {len(paths)} of {len(group)} expected frames from {video.name}")
            for path, frame in zip(paths, group, strict=True):
                exact_count += verify_frame(path, frame, args.strict_png)
                shutil.move(path, args.output / frame["filename"])
    print(f"{film['film_id']} {film['title']} | RGB {len(frames)}/{len(frames)} | PNG {exact_count}/{len(frames)}", flush=True)


def main():
    films = json.loads((ROOT / "metadata/films.json").read_text("utf8"))
    frames = [json.loads(line) for line in (ROOT / "metadata/frames.jsonl").read_text("utf8").splitlines()]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=ROOT / "datasets/videos")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/frames")
    parser.add_argument("--film", choices=[film["film_id"] for film in films])
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--strict-png", action="store_true", help="Require the reference PNG byte hash as well as RGB")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for film in films:
        if args.film is None or args.film == film["film_id"]:
            extract(args, film, [f for f in frames if f["film_id"] == film["film_id"]])


if __name__ == "__main__":
    main()

