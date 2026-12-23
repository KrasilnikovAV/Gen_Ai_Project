"""Merge local recipe datasets with equal selection until a source runs out."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import io
import json
from pathlib import Path
import random

from PIL import Image, ImageOps

from build_recipe_dataset import SEED, image_fingerprint, title_key, write_dataset


def read_dataset(folder):
    for line in (folder / "recipes.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        path = (folder / row["image_path"]).resolve(strict=True)
        if not path.is_relative_to(folder.resolve()):
            raise ValueError(f"Image outside dataset: {path}")
        yield row, path


def load_sources(inputs):
    queues = defaultdict(list)
    for folder in inputs:
        for row, path in read_dataset(folder):
            queues[row["source"]].append((row, path))
    rng = random.Random(SEED)
    for rows in queues.values():
        rng.shuffle(rows)
    return {source: deque(rows) for source, rows in queues.items()}


def candidate(entries, seen, errors, min_size=(600, 1000)):
    while entries:
        row, file = entries.popleft()
        title = title_key(row["title"])
        if title in seen["title"] or row["id"] in seen["id"]:
            errors["duplicate_recipe"] += 1
            continue
        image_bytes = file.read_bytes()
        digest = hashlib.sha256(image_bytes).hexdigest()
        if digest != row["image_sha256"]:
            raise ValueError(f"Photo checksum mismatch: {file}")
        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                image.load()
                image = ImageOps.exif_transpose(image)
                short, long = sorted(image.size)
                if short < min_size[0] or long < min_size[1]:
                    errors["low_resolution"] += 1
                    continue
                fingerprint = image_fingerprint(image)
        except OSError:
            errors["invalid_image"] += 1
            continue
        if digest in seen["sha256"] or fingerprint in seen["fingerprint"]:
            errors["duplicate_image"] += 1
            continue
        for key, value in [("title", title), ("id", row["id"]), ("sha256", digest),
                           ("fingerprint", fingerprint)]:
            seen[key].add(value)
        return row, image_bytes, file.suffix
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--target", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=Path("dataset-multisource"))
    parser.add_argument("--append-from", nargs=2, metavar=("DATASET", "SOURCE"),
                        help="Keep one base dataset and append unique rows of this source from DATASET")
    args = parser.parse_args()
    if args.target < 1:
        parser.error("--target must be positive")
    input_folders = args.inputs.copy()
    extra = None
    if args.append_from:
        if len(args.inputs) != 1:
            parser.error("--append-from needs exactly one base dataset")
        input_folders.append(Path(args.append_from[0]))
        source = args.append_from[1]
        extra = deque(entry for entry in read_dataset(input_folders[-1]) if entry[0]["source"] == source)
        if not extra:
            parser.error(f"Source not found in supplemental dataset: {source}")
    if any(args.output.resolve() == folder.resolve() for folder in input_folders):
        parser.error("--output must be distinct from inputs")
    queues = load_sources(args.inputs) if extra is None else {}
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "recipes.jsonl").exists():
        parser.error("Choose a new output directory to keep the previous dataset")
    (args.output / "images").mkdir(exist_ok=True)
    seen = defaultdict(set)
    errors = Counter()
    rows = []

    def save(entry):
        row, image_bytes, suffix = entry
        photo = Path("images") / (row["id"] + suffix)
        (args.output / photo).write_bytes(image_bytes)
        row["image_path"] = photo.as_posix()
        rows.append(row)

    if extra is not None:
        base = deque(read_dataset(args.inputs[0]))
        if len(base) > args.target:
            parser.error("--target cannot be smaller than the base dataset")
        while base:
            entry = candidate(base, seen, errors)
            if entry is not None:
                save(entry)
        while extra and len(rows) < args.target:
            entry = candidate(extra, seen, errors, min_size=(200, 200))
            if entry is not None:
                save(entry)

    while queues and len(rows) < args.target:
        for source in list(queues):
            entry = candidate(queues[source], seen, errors)
            if entry is None:
                del queues[source]
                continue
            save(entry)
            if len(rows) == args.target:
                break
    stats = write_dataset(args.output, rows, errors, args.output, [], preserve_splits=extra is not None)
    for folder in input_folders:
        metadata = json.loads((folder / "stats.json").read_text(encoding="utf-8"))
        stats["exports"].update(metadata.get("exports", {}))
    stats.update(requested_rows=args.target, remaining_rows=args.target - len(rows))
    stats["below_1000x600"] = sum(
        min(r["image_width"], r["image_height"]) < 600
        or max(r["image_width"], r["image_height"]) < 1000
        for r in rows
    )
    (args.output / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Collected {len(rows)} of {args.target}.", flush=True)


if __name__ == "__main__":
    main()
