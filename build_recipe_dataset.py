"""Build a local Russian recipe dataset from published source exports."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
from itertools import islice
import json
from pathlib import Path
import random
import re
import threading
import time
from urllib.parse import urlparse

from PIL import Image, ImageOps
import pyarrow.parquet as pq
import requests


UNITOOLS = "https://theunitools.com/ru/data"
POVARENOK = "https://huggingface.co/datasets/d0rj/povarenok_recipes_detail"
EXPORTS = {
    "unitools.json": "https://theunitools.com/data/unitools-recipes-v1.json",
    "povarenok.parquet": (
        POVARENOK + "/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
    ),
}
CATEGORIES = {
    "main": "Горячие блюда", "soup": "Бульоны и супы", "salad": "Салаты",
    "dessert": "Десерты", "bread": "Выпечка", "breakfast": "Завтраки",
    "snack": "Закуски", "side": "Гарниры", "drink": "Напитки", "sauce": "Соусы",
}
IMAGE_FORMATS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
IMAGE_LIMIT = 12 * 1024**2
USER_AGENT = "RecipeCourseDataset/1.0 (academic recipe dataset)"
SEED = 42


def clean(value):
    return " ".join(str(value).split()) if value is not None else ""


def title_key(title):
    return " ".join(re.findall(r"[а-яa-z0-9]+", title.lower().replace("ё", "е")))


def image_fingerprint(image):
    thumb = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    return bytes(thumb.getpixel((x, y)) > thumb.getpixel((x + 1, y))
                 for y in range(8) for x in range(8))


def ingredient(name, amount=None, quantity=None, unit=None, note=None):
    return {"name": clean(name), "amount": clean(amount) or None,
            "quantity": quantity, "unit": unit, "note": clean(note) or None}


def download_export(cache, name, *, exports=EXPORTS):
    path = cache / name
    if path.exists():
        return path
    partial = path.with_suffix(path.suffix + ".part")
    with requests.get(exports[name], timeout=(15, 60), stream=True) as response:
        response.raise_for_status()
        with partial.open("wb") as file:
            for block in response.iter_content(2**19):
                file.write(block)
    partial.replace(path)
    return path


def unitools_records(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data["recipes"]:
        photo = row.get("photo")
        if (not photo or not photo.get("author") or not photo.get("license")
                or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", row["slug"])):
            continue
        yield {
            "id": "unitools-" + row["slug"],
            "title": clean(row["name"]["ru"]),
            "ingredients": [
                ingredient(item["name"]["ru"], quantity=item["quantity"], unit=item["unit"],
                           note=(item.get("note") or {}).get("ru"))
                for item in row["ingredients"] if item["name"].get("ru")
            ],
            "steps": [clean(item["text"]["ru"]) for item in row["steps"] if item["text"].get("ru")],
            "category": CATEGORIES.get(row["category"], row["category"]),
            "country_code": row["country"],
            "servings": row["baseServings"],
            "cooking_time": f'{row["prepMinutes"] + row["cookMinutes"]} мин',
            "source": "UniTools",
            "source_url": UNITOOLS,
            "source_record": row["slug"],
            "text_license": data["license"],
            "image_url": photo["url"],
            "image_author": photo["author"],
            "image_license": photo["license"],
        }


def povarenok_records(path):
    columns = ["title", "ingredients", "cooking_steps", "main_image_url",
               "page_url", "kroshki", "portions_count", "cooking_time"]
    groups = defaultdict(list)
    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        for row in batch.to_pylist():
            link = row["page_url"] or ""
            match = re.fullmatch(r"https://www\.povarenok\.ru/recipes/show/(\d+)/", link)
            image_url = row["main_image_url"] or ""
            if not match or not image_url.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                continue
            ingredients = [
                ingredient(item["name"], amount=item["count"])
                for item in row["ingredients"] or [] if item and clean(item["name"])
            ]
            steps = [clean(step) for step in row["cooking_steps"] or [] if clean(step)]
            if len(ingredients) < 3 or len(steps) < 2:
                continue
            category = next(iter(row["kroshki"] or []), None)
            groups[category or "Другое"].append({
                "id": "povarenok-" + match[1],
                "title": clean(row["title"]),
                "ingredients": ingredients,
                "steps": steps,
                "category": category,
                "servings": clean(row["portions_count"]) or None,
                "cooking_time": clean(row["cooking_time"]) or None,
                "source": "Поварёнок.ру",
                "source_url": link,
                "source_export": POVARENOK,
                "text_license": None,
                "image_url": image_url,
                "image_author": None,
                "image_license": None,
            })
    # Cycle through categories so the sample contains more than the largest groups.
    rng = random.Random(SEED)
    for rows in groups.values():
        rng.shuffle(rows)
    names = sorted(groups, key=lambda group: (-len(groups[group]), group))
    while names:
        for name in names:
            yield groups[name].pop()
        names = [name for name in names if groups[name]]


class PhotoFetcher:
    image_hosts = {"theunitools.com", "www.povarenok.ru"}
    request_interval = 0.25
    user_agent = USER_AGENT
    min_side = 200
    min_long_side = 200
    request_timeout = (6, 12)

    def __init__(self, output, cached_only=False):
        self.output = output
        self.cached_only = cached_only
        self.session = threading.local()
        self.last_request = 0.0
        self.lock = threading.Lock()
        self.rate_limited = threading.Event()

    def fetch(self, row):
        stem = self.output / "images" / row["id"]
        for suffix in IMAGE_FORMATS.values():
            path = stem.with_suffix("." + suffix)
            if path.exists():
                return path.read_bytes()
        if self.cached_only:
            raise FileNotFoundError(stem)
        url = row["image_url"]
        host = urlparse(url).hostname
        if not url.startswith("https://") or host not in self.image_hosts:
            raise ValueError("unexpected image URL")
        if not hasattr(self.session, "client"):
            self.session.client = requests.Session()
            self.session.client.headers["User-Agent"] = self.user_agent
        with self.lock:
            time.sleep(max(0, self.last_request + self.request_interval - time.monotonic()))
            if self.rate_limited.is_set():
                return None
            self.last_request = time.monotonic()
        with self.session.client.get(url, timeout=self.request_timeout, stream=True) as response:
            if response.status_code == 429:
                self.rate_limited.set()
                print("Photo source paused", host, response.headers.get("Retry-After"), flush=True)
                return None
            response.raise_for_status()
            if not response.headers.get("Content-Type", "").startswith("image/"):
                raise ValueError("response is not an image")
            image = bytearray()
            for block in response.iter_content(65536):
                image.extend(block)
                if len(image) > IMAGE_LIMIT:
                    raise ValueError("image exceeds size limit")
        return bytes(image)

    def read(self, row):
        try:
            image_bytes = self.fetch(row)
            if image_bytes is None:
                return None, None, None, None, None, "rate_limit"
            with Image.open(io.BytesIO(image_bytes)) as image:
                suffix = IMAGE_FORMATS[image.format]
                image.load()
                image = ImageOps.exif_transpose(image)
                width, height = image.size
                if min(width, height) < self.min_side or max(width, height) < self.min_long_side:
                    raise ValueError("image is too small")
                bits = image_fingerprint(image)
            return image_bytes, suffix, width, height, bits, None
        except requests.HTTPError as error:
            return None, None, None, None, None, f"http_{error.response.status_code}"
        except (requests.RequestException, OSError, ValueError, KeyError) as error:
            return None, None, None, None, None, type(error).__name__


def collect(rows, limit, fetcher, seen, errors, *, require_russian=True):
    result = []

    def eligible_rows():
        for row in rows:
            key = title_key(row["title"])
            if ((require_russian and not re.search("[а-я]", key)) or len(row["ingredients"]) < 2 or not row["steps"]
                    or not row["image_url"]):
                continue
            if row["id"] in seen["id"] or key in seen["title"] or row["image_url"] in seen["url"]:
                continue
            yield key, row

    candidates = eligible_rows()
    with ThreadPoolExecutor(max_workers=4) as pool:
        while limit is None or len(result) < limit:
            batch_size = 8 if limit is None else min(8, limit - len(result))
            batch = list(islice(candidates, batch_size))
            if not batch:
                break
            pending = [(key, row, pool.submit(fetcher.read, row)) for key, row in batch]
            for key, row, future in pending:
                image, suffix, width, height, fingerprint, error = future.result()
                if error:
                    errors[error] += 1
                    continue
                digest = hashlib.sha256(image).hexdigest()
                if (row["id"] in seen["id"] or key in seen["title"] or row["image_url"] in seen["url"]
                        or digest in seen["sha256"] or fingerprint in seen["fingerprint"]):
                    errors["duplicate"] += 1
                    continue
                image_path = Path("images") / (row["id"] + "." + suffix)
                (fetcher.output / image_path).write_bytes(image)
                row.update(image_path=image_path.as_posix(), image_width=width, image_height=height,
                           image_sha256=digest, image_bytes=len(image))
                result.append(row)
                for field, value in [("id", row["id"]), ("title", key), ("url", row["image_url"]),
                                     ("sha256", digest), ("fingerprint", fingerprint)]:
                    seen[field].add(value)
                if len(result) % 50 == 0:
                    print(row["source"], len(result), dict(errors), flush=True)
    return result


def write_dataset(output, rows, errors, cache, source_files, exports=EXPORTS, *, preserve_splits=False):
    if not preserve_splits:
        by_source = defaultdict(list)
        for row in rows:
            by_source[row["source"]].append(row)
        rng = random.Random(SEED)
        for group in by_source.values():
            rng.shuffle(group)
            val_end = len(group) * 9 // 10
            train_end = len(group) * 8 // 10
            for index, row in enumerate(group):
                row["split"] = "train" if index < train_end else "val" if index < val_end else "test"
    with (output / "recipes.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "index.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "title", "source", "category", "split",
                                                 "image_path", "source_url"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    stats = {
        "seed": SEED, "rows": len(rows), "sources": Counter(row["source"] for row in rows),
        "splits": Counter(row["split"] for row in rows),
        "categories": Counter(row["category"] or "Другое" for row in rows),
        "photo_bytes": sum(row["image_bytes"] for row in rows),
        "rejected_photos": errors,
        "exports": {},
    }
    for name in source_files:
        sha = hashlib.sha256()
        with (cache / name).open("rb") as file:
            for block in iter(lambda: file.read(2**19), b""):
                sha.update(block)
        stats["exports"][name] = {"url": exports[name], "sha256": sha.hexdigest()}
    (output / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("mixed", "unitools"), default="mixed",
                        help="Use both sources or only UniTools")
    parser.add_argument("--count", type=int, help="Defaults to 1000 for mixed or all eligible UniTools rows")
    parser.add_argument("--output", type=Path, help="Defaults to dataset or dataset-unitools")
    parser.add_argument("--cache", type=Path, default=Path(".recipe-source-cache"))
    args = parser.parse_args()
    if args.count is not None and args.count < 1:
        parser.error("--count must be positive")
    mixed = args.source == "mixed"
    count = (args.count or 1000) if mixed else args.count
    output = args.output or Path("dataset" if mixed else "dataset-unitools")
    args.cache.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(parents=True, exist_ok=True)
    fetcher = PhotoFetcher(output)
    seen = defaultdict(set)
    errors = Counter()
    source_files = ["unitools.json"]
    rows = collect(unitools_records(download_export(args.cache, source_files[0])),
                   count, fetcher, seen, errors)
    if mixed and len(rows) < count:
        source_files.append("povarenok.parquet")
        rows += collect(povarenok_records(download_export(args.cache, source_files[-1])),
                        count - len(rows), fetcher, seen, errors)
    write_dataset(output, rows, errors, args.cache, source_files)
    if count is not None and len(rows) < count:
        raise SystemExit(f"Collected {len(rows)} of {count} requested recipes")


if __name__ == "__main__":
    main()
