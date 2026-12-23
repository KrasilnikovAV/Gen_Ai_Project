"""Extend the local photo-to-recipe dataset with variants of familiar dishes."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
from statistics import median
from urllib.parse import parse_qs, urlsplit, urlunsplit

from PIL import Image, ImageOps
import pyarrow.parquet as pq

from assemble_recipe_dataset import read_dataset
from build_recipe_dataset import (
    EXPORTS, POVARENOK, SEED, PhotoFetcher, clean, download_export, image_fingerprint, ingredient, title_key,
    write_dataset,
)


RUSSIANFOOD = "https://huggingface.co/datasets/epishchik/RuRecipes-93k"
SOURCE_EXPORTS = {
    **EXPORTS,
    "russianfood.parquet": RUSSIANFOOD + "/resolve/6d20698e5d2a4d1e694bfda6fdc976bc1ca1201b/data/train-00000-of-00001.parquet",
    "povarenok-0001.parquet": EXPORTS["povarenok.parquet"].replace("/0000.parquet", "/0001.parquet"),
}
LABELS = Path(__file__).with_name("common_dishes.tsv")
REVIEW_EXCLUSIONS = Path(__file__).with_name("common_dish_exclusions.tsv")
UNAVAILABLE = {"ReadTimeout", "ConnectTimeout", "ConnectionError", "SSLError",
               "http_403", "http_429", "http_502", "http_503", "http_504"}
ALTERNATIVE = re.compile(r"\b(?:а ля|аля|по мотивам|фальшив\w*|псевдо\w*|имитаци\w*|ленив\w*|муляж\w*)\b")
OTHER_SUBJECT = re.compile(r"\b(?:на зиму|в банк[уе]|заправка для|как украсить|мастика|фигурк\w* из)\b")
OTHER_CATEGORIES = {"Напитки", "Украшения для блюд", "Заготовки", "Соусы"}
PROMOTION = re.compile(
    r"^(?:подписывайтесь на (?:мой|наш|канал)|ставьте лайки|ставьте палец вверх|"
    r"ссылка в описании|смотрите (?:видео|видеорецепт)|спасибо (?:за внимание|за просмотр))\b",
    re.IGNORECASE,
)


class RussianFoodPhotos(PhotoFetcher):
    image_hosts = {"www.russianfood.com"}
    request_interval = 0.18
    request_timeout = (4, 6)
    min_side = 360
    min_long_side = 600


class PovarenokPhotos(PhotoFetcher):
    image_hosts = {"www.povarenok.ru"}
    request_interval = 0.18
    request_timeout = (4, 6)
    min_side = 300
    min_long_side = 300


def load_labels():
    labels = []
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            label, pattern = line.split("\t")
            labels.append((label, re.compile(pattern)))
    return labels


def russianfood_url(value):
    url = urlsplit(value or "")
    if (url.scheme, url.hostname) not in {
        ("https", "img1.russianfood.com"), ("https", "www.russianfood.com"),
    } or not re.fullmatch(r"/dycontent/images_upl/\d+/big_[1-9]\d*\.(?:jpg|jpeg|png|webp)", url.path, re.I):
        return ""
    # Current recipe pages identify the same image path on the main HTTPS host.
    return urlunsplit(("https", "www.russianfood.com", url.path, "", ""))


def incoming_rows(cache, povarenok_files=("povarenok.parquet",)):
    p = pq.ParquetFile(cache / "russianfood.parquet")
    for batch in p.iter_batches(columns=["link", "image_link", "title", "ingredients", "recipe"]):
        for raw in batch.to_pylist():
            page = urlsplit(raw["link"] or "")
            rid = parse_qs(page.query).get("rid", [""])[0]
            photo = russianfood_url(raw["image_link"])
            if (page.hostname != "www.russianfood.com" or page.path != "/recipes/recipe.php"
                    or not rid.isdecimal() or not photo):
                continue
            yield {
                "id": f"russianfood-{rid}", "source": "RussianFood.com",
                "title": clean(raw["title"]), "steps": raw["recipe"] or [],
                "ingredients": [ingredient(item) for item in raw["ingredients"] or [] if clean(item)],
                "category": None, "servings": None, "cooking_time": None,
                "source_url": f"https://www.russianfood.com/recipes/recipe.php?rid={rid}",
                "source_export": RUSSIANFOOD, "export_license": "CC BY-NC 4.0",
                "text_license": None, "image_license": None, "image_author": None,
                "image_url": photo, "image_url_in_export": raw["image_link"],
            }
    for name in povarenok_files:
        yield from povarenok_rows(cache / name)


def povarenok_rows(path):
    p = pq.ParquetFile(path)
    columns = ["title", "ingredients", "cooking_steps", "main_image_url", "page_url",
               "kroshki", "views", "cooking_time", "portions_count"]
    for batch in p.iter_batches(columns=columns):
        for raw in batch.to_pylist():
            match = re.fullmatch(r"https://www\.povarenok\.ru/recipes/show/(\d+)/", raw["page_url"] or "")
            photo = raw["main_image_url"] or ""
            if not match or not re.fullmatch(
                    r"https://www\.povarenok\.ru/(?:images/recipes/[^?#]+|"
                    r"data/cache/\d{4}[a-z]{3}/\d{2}/\d{2}/\d+_\d+-710x550x)\.(?:jpg|jpeg|png|webp)",
                    photo, re.I):
                continue
            yield {
                "id": f"povarenok-{match[1]}", "source": "Поварёнок.ру",
                "title": clean(raw["title"]), "steps": raw["cooking_steps"] or [],
                "ingredients": [
                    ingredient(item["name"], amount=item["count"])
                    for item in raw["ingredients"] or [] if item and clean(item["name"])
                ],
                "category": next(iter(raw["kroshki"] or []), None),
                "servings": clean(raw["portions_count"]) or None,
                "cooking_time": clean(raw["cooking_time"]) or None,
                "source_url": raw["page_url"], "source_export": POVARENOK,
                "export_license": "Apache-2.0", "text_license": None,
                "image_license": None, "image_author": None, "image_url": photo,
                "source_views": raw["views"] or 0,
            }


def prepare(row, labels, *, base=False):
    title = title_key(row["title"])
    if OTHER_SUBJECT.search(title) or row["category"] in OTHER_CATEGORIES:
        return "decoration_drink_sauce_or_preserve"
    if row.get("machine_translated"):
        return "machine_translation_requires_review"
    if ALTERNATIVE.search(title):
        return "explicit_imitation_or_variant"
    label = next((name for name, pattern in labels if pattern.match(title)), None)
    if label is None and not base:
        return "outside_selected_dishes"
    if len(row["ingredients"]) < 2:
        return "insufficient_ingredients"
    steps = [clean(step) for step in row["steps"] if clean(step)]
    filtered = [s for s in steps if not PROMOTION.match(s)]
    if len(filtered) < 2 or len(" ".join(filtered)) < 65:
        return "insufficient_instructions"
    row.update(dish_family=label, steps=filtered)
    return None


def recipe_digest(row):
    ingredients = sorted(title_key(item["name"]) for item in row["ingredients"])
    steps = [title_key(step) for step in row["steps"]]
    return hashlib.sha256(json.dumps([ingredients, steps], ensure_ascii=False).encode()).hexdigest()


class Dataset:
    def __init__(self, output):
        self.output = output
        self.rows = []
        self.seen = defaultdict(set)
        self.fingerprints = defaultdict(list)

    def accept(self, row, digest, fingerprint):
        keys = {
            "id": row["id"], "recipe": recipe_digest(row), "url": row["image_url"],
            "sha": digest, "bits": fingerprint,
        }
        for kind, value in keys.items():
            if value in self.seen[kind]:
                return f"duplicate_{kind}"
        bits = int.from_bytes(fingerprint, "big")
        family = self.fingerprints[row["dish_family"] or row["category"] or row["source"]]
        if any((old ^ bits).bit_count() <= 4 for old in family):
            return "near_duplicate_photo"
        family.append(bits)
        for kind, value in keys.items():
            self.seen[kind].add(value)
        return None

    def copy_base(self, base, labels, exclusions, skip_ids):
        old_ids = set()
        for row, path in read_dataset(base):
            old_ids.add(row["id"])
            reason = "review_exclusion" if row["id"] in skip_ids else prepare(row, labels, base=True)
            if reason is None:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != row["image_sha256"]:
                    raise ValueError(f"Image checksum mismatch: {path}")
                with Image.open(path) as image:
                    reason = self.accept(row, digest, image_fingerprint(ImageOps.exif_transpose(image)))
            if reason:
                exclusions.append({**row, "reason": reason})
                continue
            shutil.copyfile(path, self.output / row["image_path"])
            self.rows.append(row)
        return old_ids

    def add_photo(self, row, data, ext, width, height, bits, fetcher):
        digest = hashlib.sha256(data).hexdigest()
        name = f'{row["id"]}.{ext}'
        cached = fetcher.output / "images" / name
        if not cached.exists():
            partial = cached.with_suffix(f".{ext}.part")
            partial.write_bytes(data)
            partial.replace(cached)
        reason = self.accept(row, digest, bits)
        if reason is None:
            path = Path("images") / name
            shutil.copyfile(cached, self.output / path)
            row.update(image_path=path.as_posix(), image_width=width, image_height=height,
                       image_sha256=digest, image_bytes=len(data))
            self.rows.append(row)
        return reason


def candidate_groups(cache, labels, old_ids, skip_ids, exclusions, povarenok_files):
    grouped = defaultdict(list)
    for row in incoming_rows(cache, povarenok_files):
        if row["id"] in old_ids:
            continue
        if row["id"] in skip_ids:
            exclusions.append({**row, "reason": "review_exclusion"})
        elif prepare(row, labels) is None:
            grouped[row["source"], row["dish_family"]].append(row)
    rng = random.Random(SEED)
    for rows in grouped.values():
        rng.shuffle(rows)
        if rows[0]["source"] == "Поварёнок.ру":
            # Favor official large photos, then established variants with similar view counts.
            rows.sort(key=lambda r: ("/data/cache/" in r["image_url"], (r["source_views"] + 1).bit_length()),
                      reverse=True)
    print("Eligible source/family groups:", len(grouped), "candidates:", sum(map(len, grouped.values())), flush=True)
    return {group: deque(rows) for group, rows in grouped.items()}


def collect_photos(dataset, queues, fetchers, errors, target, group_cap, source_cap):
    counts = Counter((row["source"], row["dish_family"]) for row in dataset.rows)
    sources = Counter(row["source"] for row in dataset.rows)
    failures = Counter()
    paused = set()
    with ThreadPoolExecutor(max_workers=12) as pool:
        while queues and len(dataset.rows) < target:
            pending = []
            used_sources = Counter()
            ordered = sorted(queues, key=lambda group: (counts[group], sources[group[0]], group))
            for group in ordered:
                source, _ = group
                fetcher = fetchers[source]
                queue = queues[group]
                if not queue or counts[group] >= group_cap or sources[source] >= source_cap:
                    del queues[group]
                    continue
                if fetcher.rate_limited.is_set():
                    # Previously cached files remain eligible after a remote pause.
                    fetcher.cached_only = True
                if (used_sources[source] >= 12 or sources[source] + used_sources[source] >= source_cap
                        or len(dataset.rows) + len(pending) >= target):
                    continue
                while queue:
                    row = queue.popleft()
                    if row["id"] not in dataset.seen["id"] and row["image_url"] not in dataset.seen["url"]:
                        if fetcher.cached_only and not any(
                                (fetcher.output / "images" / f'{row["id"]}.{ext}').is_file()
                                for ext in ("jpg", "png", "webp")):
                            continue
                        pending.append((group, row, fetcher, pool.submit(fetcher.read, row)))
                        used_sources[source] += 1
                        break
            for group, row, fetcher, job in pending:
                data, ext, width, height, bits, failure = job.result()
                source = group[0]
                if not fetcher.cached_only:
                    failures[source] = failures[source] + 1 if failure in UNAVAILABLE else 0
                    if fetcher.rate_limited.is_set() or failures[source] >= 14:
                        fetcher.cached_only = True
                        paused.add(source)
                        print(f"{source}: photo server unavailable, continuing from cache", flush=True)
                reason = failure or dataset.add_photo(row, data, ext, width, height, bits, fetcher)
                if reason:
                    errors[reason] += 1
                else:
                    counts[group] += 1
                    sources[group[0]] += 1
                    if len(dataset.rows) % 100 == 0:
                        print(f"{len(dataset.rows)}/{target}", dict(sources), dict(errors), flush=True)
    return paused | {source for source, fetcher in fetchers.items() if fetcher.rate_limited.is_set()}


def assign_new_splits(rows):
    groups = defaultdict(list)
    for row in rows:
        if "split" not in row:
            groups[row["source"], row["dish_family"]].append(row)
    rng = random.Random(SEED)
    for key in sorted(groups, key=lambda group: (group[0], group[1] or "")):
        group = sorted(groups[key], key=lambda row: row["id"])
        rng.shuffle(group)
        held_out = len(group) // 10
        for i, row in enumerate(group):
            row["split"] = "test" if i < held_out else "val" if i < held_out * 2 else "train"


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("dataset-with-povarenok"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("dataset-clean-expanded"))
    parser.add_argument("--target", type=int, default=5000)
    parser.add_argument("--group-cap", type=int, default=100, help="Maximum recipes per source and dish family")
    parser.add_argument("--source-cap", type=int, default=2500, help="Maximum recipes from one source")
    parser.add_argument("--second-povarenok-shard", action="store_true", help="Include the second public Parquet shard")
    parser.add_argument("--russianfood-cache-only", action="store_true",
                        help="Use cached RussianFood photos and only fetch new Povarenok photos")
    parser.add_argument("--exclude-ids", type=Path, default=REVIEW_EXCLUSIONS,
                        help="Rejected recipe ID per line, optionally followed by a tab and note")
    parser.add_argument("--cached-only", action="store_true", help="Use local exports and cached images only")
    args = parser.parse_args()
    if min(args.target, args.group_cap, args.source_cap) < 1:
        parser.error("--target, --group-cap and --source-cap must be positive")
    if args.base.resolve() == args.output.resolve() or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Choose a new output directory to keep the previous dataset")
    povarenok_files = ["povarenok.parquet"]
    if args.second_povarenok_shard:
        povarenok_files.append("povarenok-0001.parquet")
    source_files = ["russianfood.parquet", *povarenok_files]
    args.cache.mkdir(parents=True, exist_ok=True)
    for name in source_files:
        if args.cached_only and not (args.cache / name).is_file():
            parser.error(f"Missing local export: {args.cache / name}")
        download_export(args.cache, name, exports=SOURCE_EXPORTS)
    labels = load_labels()
    skip_ids = {line.split("\t", 1)[0].strip() for line in args.exclude_ids.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")}
    (args.output / "images").mkdir(parents=True, exist_ok=True)
    dataset = Dataset(args.output)
    exclusions = []
    old_ids = dataset.copy_base(args.base, labels, exclusions, skip_ids)
    kept_base = len(dataset.rows)
    base_rejections = Counter(row["reason"] for row in exclusions)
    print("Base:", kept_base, "kept,", len(exclusions), "excluded", flush=True)
    if kept_base > args.target:
        parser.error("--target is smaller than the retained base")
    fetchers = {}
    for source, folder, kind in [
        ("RussianFood.com", "russianfood", RussianFoodPhotos),
        ("Поварёнок.ру", "povarenok", PovarenokPhotos),
    ]:
        image_cache = args.cache / "common-dish-photos" / folder
        (image_cache / "images").mkdir(parents=True, exist_ok=True)
        fetchers[source] = kind(image_cache, cached_only=args.cached_only)
    errors = Counter()
    queues = candidate_groups(args.cache, labels, old_ids, skip_ids, exclusions, povarenok_files)
    cached_ids = {
        source: {p.stem for p in (fetcher.output / "images").iterdir()
                 if p.suffix in {".jpg", ".png", ".webp"}}
        for source, fetcher in fetchers.items()
    }
    cached_queues = {}
    for group, queue in queues.items():
        present = cached_ids[group[0]]
        cached_queues[group] = deque(row for row in queue if row["id"] in present)
        queues[group] = deque(row for row in queue if row["id"] not in present)
    for fetcher in fetchers.values():
        fetcher.cached_only = True
    collect_photos(dataset, cached_queues, fetchers, errors, args.target, args.group_cap, args.source_cap)
    paused = set()
    if not args.cached_only:
        for source, fetcher in fetchers.items():
            fetcher.cached_only = args.russianfood_cache_only and source == "RussianFood.com"
        paused = collect_photos(dataset, queues, fetchers, errors, args.target, args.group_cap, args.source_cap)
    rows = dataset.rows
    assign_new_splits(rows)
    stats = write_dataset(args.output, rows, errors, args.cache, source_files,
                          exports=SOURCE_EXPORTS, preserve_splits=True)
    base_stats_path = args.base / "stats.json"
    if base_stats_path.is_file():
        base_exports = json.loads(base_stats_path.read_text(encoding="utf-8")).get("exports", {})
        stats["exports"] = {**base_exports, **stats["exports"]}
    stats.update(
        target=args.target, base_rows=len(old_ids), base_kept=kept_base, added=len(rows) - kept_base,
        base_manifest_sha256=hashlib.sha256((args.base / "recipes.jsonl").read_bytes()).hexdigest(),
        excluded_base=base_rejections,
        dish_families=Counter(row["dish_family"] for row in rows if row["dish_family"]),
        other_dishes=sum(not row["dish_family"] for row in rows),
        median_photo_size={
            source: [median(r[field] for r in rows if r["source"] == source)
                     for field in ("image_width", "image_height")]
            for source in stats["sources"]
        },
        source_paused=sorted(paused),
        russianfood_cache_only=args.russianfood_cache_only or args.cached_only,
        group_cap=args.group_cap,
        source_cap=args.source_cap,
    )
    (args.output / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(args.output / "index.csv", rows, ["id", "title", "dish_family", "source", "category", "split",
                                               "image_path", "source_url", "image_width", "image_height"])
    write_csv(args.output / "excluded.csv", exclusions,
              ["id", "title", "source", "split", "reason", "image_path", "source_url"])
    print(f"Collected {len(rows)} of {args.target}.", flush=True)


if __name__ == "__main__":
    main()
