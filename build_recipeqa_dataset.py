"""Use RecipeQA's licensed recipe archive and retrieve the associated cover photos."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from urllib.parse import urlparse
import zipfile

from build_recipe_dataset import PhotoFetcher, clean, collect, ingredient, write_dataset
from build_translated_recipes import translate_rows

ARCHIVE = "https://vision.cs.hacettepe.edu.tr/files/recipeqa/recipes.zip"
ROOT = "recipes/recipes-val/"
INGREDIENTS = re.compile(r"ingredients|what you.{0,12}need", re.IGNORECASE)


def cover_url(url):
    parsed = urlparse(url)
    if parsed.hostname not in {"cdn.instructables.com", "content.instructables.com"}:
        return None
    pattern = r"(/[A-Z0-9]{3}/[A-Z0-9]{4}/[A-Z0-9]{8}/[A-Z0-9]+)(?:\.[A-Z]+)?\.(?:jpg|jpeg|png|gif)"
    match = re.fullmatch(pattern, parsed.path, flags=re.IGNORECASE)
    if not match:
        return None
    # Current Instructables cover URLs retain the archive's asset identifier.
    return "https://content.instructables.com" + match[1] + ".jpg?auto=webp&fit=bounds&width=1600"


def ingredient_lines(text):
    items = []
    for line in text.splitlines():
        line = clean(re.sub(r"^\s*[-*•]+\s*", "", line))
        if re.match(r"^(?:equipment|tools|utensils|materials)\s*:", line, re.IGNORECASE):
            break
        if (not line or len(line) > 160 or line.endswith(":")
                or not re.search(r"\d|pinch|taste|handful", line, re.IGNORECASE)):
            continue
        items.append(ingredient(line))
    return items


def read_archive(path):
    with zipfile.ZipFile(path) as archive:
        records = json.loads(archive.read(ROOT + "recipes-val.json"))
        for r in records:
            license_url = r.get("licence", "").replace("http://", "https://")
            if not re.fullmatch(r"https://creativecommons\.org/licenses/by(?:-nc)?(?:-sa)?/[\d.]+/?",
                                license_url):
                continue
            if not re.fullmatch(r"[a-z0-9-]+", r["id"]):
                continue
            try:
                details = json.loads(archive.read(ROOT + "steps/" + r["steps"]))["steps"]
            except KeyError:
                continue
            if not details or not details[0]["image_urls"]:
                continue
            image = cover_url(details[0]["image_urls"][0])
            if not image:
                continue
            items, steps = [], []
            for step in details[1:]:
                title = clean(step["title"])
                if INGREDIENTS.search(title):
                    items.extend(ingredient_lines(step["body"]))
                elif body := clean(step["body"]):
                    steps.append(body)
            if len(items) < 3 or len(steps) < 2:
                continue
            source_url = r["url"].replace("http://instructables.com/id/", "https://www.instructables.com/")
            if urlparse(source_url).hostname not in {"www.instructables.com", "instructables.com"}:
                continue
            yield {
                "id": "recipeqa-" + r["id"], "title": clean(r["name"]),
                "ingredients": items, "steps": steps, "category": r.get("category"),
                "source": "RecipeQA / Instructables", "source_url": source_url,
                "source_archive": ARCHIVE, "text_license": license_url, "image_license": license_url,
                "image_source_url": source_url, "image_url": image,
                "image_author": None,
            }


class InstructablesFetcher(PhotoFetcher):
    image_hosts = {"content.instructables.com"}
    request_interval = 1.0
    min_side = 600
    min_long_side = 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("dataset-recipeqa"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cached-photos", action="store_true", help="Use only already downloaded photos")
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    (args.output / "images").mkdir(parents=True, exist_ok=True)
    rows = list(read_archive(args.archive))
    print("Structured RecipeQA candidates", len(rows), flush=True)
    errors = Counter()
    photos = collect(rows, args.limit, InstructablesFetcher(args.output, args.cached_photos), defaultdict(set), errors,
                     require_russian=False)
    model_path = args.model_dir or args.cache / "opus-mt-en-ru"
    translated = list(translate_rows(photos, model_path)) if photos else []
    errors["translation_rejected"] += len(photos) - len(translated)
    write_dataset(args.output, translated, errors, args.archive.parent, [args.archive.name],
                  {args.archive.name: ARCHIVE})


if __name__ == "__main__":
    main()
