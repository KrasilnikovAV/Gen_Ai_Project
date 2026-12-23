"""Extract Russian Wikibooks recipes and download their attributed Commons photos."""
import argparse
import bz2
from collections import Counter, defaultdict
from html import unescape
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
import requests

from build_recipe_dataset import PhotoFetcher, collect, ingredient, write_dataset


COMMONS_API = "https://commons.wikimedia.org/w/api.php"
WIKI_DUMP = "https://dumps.wikimedia.org/ruwikibooks/latest/ruwikibooks-latest-pages-articles.xml.bz2"
USER_AGENT = "GenAlgorithmsRecipeDataset/1.0 (academic Wikibooks recipe benchmark)"
IMAGE = r"[^\n|{}\[\]<>]+\.(?:png|jpe?g|webp)"
HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$", re.MULTILINE)
INGREDIENTS = re.compile(r"^(?:ингредиенты|состав|продукты)(?:\s*[:(]|$)", re.IGNORECASE)
STEPS = re.compile(r"^(?:приготовление|способ приготовления|инструкции|рецепт приготовления|"
                   r"порядок приготовления|как приготовить)(?:\s*[:(]|$)", re.IGNORECASE)


def plain(text):
    text = re.sub(r"<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/>|<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"\[\[(?:Файл|Изображение|File|Image):[^\]]*\]\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[(?:https?://\S+)\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\{\{(?:s|nobr|nowrap)\|([^{}]*)\}\}", r"\1", text)
    text = re.sub(r"\{\{[^{}]*\}\}|<[^>]+>|'{2,}|__\w+__", "", text)
    return " ".join(unescape(text).split())


def get_lines(text, is_ingredient):
    source = text.splitlines() if is_ingredient else re.split(r"\n\s*\n|\n(?=\s*[#*:])", text)
    lines = []
    for line in source:
        clean = plain(re.sub(r"^\s*(?:[*#:;]+|\d+[.)])\s*", "", line))
        if not clean or not re.search("[а-яё]", clean, flags=re.IGNORECASE):
            continue
        if is_ingredient and re.fullmatch(r"(?:на|для)\s+\d+.*?[:.]*", clean, flags=re.IGNORECASE):
            continue
        if clean.startswith(("==", "{|", "|", "!")) or clean.endswith(":"):
            continue
        lines.append(clean)
    return lines


def extract_recipe(page):
    text = page.findtext("{*}revision/{*}text") or ""
    photo = re.search(r"(?im)\|\s*изображение\s*=\s*(?:\[\[(?:File|Image|Файл|Изображение):)?("
                      + IMAGE + r")", text)
    if not photo:
        photo = re.search(r"(?im)\[\[(?:File|Image|Файл|Изображение):(" + IMAGE + r")", text)
    if not photo:
        return None
    sections = list(HEADING.finditer(text))
    lists = []
    methods = []
    for index, header in enumerate(sections):
        end = sections[index + 1].start() if index + 1 < len(sections) else len(text)
        name = plain(header[2])
        if INGREDIENTS.match(name):
            lists.append(get_lines(text[header.end():end], True))
        elif STEPS.match(name):
            methods.append(get_lines(text[header.end():end], False))
    if len(lists) != 1 or len(methods) != 1 or len(lists[0]) < 2 or not methods[0]:
        return None
    filename = photo[1].strip().replace("_", " ")
    if not filename:
        return None
    page_id = page.findtext("{*}id")
    revision = page.findtext("{*}revision/{*}id")
    category = re.search(r"(?im)^\|\s*категория\s*=\s*([^\n|}]+)", text)
    return {
        "id": "wikibooks-" + page_id, "title": page.findtext("{*}title").partition(":")[2],
        "ingredients": [ingredient(item) for item in lists[0]],
        "steps": methods[0], "category": plain(category[1]) if category else None,
        "source": "Викиучебник", "source_url": f"https://ru.wikibooks.org/wiki/Special:PermanentLink/{revision}",
        "text_license": "CC BY-SA 4.0", "commons_file": "File:" + filename[0].upper() + filename[1:],
    }


def recipes_from_dump(path):
    rows = []
    with bz2.open(path) as file:
        for _, page in ET.iterparse(file, events=["end"]):
            if not page.tag.endswith("}page"):
                continue
            if page.findtext("{*}ns") == "104" and page.find("{*}redirect") is None:
                row = extract_recipe(page)
                if row:
                    rows.append(row)
            page.clear()
    return rows


def photo_metadata(rows, path):
    data = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    names = list(dict.fromkeys(row["commons_file"] for row in rows if row["commons_file"] not in data))
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        for offset in range(0, len(names), 50):
            requested = names[offset:offset + 50]
            response = session.get(COMMONS_API, params={
                "action": "query", "titles": "|".join(requested), "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1280,
                "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist",
                "format": "json", "formatversion": 2, "maxlag": 5,
            }, timeout=25)
            if response.status_code in (429, 503):
                print("Commons metadata paused", response.status_code, response.headers.get("Retry-After"), flush=True)
                break
            response.raise_for_status()
            body = response.json()
            if "error" in body:
                print("Commons metadata paused", body["error"].get("code"), flush=True)
                break
            query = body["query"]
            normalized = {page["from"]: page["to"] for page in query.get("normalized", [])}
            found = {page["title"]: next(iter(page.get("imageinfo", [])), None)
                     for page in query["pages"]}
            data.update({name: found.get(normalized.get(name, name)) for name in requested})
            save_metadata(path, data)
            time.sleep(2)
    return data


def save_metadata(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def with_photos(rows, photos):
    for row in rows:
        info = photos.get(row["commons_file"])
        if not info or info.get("mime") not in {"image/jpeg", "image/png", "image/webp"}:
            continue
        width, height = sorted((info["width"], info["height"]))
        if width < 600 or height < 1000:
            continue
        meta = info.get("extmetadata", {})
        license_name = meta.get("LicenseShortName", {}).get("value", "")
        artist = BeautifulSoup(meta.get("Artist", {}).get("value", ""), "html.parser")
        author = artist.get_text(" ", strip=True)
        public = license_name.startswith("CC0") or license_name == "Public domain"
        by = re.fullmatch(r"CC BY(?:-SA)? [\d.]+(?: [A-Z]{2})?", license_name)
        if not public and not (by and author):
            continue
        yield dict(row, image_url=info.get("thumburl") or info["url"],
                   image_source_url=info["descriptionurl"], image_original_url=info["url"],
                   image_author=author or None, image_license=license_name,
                   image_license_url=meta.get("LicenseUrl", {}).get("value"))


class CommonsFetcher(PhotoFetcher):
    image_hosts = {"upload.wikimedia.org", "thumb.wikimedia.org"}
    request_interval = 1.0
    user_agent = USER_AGENT
    min_side = 600
    min_long_side = 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("dataset-wikibooks"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    (args.output / "images").mkdir(parents=True, exist_ok=True)
    rows = recipes_from_dump(args.dump)
    print("Structured recipes", len(rows), flush=True)
    photos = photo_metadata(rows, args.cache / "commons-wikibooks-imageinfo.json")
    ready = list(with_photos(rows, photos))
    print("Recipes with qualifying image metadata", len(ready), flush=True)
    errors = Counter()
    chosen = collect(ready, args.limit, CommonsFetcher(args.output), defaultdict(set), errors)
    write_dataset(args.output, chosen, errors, args.dump.parent, [args.dump.name],
                  {args.dump.name: WIKI_DUMP})


if __name__ == "__main__":
    main()
