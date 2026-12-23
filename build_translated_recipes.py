"""Collect and translate attributed English Wikibooks recipes indexed by Sekai."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import threading
import time
from urllib.parse import urlparse
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
import requests

from build_recipe_dataset import PhotoFetcher, SEED, clean, collect, ingredient, write_dataset

SEKAI = "https://sekainoshokutaku.com"
SITEMAP = SEKAI + "/sitemap.xml"
MODEL = "Helsinki-NLP/opus-mt-en-ru"
USER_AGENT = "GenAlgorithmsRecipeDataset/1.0 (academic cookbook benchmark)"


def build_index(cache):
    sitemap = cache / "sekai-sitemap.xml"
    if not sitemap.exists():
        response = requests.get(SITEMAP, headers={"User-Agent": USER_AGENT}, timeout=20)
        response.raise_for_status()
        sitemap.write_bytes(response.content)
    prefixes = "/recipe/wb-", "/en/recipe/wb-"
    links = set()
    for node in ET.parse(sitemap).findall(".//{*}loc"):
        url = urlparse(node.text or "")
        if url.hostname == "sekainoshokutaku.com" and url.path.startswith(prefixes):
            links.add(SEKAI + (url.path if url.path.startswith("/en/") else "/en" + url.path))
    ordered = sorted(links)
    random.Random(SEED).shuffle(ordered)
    return ordered


def photo_credit(html):
    file_link = html.select_one('a[href^="https://commons.wikimedia.org/wiki/File:"]')
    if not file_link:
        return None
    credit = file_link.find_parent("p") or file_link.parent
    image_line = credit.get_text(" ", strip=True).rpartition("Photo:")[2].strip()
    image_author = image_line.partition("Wikimedia Commons")[0].strip(" ,—")
    license_link = file_link.find_next_sibling("a", href=re.compile(r"creativecommons\.org/"))
    if not license_link or not image_author:
        return None
    license_url = license_link["href"]
    if not re.search(r"creativecommons\.org/(?:licenses/by(?:-sa)?/[\d.]+|publicdomain/zero/1\.0)",
                     license_url):
        return None
    return image_author, license_link.get_text(" ", strip=True), license_url, file_link["href"]


def parse(html, url):
    doc = BeautifulSoup(html, "html.parser")
    for script in doc.select('script[type="application/ld+json"]'):
        schema = json.loads(script.string or "{}")
        if schema.get("@type") == "Recipe":
            break
    else:
        return None
    if schema.get("inLanguage") != "en" or schema.get("license") != "https://creativecommons.org/licenses/by-sa/4.0/":
        return None
    pictures = schema.get("image") or []
    photo = photo_credit(doc)
    if not pictures or not photo or not schema.get("isBasedOn"):
        return None
    # Use a standard Commons thumbnail where the page declares one. The file
    # still has to meet the resolution threshold after it is decoded.
    picture = re.sub(r"/960px-", "/1280px-", pictures[0].split("?", 1)[0])
    author, license_name, license_url, photo_source = photo
    ingredients = [clean(x) for x in schema["recipeIngredient"] if clean(x)]
    steps = [clean(s.get("text")) for s in schema["recipeInstructions"] if clean(s.get("text"))]
    if len(ingredients) < 2 or not steps:
        return None
    slug = urlparse(url).path.strip("/").split("/")[-1]
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug):
        return None
    return {
        "id": "sekai-" + slug,
        "title": clean(schema["name"]),
        "ingredients": [ingredient(x) for x in ingredients],
        "steps": steps,
        "category": schema.get("recipeCategory"),
        "source": "Sekai no Shokutaku / Wikibooks",
        "source_url": url,
        "source_original_url": schema["isBasedOn"],
        "text_author": schema.get("author"),
        "text_license": schema["license"],
        "image_url": picture,
        "image_author": author,
        "image_license": license_name,
        "image_license_url": license_url,
        "image_source_url": photo_source,
    }


def prepare_index(urls, cache):
    files = cache / "sekai-pages"
    files.mkdir(exist_ok=True)
    stop = threading.Event()
    lock = threading.Lock()
    next_request = 0.0
    totals = Counter()

    def page(url):
        nonlocal next_request
        path = files / (url.rstrip("/").rsplit("/", 1)[1] + ".json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8")), "cached"
        with lock:
            time.sleep(max(0, next_request - time.monotonic()))
            if stop.is_set():
                return None, "paused"
            next_request = time.monotonic() + 1
        try:
            response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=(8, 15))
            if response.status_code in {403, 429, 503}:
                stop.set()
                print("Sekai catalog paused", response.status_code, response.headers.get("Retry-After"), flush=True)
                return None, "paused"
            if not response.ok:
                return None, f"http_{response.status_code}"
            row = parse(response.content, url)
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return None, "failed"
        path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        return row, "downloaded"

    found = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, (row, status) in enumerate(pool.map(page, urls), 1):
            totals[status] += 1
            if row:
                found.append(row)
            if i % 25 == 0:
                print("Sekai scanned", i, "with attribution", len(found), dict(totals), flush=True)
    return found


class SekaiFetcher(PhotoFetcher):
    image_hosts = {"upload.wikimedia.org", "thumb.wikimedia.org"}
    request_interval = 2.0
    user_agent = USER_AGENT
    min_long_side = 1000
    min_side = 600


def translate_rows(rows, model_path):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    multilingual = model_path.name == "nllb-200-distilled-600M"
    tokenizer_options = {"src_lang": "eng_Latn"} if multilingual else {}
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, **tokenizer_options)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, local_files_only=True,
                                                 use_safetensors=True).to(device, dtype=dtype).eval()
    model.generation_config.max_length = None
    generation = {"forced_bos_token_id": tokenizer.convert_tokens_to_ids("rus_Cyrl")} if multilingual else {}
    model_name = "facebook/nllb-200-distilled-600M" if multilingual else MODEL
    vocabulary = dict.fromkeys(
        text for row in rows
        for text in [row["title"], *(item["name"] for item in row["ingredients"]), *row["steps"]]
    )
    texts = [text for text in sorted(vocabulary, key=len) if len(tokenizer.encode(text)) <= 460]
    batch_size = 32 if device == "cuda" else 8
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        tokens = tokenizer(batch, return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            translated = model.generate(**tokens, num_beams=2, max_new_tokens=460, **generation)
        for source, target in zip(batch, tokenizer.batch_decode(translated, skip_special_tokens=True)):
            if re.search("[а-яё]", target, re.IGNORECASE):
                vocabulary[source] = clean(target)
    for row in rows:
        original = {"title": row["title"], "ingredients": [item["name"] for item in row["ingredients"]],
                    "steps": row["steps"]}
        if not all(vocabulary[s] for s in [original["title"], *original["ingredients"], *original["steps"]]):
            continue
        row.update(title=vocabulary[original["title"]],
                   ingredients=[ingredient(vocabulary[s]) for s in original["ingredients"]],
                   steps=[vocabulary[s] for s in original["steps"]],
                   original_text=original, original_language="en",
                   text_language="ru", translation_model=model_name, machine_translated=True)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("dataset-sekai"))
    parser.add_argument("--pages", type=int, default=250)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--cached-pages", action="store_true", help="Skip fetching pages without a cache entry")
    parser.add_argument("--cached-photos", action="store_true", help="Use only already downloaded photos")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    urls = build_index(args.cache)[:args.pages]
    if args.cached_pages:
        urls = [url for url in urls if (args.cache / "sekai-pages" /
                                        (url.rstrip("/").rsplit("/", 1)[1] + ".json")).is_file()]
    rows = prepare_index(urls, args.cache)
    print("Eligible recipe pages", len(rows), flush=True)
    if args.metadata_only or not rows:
        return
    (args.output / "images").mkdir(parents=True, exist_ok=True)
    errors = Counter()
    candidates = collect(rows, args.limit, SekaiFetcher(args.output, args.cached_photos), defaultdict(set), errors,
                         require_russian=False)
    model_path = args.model_dir or args.cache / "opus-mt-en-ru"
    translated = list(translate_rows(candidates, model_path)) if candidates else []
    errors["translation_rejected"] += len(candidates) - len(translated)
    write_dataset(args.output, translated, errors, args.cache, ["sekai-sitemap.xml"],
                  {"sekai-sitemap.xml": SITEMAP})


if __name__ == "__main__":
    main()
