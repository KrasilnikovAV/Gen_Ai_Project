"""Collect Russian recipes with their original cover photos from recipe sites."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import random
import re
import threading
import time
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
from PIL import Image, ImageOps
import requests

from build_common_dish_dataset import (
    Dataset, assign_new_splits, load_labels, prepare, write_csv,
)
from build_recipe_dataset import (
    PhotoFetcher, SEED, USER_AGENT, clean, image_fingerprint, ingredient, write_dataset,
)


@dataclass(frozen=True)
class Site:
    key: str
    title: str
    sitemap: str
    page_pattern: str
    sitemap_pattern: str
    photo_hosts: frozenset
    limit: int
    attribution: str | None = None


SITES = {
    site.key: site for site in [
        Site("say7", "SAY7", "https://www.say7.info/sitemap.xml", r"/cook/recipe/\d+-[^/]+\.html",
             r"/sitemap\.xml", frozenset({"ist.say7.info", "www.say7.info"}), 1100,
             "Анастасия Скрипкина, SAY7.INFO"),
        Site("1000menu", "1000.menu", "https://1000.menu/sitemap.xml", r"/cooking/\d+-[^/]+",
             r"/sitemap-content-\d+\.xml", frozenset({"static.1000.menu", "1000.menu"}), 1200),
        Site("menunedeli", "Меню недели", "https://menunedeli.ru/sitemap.xml", r"/recipe/[^/]+/",
             r"/recipe-sitemap\d*\.xml", frozenset({"menunedeli.ru"}), 1100),
        Site("saechka", "Saechka.Ru", "https://saechka.ru/sitemap.xml", r"/recipes/recipe_[^/]+/?",
             r"/sitemap-iblock-\d+\.xml", frozenset({"saechka.ru", "www.saechka.ru"}), 120,
             "Saechka.Ru, с активной ссылкой на оригинал"),
    ]
}
TYPICAL_SLUG = re.compile(
    r"borsh|shchi|syrnik|sirnik|syirnik|sharlot|sharlott|pelmen|varenik|plov|vin[eji]?gret|"
    r"olivje|olive|dra[nn]ik|golubc|golubts|okroshk|rassolnik|soljank|solyank|uha|ukha|"
    r"kotlet|sup|olad|blin|shakshuk|hachapur|khachapur|tvorozh|zapekan|kash|omlet|"
    r"piro[gz]|pizz|teftel|befstro|gulyash|lazanj|lazany|medovik|napoleon"
)
EXTRA_FAMILIES = [
    ("Каша", re.compile(r"^(?:(?:рисовая|гречневая|манная|овсяная|пшенная|пшеничная|кукурузная|перловая|геркулесовая)\s+)?каша\b")),
    ("Овсянка", re.compile(r"^овсянка\b")),
    ("Фрикадельки", re.compile(r"^фрикадельки\b")),
    ("Бутерброды", re.compile(r"^(?:горячие\s+)?бутерброды\b")),
    ("Печенье", re.compile(r"^(?:овсяное\s+|песочное\s+|творожное\s+)?печенье\b")),
    ("Яблочный пирог", re.compile(r"^(?:яблочный\s+пирог|пирог\s+с\s+яблок\w*)\b")),
]
NON_RECIPE = re.compile(
    r"^(?:подборка|\d+\s+рецептов|как украсить|идеи для|как хранить|польза|чем заменить|"
    r"(?:заварное\s+)?тесто\s+для|глазурь|(?:шоколадная\s+)?помадка|начинка|заправка|"
    r"маринад|соус|крем\s+для|топпинг\w*)\b"
)
FAMILIAR_TITLE = re.compile(
    r"\b(?:суп\w*|борщ\w*|щи|каша|каши|салат\w*|котлет\w*|отбивн\w*|"
    r"пирог\w*|пирожк\w*|пирожн\w*|булоч\w*|пудинг\w*|торт\w*|кекс\w*|"
    r"запекан\w*|сырник\w*|олад\w*|блин\w*|омлет\w*|плов\w*|"
    r"голубц\w*|пельмен\w*|вареник\w*|рыб\w*|куриц\w*|картофел\w*|"
    r"шашлык\w*|рагу|зраз\w*|пицц\w*|лапш\w*|лазан\w*|паст\w*|макарон\w*)\b"
)
DECORATIVE_TITLE = re.compile(r"\b(?:салат черепаха|салат ежик|салат в виде|торт в виде|имитация|сюрприз)\b")
CLASS_INGREDIENT = {
    "Плов": re.compile(r"\bрис\b|\bрис[ауе]\b|рисов"),
    "Сырники": re.compile(r"творог|творож"),
    "Драники": re.compile(r"картоф"),
}
USER_BOT = "RecipeCourseDataset"
HTML_PARSER = "lxml" if find_spec("lxml") else "html.parser"


class PausedSource(Exception):
    pass


class SiteClient:
    def __init__(self):
        self.lock = threading.Lock()
        self.local = threading.local()
        self.last = defaultdict(float)
        self.robots = {}
        self.blocked = set()
        self.errors = Counter()

    def session(self):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.headers["User-Agent"] = USER_AGENT
        return self.local.session

    def policy(self, host):
        with self.lock:
            if host not in self.robots:
                root = f"https://{host}/robots.txt"
                response = self.session().get(root, timeout=(5, 10))
                robots = RobotFileParser(root)
                if response.status_code == 404:
                    robots.parse([])
                else:
                    response.raise_for_status()
                    robots.parse(response.text.splitlines())
                self.robots[host] = robots
            return self.robots[host]

    def download(self, url, allowed, size_limit, content_prefix=None):
        parsed = urlsplit(url)
        host = parsed.hostname
        if parsed.scheme != "https" or host not in allowed:
            raise ValueError(f"Unexpected origin: {url}")
        policy = self.policy(host)
        if not policy.can_fetch(USER_BOT, url):
            raise ValueError(f"Excluded by robots.txt: {url}")
        interval = max(0.25, policy.crawl_delay(USER_BOT) or 0)
        with self.lock:
            now = time.monotonic()
            start = max(now, self.last[host] + interval)
            self.last[host] = start
        time.sleep(max(0, start - time.monotonic()))
        if host in self.blocked:
            raise PausedSource(host)
        try:
            with self.session().get(url, timeout=(6, 12), stream=True, allow_redirects=False) as response:
                if response.status_code == 429:
                    self.blocked.add(host)
                    print(f"Paused {host}: HTTP 429", flush=True)
                    raise PausedSource(host)
                response.raise_for_status()
                if response.is_redirect:
                    raise ValueError("Unexpected redirect")
                if content_prefix and not response.headers.get("Content-Type", "").startswith(content_prefix):
                    raise ValueError("Unexpected content type")
                data = bytearray()
                for block in response.iter_content(65536):
                    data.extend(block)
                    if len(data) > size_limit:
                        raise ValueError("Response exceeds size limit")
        except requests.RequestException:
            with self.lock:
                self.errors[host] += 1
                if self.errors[host] >= 16:
                    self.blocked.add(host)
                    print(f"Paused {host}: repeated request failures", flush=True)
            raise
        with self.lock:
            self.errors[host] = 0
        return bytes(data)


class SitePhotos(PhotoFetcher):
    min_side = 360
    min_long_side = 600

    def __init__(self, output, client, hosts):
        super().__init__(output, cached_only=True)
        self.client = client
        self.image_hosts = hosts

    def fetch(self, row):
        try:
            return super().fetch(row)
        except FileNotFoundError:
            return self.client.download(row["image_url"], self.image_hosts, 12 * 1024**2, "image/")


def cached_page(client, url, allowed, cache_path, size_limit):
    if not cache_path.is_file():
        payload = client.download(url, allowed, size_limit)
        partial = cache_path.with_suffix(".part")
        partial.write_bytes(payload)
        partial.replace(cache_path)
    return cache_path.read_bytes()


def site_links(site, client, cache):
    host = urlsplit(site.sitemap).hostname
    pending = deque([site.sitemap])
    visited = set()
    links = set()
    while pending:
        url = pending.popleft()
        if url in visited:
            continue
        visited.add(url)
        key = hashlib.sha256(url.encode()).hexdigest()
        xml = cached_page(client, url, {host}, cache / f"{key}.xml", 15 * 1024**2)
        root = ET.fromstring(xml)
        # Only direct sitemap or URL locations; image locations also use <loc>.
        for node in root:
            child = node.find("{*}loc")
            value = (child.text or "").strip() if child is not None else ""
            location = urlsplit(value)
            if location.hostname != host or location.scheme != "https" or location.query or location.fragment:
                continue
            if re.fullmatch(site.page_pattern, location.path):
                links.add(value)
            elif re.fullmatch(site.sitemap_pattern, location.path):
                pending.append(value)
    urls = sorted(links)
    random.Random(SEED).shuffle(urls)
    if site.key != "say7":
        urls.sort(key=lambda url: not bool(TYPICAL_SLUG.search(urlsplit(url).path)))
    return urls


def recipe_json(soup):
    for tag in soup.select('script[type="application/ld+json"]'):
        try:
            value = json.loads(tag.get_text())
        except ValueError:
            continue
        nodes = value.get("@graph", [value]) if isinstance(value, dict) else value
        if not isinstance(nodes, list):
            continue
        for node in nodes:
            if isinstance(node, dict) and node.get("@type") == "Recipe":
                return node
    return {}


def instruction_steps(value):
    if isinstance(value, str):
        yield from value.splitlines()
    elif isinstance(value, list):
        for item in value:
            yield from instruction_steps(item)
    elif isinstance(value, dict):
        yield from instruction_steps(value.get("text") or value.get("itemListElement"))


def extract_microdata(soup, site):
    items = soup.select('[itemprop~="recipeIngredient"]')
    ingredients = [item.get("content") or item.get_text(" ", strip=True) for item in items]
    container = soup.select_one('[itemprop~="recipeInstructions"]')
    result = []
    if container:
        if site.key == "saechka":
            step_list = container.find("ol")
            children = step_list.find_all("li", recursive=False) if step_list else container.find_all("p", recursive=False)
            result = [child.get_text(" ", strip=True) for child in children]
        else:
            for li in container.find_all("li", recursive=False):
                if site.key == "1000menu":
                    if not li.find("h3", class_="r-section-header"):
                        continue
                    block = li.select_one(".instruction") or li
                    for unwanted in block.select("h3, script, style, a.step-img, .infoblock, .adfox"):
                        unwanted.decompose()
                else:
                    block = li.select_one(".desc")
                    if not block:
                        continue
                    for unwanted in block.select("h2, script, style, noscript, iframe"):
                        unwanted.decompose()
                text = clean(block.get_text(" ", strip=True))
                text = re.sub(r"^Посмотреть видео на отдельной странице\s*", "", text, flags=re.I)
                if text:
                    result.append(text)
    return ingredients, result


def cover_photo(soup, site, url):
    if site.key != "1000menu":
        og = soup.select_one('meta[property="og:image"]')
        return urljoin(url, og.get("content", "")) if og else ""
    photo = soup.select_one("img.result-photo[src]")
    if not photo:
        return ""
    preview = urlsplit(urljoin(url, photo["src"]))
    if preview.hostname != "static.1000.menu":
        return ""
    path = re.sub(r"^/res/\d+(?=/img/)", "", preview.path)
    if not path.startswith("/img/content") or "_color_" in path:
        return ""
    return urljoin(preview.geturl(), path)


def extract_recipe(site, url, buffer, labels):
    soup = BeautifulSoup(buffer, HTML_PARSER)
    recipe = recipe_json(soup)
    title_tag = soup.find("h1")
    title = clean(recipe.get("name") or (title_tag.get_text(" ", strip=True) if title_tag else ""))
    normalized = re.sub(r"[^а-яa-z0-9]+", " ", title.casefold().replace("ё", "е")).strip()
    if not title or NON_RECIPE.match(normalized) or DECORATIVE_TITLE.search(normalized):
        return None
    if recipe:
        ingredients = recipe.get("recipeIngredient") or []
        steps = list(instruction_steps(recipe.get("recipeInstructions")))
    else:
        ingredients, steps = extract_microdata(soup, site)
    if len(ingredients) < 3 or len(steps) < 3:
        return None
    photo = cover_photo(soup, site, url)
    path = urlsplit(photo)
    if path.scheme != "https" or path.hostname not in site.photo_hosts or not re.search(r"\.(?:jpe?g|png|webp)$", path.path, re.I):
        return None
    author_data = recipe.get("author")
    author = author_data.get("name") if isinstance(author_data, dict) else None
    if not author and site.key == "menunedeli":
        tag = soup.select_one('.author-card-short [itemprop="name"]')
        author = tag.get_text(" ", strip=True) if tag else None
    if not author and site.key == "saechka":
        tag = soup.select_one('span[itemprop="author"]')
        author = tag.get_text(" ", strip=True) if tag else None
    key = hashlib.sha256(url.encode()).hexdigest()[:16]
    row = {
        "id": f"{site.key}-{key}", "title": title, "ingredients": [ingredient(text) for text in ingredients if clean(text)],
        "steps": steps, "category": None, "servings": None, "cooking_time": None, "source": site.title,
        "source_url": url, "source_sitemap": site.sitemap, "image_url": photo, "text_license": None,
        "image_license": None, "image_author": None, "recipe_author": clean(author) or None,
        "attribution": site.attribution or site.title,
    }
    if prepare(row, labels, base=True) or len(" ".join(row["steps"])) < 110:
        return None
    if site.key != "say7" and not row["dish_family"] and not FAMILIAR_TITLE.search(normalized):
        return None
    expected = CLASS_INGREDIENT.get(row["dish_family"])
    if expected and not expected.search(" ".join(item["name"].casefold() for item in row["ingredients"])):
        return None
    return row


def collect_site(site, cache, labels, limit):
    client = SiteClient()
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "images").mkdir(exist_ok=True)
    previous = cache / "selected.jsonl"
    urls = site_links(site, client, cache)
    print(site.title, "recipe links:", len(urls), flush=True)
    cached_pages = {p.stem for p in cache.glob("*.html")}
    urls.sort(key=lambda url: hashlib.sha256(url.encode()).hexdigest()[:16] not in cached_pages)
    page_host = urlsplit(site.sitemap).hostname
    photos = SitePhotos(cache, client, site.photo_hosts)
    seen = defaultdict(set)
    rows = []
    errors = Counter()

    def fetch_one(url):
        try:
            key = hashlib.sha256(url.encode()).hexdigest()[:16]
            row = extract_recipe(site, url, cached_page(client, url, {page_host}, cache / f"{key}.html", 3 * 1024**2), labels)
            if row:
                return row, photos.read(row)
        except (ValueError, requests.RequestException, PausedSource) as error:
            return None, type(error).__name__
        return None, "recipe_filter"

    def save(row, data):
        image, suffix, width, height, bits, error = data
        if error:
            errors[error] += 1
            return
        digest = hashlib.sha256(image).hexdigest()
        if digest in seen["sha256"] or bits in seen["fingerprint"] or row["image_url"] in seen["url"]:
            errors["duplicate"] += 1
            return
        image_path = Path("images") / f'{row["id"]}.{suffix}'
        if not (cache / image_path).is_file():
            (cache / image_path).write_bytes(image)
        row.update(image_path=image_path.as_posix(), image_width=width, image_height=height,
                   image_sha256=digest, image_bytes=len(image))
        rows.append(row)
        seen["sha256"].add(digest)
        seen["fingerprint"].add(bits)
        seen["url"].add(row["image_url"])
        if len(rows) % 100 == 0:
            print(site.title, "accepted", len(rows), dict(errors), flush=True)

    if previous.is_file():
        for line in previous.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if len(rows) >= limit:
                break
            if site.key == "1000menu" and "_color_" in row["image_url"]:
                continue
            save(row, photos.read(row))
    used = {r["source_url"] for r in rows}
    pending = deque(url for url in urls if url not in used)
    with ThreadPoolExecutor(max_workers=8) as pool:
        while pending and len(rows) < limit and not client.blocked:
            batch = [pending.popleft() for _ in range(min(12, len(pending), limit - len(rows)))]
            for row, payload in pool.map(fetch_one, batch):
                if row is not None:
                    save(row, payload)
                else:
                    errors[payload] += 1
    partial = previous.with_suffix(".part")
    partial.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    partial.replace(previous)
    print(site.title, "finished", len(rows), dict(errors), flush=True)
    return rows, errors


def load_selected(site, cache, labels, refresh):
    rows = []
    manifest = cache / "selected.jsonl"
    if not manifest.is_file():
        return rows
    for line in manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if refresh:
            page_id = hashlib.sha256(row["source_url"].encode()).hexdigest()[:16]
            page = cache / f"{page_id}.html"
            updated = extract_recipe(site, row["source_url"], page.read_bytes(), labels) if page.is_file() else None
            if not updated or row["image_url"] != updated["image_url"]:
                continue
            row.update(updated)
        rows.append(row)
    return rows


def is_povarenok(row):
    origin = " ".join(str(row.get(field) or "") for field in
                      ("id", "source", "source_url", "source_export", "image_url")).casefold()
    return "povarenok" in origin or "поваренок" in origin.replace("ё", "е")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("dataset-no-povarenok"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=int, default=5000)
    parser.add_argument("--sites", nargs="+", choices=SITES, default=list(SITES))
    parser.add_argument("--per-site-limit", type=int)
    parser.add_argument("--cached-only", action="store_true", help="Rebuild from selected photos and cached HTML only")
    parser.add_argument("--excluded-photo-hashes", type=Path,
                        help="JSON with sha and bits keys for images that must not enter this dataset")
    args = parser.parse_args()
    if args.target < 1 or (args.per_site_limit is not None and args.per_site_limit < 1):
        parser.error("Recipe limits must be positive")
    if args.base.resolve() == args.output.resolve() or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Use a new empty output directory")
    base_manifest = args.base / "recipes.jsonl"
    with base_manifest.open(encoding="utf-8") as file:
        if any(is_povarenok(json.loads(line)) for line in file):
            parser.error("The input dataset must already exclude Povarenok")
    labels = EXTRA_FAMILIES + load_labels()
    (args.output / "images").mkdir(parents=True, exist_ok=True)
    dataset = Dataset(args.output)
    if args.excluded_photo_hashes:
        excluded = json.loads(args.excluded_photo_hashes.read_text(encoding="utf-8"))
        dataset.seen["sha"].update(excluded["sha"])
        dataset.seen["bits"].update(bytes.fromhex(value) for value in excluded["bits"])
    exclusions = []
    dataset.copy_base(args.base, labels, exclusions, set())
    base_count = len(dataset.rows)
    print("Retained base:", base_count, flush=True)
    errors = Counter()
    collection = {}
    groups = {}
    if args.cached_only:
        for key in dict.fromkeys(args.sites):
            selection = load_selected(SITES[key], args.cache / key, labels, refresh=True)
            collection[key] = {"accepted": len(selection)}
            if selection:
                groups[key] = deque(selection)
    else:
        with ThreadPoolExecutor(max_workers=len(args.sites)) as pool:
            jobs = {
                key: pool.submit(collect_site, SITES[key], args.cache / key, labels, args.per_site_limit or SITES[key].limit)
                for key in dict.fromkeys(args.sites)
            }
            for key, job in jobs.items():
                try:
                    result, failures = job.result()
                except (requests.RequestException, PausedSource, ValueError, ET.ParseError) as error:
                    print(key, type(error).__name__, str(error)[:160], flush=True)
                    collection[key] = {"accepted": 0, "error": type(error).__name__}
                    continue
                collection[key] = {"accepted": len(result), "errors": dict(failures)}
                errors.update({f"{key}/{k}": n for k, n in failures.items()})
                if result:
                    groups[key] = deque(result)
    while groups and len(dataset.rows) < args.target:
        for key in list(groups):
            group = groups[key]
            while group:
                row = group.popleft()
                path = args.cache / key / row["image_path"]
                with Image.open(path) as image:
                    fingerprint = image_fingerprint(ImageOps.exif_transpose(image))
                error = dataset.accept(row, row["image_sha256"], fingerprint)
                if error:
                    errors[error] += 1
                    continue
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != row["image_sha256"]:
                    raise ValueError(f"Checksum mismatch: {path}")
                (args.output / row["image_path"]).write_bytes(data)
                dataset.rows.append(row)
                break
            if not group:
                del groups[key]
            if len(dataset.rows) >= args.target:
                break
    assign_new_splits(dataset.rows)
    stats = write_dataset(args.output, dataset.rows, errors, args.cache, [], preserve_splits=True)
    previous = json.loads((args.base / "stats.json").read_text(encoding="utf-8"))
    stats.update(
        target=args.target, base_kept=base_count, added=len(dataset.rows) - base_count,
        excluded_base=Counter(row["reason"] for row in exclusions), exports=previous.get("exports", {}),
        dish_families=Counter(r["dish_family"] for r in dataset.rows if r["dish_family"]), collection=collection,
    )
    (args.output / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(args.output / "index.csv", dataset.rows,
              ["id", "title", "dish_family", "source", "category", "split", "image_path", "source_url",
               "image_width", "image_height", "recipe_author"])
    print(f"Collected {len(dataset.rows)} of {args.target}.", flush=True)


if __name__ == "__main__":
    main()
