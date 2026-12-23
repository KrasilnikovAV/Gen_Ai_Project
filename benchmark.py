"""Compare installed models on the five bundled photos using the live local server."""
import argparse
import base64
import csv
import json
import statistics
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parent
API = "http://127.0.0.1:8000/api/"
OPENER = build_opener(ProxyHandler({}))
PHOTOS = ["spaghetti", "pizza", "rolls", "pancakes", "burger"]


def request(endpoint, body=None, timeout=330):
    payload = None if body is None else json.dumps(body).encode()
    req = Request(API + endpoint, payload, {"Content-Type": "application/json"})
    with OPENER.open(req, timeout=timeout) as response:
        return json.load(response)


def run(model, photo, prompt, *, judge=False):
    image = (ROOT / "assets" / (photo + ".jpg")).read_bytes()
    body = {"image": base64.b64encode(image).decode("ascii"), "prompt": prompt}
    start = time.perf_counter()
    result = request("generate?model=" + quote(model, safe=""), body)
    result["elapsed_s"] = time.perf_counter() - start
    result["photo"] = photo
    if judge:
        result["recipe_correct"] = None
        try:
            verdict = request("judge", {**body, "recipe": result["text"]}, timeout=45)
            score = verdict["score"]
            if type(score) is not int or score not in (0, 1):
                raise ValueError("Invalid DeepSeek verdict")
            result["judge_model"] = verdict["model"]
            result["recipe_correct"] = score
        except HTTPError as exc:
            result["judge_error"] = f"HTTP {exc.code}"
        except (OSError, HTTPException, ValueError, KeyError, TypeError):
            result["judge_error"] = "Could not obtain a binary verdict"
    return result


def summarize(folder):
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "photos", "nonempty", "limit", "median_seconds",
                         "median_tokens_per_s", "median_gpu_gib", "memory_source",
                         "judged", "recipe_correct", "judge_pass_rate"])
        for path in sorted(folder.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            runs = data["runs"]
            if not runs:
                continue
            speeds = [r.get("decode_count", r["eval_count"]) * 1e9 / r["eval_duration"]
                      for r in runs if r.get("eval_duration")]
            memory = [r["size_vram"] / 2**30 for r in runs if r.get("size_vram") is not None]
            scores = [r.get("recipe_correct") for r in runs]
            scores = [score for score in scores if type(score) is int and score in (0, 1)]
            writer.writerow([data["model"], len(runs), sum(bool(r["text"].strip()) for r in runs),
                             sum(r.get("done_reason") == "length" for r in runs),
                             round(statistics.median(r["elapsed_s"] for r in runs), 3),
                             round(statistics.median(speeds), 1) if speeds else "",
                             round(statistics.median(memory), 3) if memory else "",
                             runs[0].get("memory_source", "Ollama /api/ps"),
                             len(scores), sum(scores), round(statistics.mean(scores), 3) if scores else ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--identify", action="store_true", help="Ask only for a dish name in English")
    parser.add_argument("--judge", action="store_true", help="Send each recipe and photo to DeepSeek for a 0/1 verdict")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if args.identify and args.judge:
        parser.error("--judge requires recipe generation, without --identify")
    if args.identify:
        prompt = "What dish is in the image? Answer with the dish name only, in English."
    else:
        settings = request("prompt")
        if args.judge and not settings.get("judge_available"):
            parser.error("start server.py with DEEPSEEK_API_KEY to use --judge")
        prompt = settings["prompt"]
    args.out.mkdir(parents=True, exist_ok=True)
    installed = request("models")["models"]
    for model in args.models or installed:
        if model not in installed:
            raise ValueError(f"Model unavailable: {model}")
        name = "".join(c if c.isalnum() or c in ".-_" else "-" for c in model)
        path = args.out / (name + ".json")
        if path.exists():
            raise FileExistsError(path)
        print(time.strftime("%H:%M:%S"), model, "warmup", flush=True)
        warmup_prompt = "Назови блюдо одним словом."
        warmup = run(model, PHOTOS[-1], warmup_prompt)
        data = {"model": model, "prompt": prompt, "warmup_prompt": warmup_prompt,
                "warmup": warmup, "runs": []}
        for photo in PHOTOS:
            result = run(model, photo, prompt, judge=args.judge)
            data["runs"].append(result)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            verdict = result.get("recipe_correct")
            judge_log = ""
            if args.judge:
                judge_log = f"DeepSeek={result['judge_error'] if verdict is None else verdict}"
            print(model, photo, round(result["elapsed_s"], 2), result["eval_count"],
                  result.get("done_reason"), len(result["text"]), judge_log, flush=True)
        summarize(args.out)


if __name__ == "__main__":
    main()
