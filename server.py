"""Локальный стенд для сравнения мультимодальных моделей. Python 3.10+."""
import base64
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import build_opener, ProxyHandler, Request

from recipe_judge import MODEL as JUDGE_MODEL
from recipe_judge import RecipeJudgeError, image_media_type, judge_available, judge_recipe

ROOT = Path(__file__).resolve().parent
PORT = 8000
LOCAL_CONFIG = ROOT / ".ollama-dir"
PORTABLE = Path(LOCAL_CONFIG.read_text(encoding="utf-8").strip()) if os.name == "nt" and LOCAL_CONFIG.exists() else None
OLLAMA_PORT = 11435 if PORTABLE else 11434
OLLAMA = f"http://127.0.0.1:{OLLAMA_PORT}/api/"
OPENER = build_opener(ProxyHandler({}))
MAX_IMAGE = 20 * 1024**2
MAX_JSON = 4 * ((MAX_IMAGE + 2) // 3) + 128 * 1024
PROMPT = (
    "Если на фото готовое блюдо, определи его и предложи один вероятный рецепт именно этого блюда. "
    "Если на фото отдельные продукты, предложи один рецепт из них. "
    "Отдели видимые ингредиенты от предполагаемых. Укажи количество ингредиентов, "
    "время и шаги приготовления. "
    "Ответь на русском языке. Дай один краткий рецепт до 180 слов без дополнительных вариантов и повторов."
)
OPTIONS = {"temperature": 0.5, "repeat_penalty": 1.1, "seed": 42, "num_ctx": 4096, "num_predict": 1536}
API_ERRORS = (URLError, OSError, HTTPException, ValueError, KeyError, TypeError)
INFERENCE_LOCK = threading.Lock()
LORA_ADAPTERS = {
    "qwen3.5:0.8b-lora": ("Qwen/Qwen3.5-0.8B", "QWEN_08B_ADAPTER_DIR",
                         "runs/qwen35-08b-lora/20261222-173122-156869/adapter"),
    "qwen3.5:2b-lora": ("Qwen/Qwen3.5-2B", "QWEN_2B_ADAPTER_DIR",
                       "runs/qwen35-2b-full-lora/20261222-192256-473385/checkpoint-400"),
}


def small_models():
    if not PORTABLE:
        return {}
    found = {}
    for size in ("256M", "500M"):
        folder = PORTABLE / "hf" / f"SmolVLM-{size}-Instruct"
        if all((folder / f).is_file() for f in ("model.safetensors", "tokenizer.json",
                                                 "config.json", "processor_config.json", "vocab.json")):
            found["smolvlm:" + size.lower()] = folder
    return found


def lora_models():
    found = {}
    for model, (base, variable, default_folder) in LORA_ADAPTERS.items():
        folder = Path(os.environ.get(variable) or ROOT / default_folder).expanduser().resolve()
        if not (folder / "adapter_model.safetensors").is_file():
            continue
        try:
            config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(config, dict) and config.get("base_model_name_or_path") == base and config.get("peft_type") == "LORA":
            found[model] = folder
    return found


class TransformersWorker:
    """Keep PyTorch out of the web server and release memory on model switches."""
    def __init__(self, script, label):
        self.script = script
        self.label = label
        self.process = None
        self.folder = None

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None

    def run(self, folder, image, prompt):
        start = time.perf_counter_ns()
        if not self.process or self.process.poll() is not None or self.folder != folder:
            self.close()
            unload_project_ollama()
            logs = (PORTABLE or ROOT) / "logs"
            logs.mkdir(exist_ok=True)
            with (logs / (self.script.stem + ".log")).open("ab") as log:
                self.process = subprocess.Popen(
                    [sys.executable, "-B", "-u", str(self.script), str(folder)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            self.folder = folder
        data = {"prompt": prompt, "image": base64.b64encode(image).decode("ascii"), "options": OPTIONS}
        timer = threading.Timer(270, self.process.kill)
        timer.start()
        try:
            self.process.stdin.write(json.dumps(data).encode() + b"\n")
            self.process.stdin.flush()
            result = json.loads(self.process.stdout.readline())
        except (ValueError, OSError):
            self.close()
            return 500, {"error": f"{self.label} не ответила. См. logs/{self.script.stem}.log."}
        finally:
            timer.cancel()
        if "error" in result:
            return 422, result
        result["total_duration"] = time.perf_counter_ns() - start
        return 200, result


SMOL = TransformersWorker(ROOT / "smolvlm.py", "SmolVLM")
QWEN_LORA = TransformersWorker(ROOT / "qwen_lora.py", "Qwen с LoRA")


def ollama(endpoint, payload=None, timeout=5):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(OLLAMA + endpoint, body, {"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def unload_project_ollama():
    if not PORTABLE:
        return
    try:
        for item in ollama("ps")["models"]:
            ollama("generate", {"model": item["name"], "keep_alive": 0, "stream": False}, timeout=30)
    except API_ERRORS:
        pass


def start_local_ollama():
    """Start only the project-specific Ollama, leaving any system instance alone."""
    if not PORTABLE:
        return None
    try:
        ollama("version", timeout=2)
        return None
    except URLError:
        pass
    env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{OLLAMA_PORT}",
               OLLAMA_MODELS=str(PORTABLE / "models"), OLLAMA_NO_CLOUD="1",
               OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_NUM_PARALLEL="1")
    (PORTABLE / "logs").mkdir(exist_ok=True)
    with (PORTABLE / "logs/ollama.log").open("ab") as log:
        process = subprocess.Popen(
            [str(PORTABLE / "ollama/ollama.exe"), "serve"], env=env,
            stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
    for _ in range(60):
        if process.poll() is not None:
            break
        try:
            ollama("version", timeout=1)
            return process
        except API_ERRORS:
            time.sleep(0.25)
    if process.poll() is None:
        process.terminate()
    raise RuntimeError(f"Не удалось запустить Ollama. См. {PORTABLE / 'logs/ollama.log'}")


def vision_models():
    models = {}
    for entry in ollama("tags")["models"]:
        name = entry["name"]
        if "cloud" in name.lower() or entry.get("remote_host") or entry.get("remote_model"):
            continue
        try:
            details = ollama("show", {"model": name})
        except HTTPError:
            continue
        if details.get("remote_host") or details.get("remote_model"):
            continue
        capabilities = details.get("capabilities", [])
        if "vision" in capabilities and "completion" in capabilities:
            models[name] = capabilities
    return models


def memory_snapshot(model):
    # /api/ps reports a post-request snapshot, not peak memory or total system usage.
    try:
        for item in ollama("ps")["models"]:
            if model in (item.get("name"), item.get("model")):
                return {"size": item.get("size"), "size_vram": item.get("size_vram")}
    except API_ERRORS:
        pass
    return {"size": None, "size_vram": None}


def generate(model, image, prompt=PROMPT):
    if not isinstance(prompt, str) or not prompt.strip():
        return 400, {"error": "Введите непустой промпт."}
    with INFERENCE_LOCK:
        if model in LORA_ADAPTERS:
            folder = lora_models().get(model)
            if folder is None:
                return 400, {"error": "Локальный адаптер LoRA для этой модели недоступен."}
            SMOL.close()
            return QWEN_LORA.run(folder, image, prompt)
        QWEN_LORA.close()
        folder = small_models().get(model)
        if folder:
            return SMOL.run(folder, image, prompt)
        SMOL.close()
        return generate_ollama(model, image, prompt)


def generate_ollama(model, image, prompt):
    capabilities = vision_models().get(model)
    if capabilities is None:
        return 400, {"error": "Выберите установленную локальную модель с поддержкой изображений."}
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt,
                      "images": [base64.b64encode(image).decode("ascii")]}],
        "stream": False,
        "options": OPTIONS,
        "keep_alive": "5m",
    }
    if "thinking" in capabilities:
        body["think"] = False
    response = ollama("chat", body, timeout=300)
    # Copy message.content verbatim, including leading and trailing whitespace.
    result = {"text": response["message"]["content"], "done_reason": response.get("done_reason")}
    for key in ("total_duration", "load_duration", "eval_count", "eval_duration"):
        result[key] = response.get(key)
    result.update(memory_snapshot(model))
    return 200, result


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, mime="application/json; charset=utf-8"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        port = self.server.server_port
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if host not in {f"127.0.0.1:{port}", f"localhost:{port}"} or origin not in {None, "http://" + host}:
            self.reply(403, {"error": "Допускаются только локальные запросы."})
            return False
        return True

    def serve_api(self, model=None, image=None, prompt=PROMPT):
        try:
            if model is None:
                local_workers = [*small_models(), *lora_models()]
                try:
                    available = [*vision_models(), *local_workers]
                except API_ERRORS:
                    if not local_workers:
                        raise
                    available = local_workers
                result = 200, {"models": available}
            else:
                result = generate(model, image, prompt)
        except HTTPError as exc:
            result = 502, {"error": f"Ollama вернула ошибку HTTP {exc.code}. Проверьте модель и объём памяти."}
        except API_ERRORS:
            result = 503, {"error": "Ollama не ответила. Проверьте подключение и повторите запрос."}
        try:
            self.reply(*result)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_GET(self):
        if not self.local():
            return
        path = urlsplit(self.path).path.removeprefix("/") or "index.html"
        if path == "api/models":
            return self.serve_api()
        if path == "api/prompt":
            return self.reply(200, {"prompt": PROMPT, "judge_available": judge_available()})
        if path in {"index.html", "style.css", "app.js"} or re.fullmatch(r"assets/[\w-]+\.jpg", path):
            file = ROOT / path
            if file.is_file():
                mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
                if path.endswith(".js"):
                    mime = "text/javascript; charset=utf-8"
                return self.reply(200, file.read_bytes(), mime)
        self.reply(404, {"error": "Страница не найдена."})

    def do_POST(self):
        if not self.local():
            return
        url = urlsplit(self.path)
        evaluating = url.path == "/api/judge"
        if not evaluating and url.path != "/api/generate":
            return self.reply(404, {"error": "Неизвестный метод."})
        model = parse_qs(url.query).get("model", [""])[0]
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        is_json = self.headers.get_content_type() == "application/json"
        if evaluating and not is_json:
            return self.reply(400, {"error": "Для оценки нужен JSON с фото, промптом и рецептом."})
        if not 0 < length <= (MAX_JSON if is_json else MAX_IMAGE) or (not evaluating and not model):
            return self.reply(400, {"error": "Укажите модель и изображение до 20 МБ."})
        payload = self.rfile.read(length)
        prompt = PROMPT
        if is_json:
            try:
                data = json.loads(payload)
                prompt = data["prompt"]
                image = base64.b64decode(data["image"], validate=True)
            except (ValueError, KeyError, TypeError):
                return self.reply(400, {"error": "Проверьте промпт и изображение."})
            if len(image) > MAX_IMAGE:
                return self.reply(400, {"error": "Выберите изображение до 20 МБ."})
        else:
            image = payload  # Older clients send the image directly and use the default prompt.
        if not image_media_type(image):
            return self.reply(400, {"error": "Нужен файл JPEG, PNG или WebP."})
        if evaluating:
            return self.serve_judge(image, prompt, data.get("recipe"), data.get("reference"))
        self.serve_api(model, image, prompt)

    def serve_judge(self, image, prompt, recipe, reference):
        if (not isinstance(prompt, str) or not prompt.strip() or not isinstance(recipe, str)
                or (reference is not None and not isinstance(reference, str))):
            return self.reply(400, {"error": "Укажите промпт и текст рецепта. Эталон задаётся текстом."})
        if not judge_available():
            return self.reply(503, {"error": "Ключ DEEPSEEK_API_KEY не задан."})
        try:
            result = 200, {"score": judge_recipe(recipe, image, prompt, reference=reference),
                           "model": JUDGE_MODEL}
        except RecipeJudgeError as exc:
            result = 502, {"error": str(exc)}
        try:
            self.reply(*result)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


class LocalServer(ThreadingHTTPServer):
    # Windows otherwise allows a second process to take over the same port.
    allow_reuse_address = os.name != "nt"


def main():
    url = f"http://127.0.0.1:{PORT}"
    if "--open" in sys.argv:
        try:
            with OPENER.open(url, timeout=3) as existing:
                if existing.read(65536) == (ROOT / "index.html").read_bytes():
                    webbrowser.open(url)
                    return
        except API_ERRORS:
            pass
    with LocalServer(("127.0.0.1", PORT), Handler) as server:
        process = start_local_ollama()
        print(url, flush=True)
        try:
            if "--open" in sys.argv:
                webbrowser.open(url)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            SMOL.close()
            QWEN_LORA.close()
            if process and process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


if __name__ == "__main__":
    main()
