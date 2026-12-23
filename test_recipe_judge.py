"""Verify DeepSeek integration without an API key or a model server."""
import base64
import csv
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request
from unittest.mock import patch

import benchmark
import recipe_judge
import server

PHOTO = b"\xff\xd8\xfftest image"
RECIPE = "Сырники\nТворог, яйцо, мука. Смешать и обжарить. "


def completion(content, reason="stop"):
    return io.BytesIO(json.dumps({
        "choices": [{"message": {"content": content}, "finish_reason": reason}],
    }).encode())


class RecipeJudgeTest(unittest.TestCase):
    def test_sends_photo_and_unmodified_text_to_deepseek(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}), \
                patch("recipe_judge.urlopen", return_value=completion(" 1\n")) as send:
            self.assertEqual(recipe_judge.judge_recipe(RECIPE, PHOTO, server.PROMPT, reference="Сырники"), 1)
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, recipe_judge.API_URL)
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        payload = json.loads(request.data)
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertEqual(payload["model"], "deepseek-flash")
        self.assertEqual(payload["messages"][0]["content"], recipe_judge.JUDGE_PROMPT)
        text, photo = payload["messages"][1]["content"]
        self.assertEqual(json.loads(text["text"]), {
            "исходное задание": server.PROMPT, "рецепт": RECIPE, "эталон": "Сырники",
        })
        self.assertEqual(photo["image_url"]["url"], "data:image/jpeg;base64," + base64.b64encode(PHOTO).decode())

    def test_accepts_zero_and_rejects_nonbinary_or_incomplete_responses(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}), \
                patch("recipe_judge.urlopen") as send:
            send.return_value = completion("0")
            self.assertEqual(recipe_judge.judge_recipe(RECIPE, PHOTO, server.PROMPT), 0)
            for content, reason in [("1. Подходит", "stop"), ("```1```", "stop"), (None, "stop"), ("0", "length")]:
                with self.subTest(content=content, reason=reason):
                    send.return_value = completion(content, reason)
                    with self.assertRaises(recipe_judge.RecipeJudgeError):
                        recipe_judge.judge_recipe(RECIPE, PHOTO, server.PROMPT)

    def test_missing_key_and_empty_recipe_do_not_call_api(self):
        with patch("recipe_judge.urlopen") as send:
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
                with self.assertRaises(recipe_judge.RecipeJudgeError):
                    recipe_judge.judge_recipe(RECIPE, PHOTO, server.PROMPT)
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}):
                self.assertEqual(recipe_judge.judge_recipe(" \n", PHOTO, server.PROMPT), 0)
        send.assert_not_called()

    def test_local_api_exposes_verdict_and_reports_failure_separately(self):
        body = {"image": base64.b64encode(PHOTO).decode(), "recipe": RECIPE, "prompt": server.PROMPT}
        opener = build_opener(ProxyHandler({}))
        with server.LocalServer(("127.0.0.1", 0), server.Handler) as httpd:
            thread = Thread(target=httpd.serve_forever)
            thread.start()
            try:
                root = f"http://127.0.0.1:{httpd.server_port}"
                request = Request(root + "/api/judge", json.dumps(body).encode(), {"Content-Type": "application/json"})
                with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}), \
                        patch("recipe_judge.urlopen", return_value=completion("0")) as remote:
                    with opener.open(root + "/api/prompt", timeout=5) as response:
                        self.assertTrue(json.load(response)["judge_available"])
                    with opener.open(request, timeout=5) as response:
                        self.assertEqual(json.load(response), {"score": 0, "model": "deepseek-flash"})
                    remote.side_effect = URLError("unavailable")
                    with self.assertRaises(HTTPError) as error:
                        opener.open(request, timeout=5)
                    self.assertEqual(error.exception.code, 502)
                    with error.exception as response:
                        self.assertIn("DeepSeek", json.load(response)["error"])
            finally:
                httpd.shutdown()
                thread.join()


class BenchmarkJudgeTest(unittest.TestCase):
    def test_generation_timing_excludes_evaluation_and_preserves_output_on_failure(self):
        generated = {"text": RECIPE}
        with patch("benchmark.request", side_effect=[generated.copy(), {"score": 0, "model": "deepseek-flash"}]) as send, \
                patch("benchmark.time.perf_counter", side_effect=[100.0, 102.0]):
            score = benchmark.run("local-model", "spaghetti", "prompt", judge=True)
        self.assertEqual(score["recipe_correct"], 0)
        self.assertEqual(score["elapsed_s"], 2.0)
        self.assertEqual(send.call_args.args[1]["recipe"], RECIPE)
        with patch("benchmark.request", side_effect=[generated.copy(), URLError("unavailable")]):
            result = benchmark.run("local-model", "spaghetti", "prompt", judge=True)
        self.assertEqual(result["text"], RECIPE)
        self.assertIsNone(result["recipe_correct"])
        self.assertIn("judge_error", result)

    def test_summary_excludes_missing_scores_from_denominator(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runs = [{"text": RECIPE, "recipe_correct": score, "elapsed_s": 2.0} for score in (0, 1, None)]
            (root / "model.json").write_text(json.dumps({"model": "local-model", "runs": runs}), encoding="utf-8")
            benchmark.summarize(root)
            with (root / "summary.csv").open(newline="", encoding="utf-8-sig") as file:
                [row] = list(csv.DictReader(file))
            self.assertEqual((row["judged"], row["recipe_correct"], row["judge_pass_rate"]), ("2", "1", "0.5"))
