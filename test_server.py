"""Offline checks for the local Ollama adapter. No model or running Ollama needed."""
import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import server


class AdapterTest(unittest.TestCase):
    def setUp(self):
        mocked = patch("server.ollama")
        self.api = mocked.start()
        self.addCleanup(mocked.stop)
        self.photo = (server.ROOT / "assets/spaghetti.jpg").read_bytes()
        self.text = "  **Ответ**\r\n\n<script>не выполнять</script>\t  \n"
        self.responses = {
            "tags": {"models": [{"name": "qwen3-vl:4b"}, {"name": "gpt-oss:20b"},
                                {"name": "other:cloud"}, {"name": "remote"}]},
            "show": {"qwen3-vl:4b": {"capabilities": ["vision", "completion", "thinking"]},
                     "gpt-oss:20b": {"capabilities": ["completion"]},
                     "remote": {"remote_host": "example.com", "capabilities": ["vision", "completion"]}},
            "chat": {"message": {"content": self.text}, "eval_count": 45,
                     "eval_duration": 1_500_000_000, "total_duration": 3_000_000_000},
            "ps": {"models": [{"name": "other", "size": 1},
                              {"name": "qwen3-vl:4b", "size": 2**32, "size_vram": 2**31}]},
        }

        def answer(endpoint, payload=None, **kwargs):
            if endpoint == "show":
                return self.responses[endpoint][payload["model"]]
            return self.responses[endpoint]

        self.api.side_effect = answer

    def test_only_local_vision(self):
        self.assertEqual(list(server.vision_models()), ["qwen3-vl:4b"])
        for name in ("gpt-oss:20b", "other:cloud", "remote", "missing"):
            self.assertEqual(server.generate(name, self.photo)[0], 400)
        self.assertFalse(any(c.args[0] == "chat" for c in self.api.call_args_list))

    def test_verbatim_output_and_usage(self):
        status, data = server.generate("qwen3-vl:4b", self.photo)
        self.assertEqual(status, 200)
        self.assertEqual(data["text"], self.text)
        self.assertEqual(data["eval_count"], 45)
        self.assertEqual(data["eval_duration"], 1_500_000_000)
        self.assertEqual((data["size"], data["size_vram"]), (2**32, 2**31))
        request = next(c.args[1] for c in self.api.call_args_list if c.args[0] == "chat")
        self.assertNotIn("format", request)
        self.assertEqual(base64.b64decode(request["messages"][0]["images"][0]), self.photo)
        self.assertEqual(request["messages"][0]["content"], server.PROMPT)

    def test_missing_memory_does_not_discard_output(self):
        self.responses["ps"] = {"models": []}
        status, data = server.generate("qwen3-vl:4b", self.photo)
        self.assertEqual(status, 200)
        self.assertIsNone(data["size"])
        self.assertIsNone(data["size_vram"])
        self.assertEqual(data["text"], self.text)

    def test_custom_prompt_replaces_default_verbatim(self):
        prompt = "  Перечисли продукты.\nТолько список!\n  "
        status, result = server.generate("qwen3-vl:4b", self.photo, prompt)
        self.assertEqual(status, 200)
        body = next(c.args[1] for c in self.api.call_args_list if c.args[0] == "chat")
        self.assertEqual([msg["content"] for msg in body["messages"]], [prompt])
        self.assertEqual(result["text"], self.text)

    def test_reject_blank_prompt_without_model_call(self):
        for value in ("", " \n ", None, 45):
            self.assertEqual(server.generate("qwen3-vl:4b", self.photo, value)[0], 400)
        self.api.assert_not_called()

    def test_smol_worker_receives_original_prompt_and_photo(self):
        prompt = "  What is this food?\n"
        folder = Path("example")
        with patch("server.small_models", return_value={"smolvlm:256m": folder}), \
                patch.object(server.SMOL, "run", return_value=(200, {"text": self.text})) as run:
            status, result = server.generate("smolvlm:256m", self.photo, prompt)
        run.assert_called_once_with(folder, self.photo, prompt)
        self.api.assert_not_called()
        self.assertEqual(status, 200)
        self.assertEqual(result["text"], self.text)

    def test_incomplete_download_is_not_advertised(self):
        with tempfile.TemporaryDirectory() as tmp, patch("server.PORTABLE", Path(tmp)):
            folder = Path(tmp) / "hf" / "SmolVLM-500M-Instruct"
            folder.mkdir(parents=True)
            for name in ("config.json", "processor_config.json", "tokenizer.json", "vocab.json"):
                (folder / name).touch()
            (folder / "model.safetensors.part").touch()
            self.assertEqual(server.small_models(), {})
            (folder / "model.safetensors").touch()
            self.assertEqual(server.small_models(), {"smolvlm:500m": folder})

    def test_qwen_lora_is_routed_to_its_saved_adapter(self):
        model = "qwen3.5:2b-lora"
        folder = Path("example-qwen-adapter")
        with patch("server.lora_models", return_value={model: folder}), \
                patch.object(server.QWEN_LORA, "run", return_value=(200, {"text": self.text})) as run:
            status, result = server.generate(model, self.photo, "Промпт")
        run.assert_called_once_with(folder, self.photo, "Промпт")
        self.api.assert_not_called()
        self.assertEqual((status, result["text"]), (200, self.text))

    def test_qwen_lora_rejects_adapter_for_a_different_base(self):
        model = "qwen3.5:2b-lora"
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"QWEN_2B_ADAPTER_DIR": temp}):
            folder = Path(temp)
            (folder / "adapter_model.safetensors").touch()
            config = folder / "adapter_config.json"
            config.write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-0.8B", "peft_type": "LORA"}))
            self.assertNotIn(model, server.lora_models())
            self.assertEqual(server.generate(model, self.photo)[0], 400)
            config.write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-2B", "peft_type": "LORA"}))
            self.assertEqual(server.lora_models()[model], folder.resolve())


if __name__ == "__main__":
    unittest.main()
