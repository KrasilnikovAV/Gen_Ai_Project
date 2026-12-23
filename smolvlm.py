"""Local SmolVLM inference in a child process. One line of JSON per request."""
import base64
import io
import json
import os
import sys
import traceback
from time import perf_counter_ns as now


class DecodeTimer:
    """Transformers streams the prompt first, then one token per call."""
    def __init__(self):
        self.started = None
        self.saw_prompt = False

    def put(self, ids):
        if self.saw_prompt and self.started is None:
            self.started = now()
        self.saw_prompt = True

    def end(self):
        self.finished = now()


def main(folder):
    start = now()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from PIL import Image, ImageOps
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    gpu = torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    dtype = torch.bfloat16 if gpu and torch.cuda.is_bf16_supported() else (
        torch.float16 if gpu else torch.float32)
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        folder, local_files_only=True, use_safetensors=True,
        dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()
    if gpu:
        torch.cuda.synchronize()
    loaded = now() - start

    @torch.inference_mode()
    def infer(req):
        opts = req["options"]
        torch.manual_seed(opts["seed"])
        with Image.open(io.BytesIO(base64.b64decode(req["image"]))) as img:
            image = ImageOps.exif_transpose(img).convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": req["prompt"]}]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=text, images=[image], return_tensors="pt").to(device, dtype)
        length = inputs["input_ids"].shape[1]
        budget = min(opts["num_predict"], opts["num_ctx"] - length)
        if budget < 1:
            return {"error": "Промпт вместе с фото превышает контекст модели."}
        timer = DecodeTimer()
        ids = model.generate(
            **inputs, max_new_tokens=budget, streamer=timer, do_sample=True,
            temperature=opts["temperature"], repetition_penalty=opts["repeat_penalty"])
        new_ids = ids[0, length:]
        answer = processor.decode(new_ids, skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)
        count = len(new_ids)
        del ids, new_ids, inputs
        memory = torch.cuda.memory_allocated() if gpu else model.get_memory_footprint()
        return {
            "text": answer, "done_reason": "length" if count == budget else "stop",
            "load_duration": loaded, "eval_count": count,
            "eval_duration": timer.finished - timer.started if count > 1 else None,
            "decode_count": max(count - 1, 0), "size": memory,
            "size_vram": memory if gpu else 0,
            "memory_source": "PyTorch CUDA allocated" if gpu else "PyTorch CPU weights",
        }

    for line in sys.stdin.buffer:
        try:
            result = infer(json.loads(line))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            result = {"error": "Ошибка обработки в SmolVLM. См. logs/smolvlm.log."}
        print(json.dumps(result), flush=True)
        loaded = 0


if __name__ == "__main__":
    main(sys.argv[1])
