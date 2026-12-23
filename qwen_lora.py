"""Serve a saved Qwen3.5 PEFT adapter in a local Transformers process."""
import base64
import io
import json
import os
from pathlib import Path
import sys
import traceback
from time import perf_counter_ns as now

from smolvlm import DecodeTimer

BASE_REVISIONS = {
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
}


def main(folder):
    start = now()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from PIL import Image, ImageOps
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    folder = Path(folder)
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    base = config["base_model_name_or_path"]
    if base not in BASE_REVISIONS or config.get("peft_type") != "LORA":
        raise ValueError(f"Unsupported Qwen adapter: {folder}")
    revision = config.get("revision") or BASE_REVISIONS[base]
    cache_dir = None
    local_config = Path(__file__).with_name(".ollama-dir")
    if local_config.is_file():
        local_cache = Path(local_config.read_text(encoding="utf-8").strip()) / "hf-training"
        if local_cache.is_dir():
            cache_dir = local_cache

    gpu = torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    dtype = torch.bfloat16 if gpu and torch.cuda.is_bf16_supported() else (
        torch.float16 if gpu else torch.float32)
    model_options = {"revision": revision, "cache_dir": cache_dir, "local_files_only": True}
    processor = AutoProcessor.from_pretrained(base, **model_options)
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
        base, dtype=dtype, attn_implementation="sdpa", use_safetensors=True, **model_options)
    model = PeftModel.from_pretrained(backbone, folder).to(device).eval()
    end_token = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if gpu:
        torch.cuda.synchronize()
    loaded = now() - start

    @torch.inference_mode()
    def infer(request):
        opts = request["options"]
        torch.manual_seed(opts["seed"])
        with Image.open(io.BytesIO(base64.b64decode(request["image"]))) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
        # Match the photo resolution used for training these adapters.
        photo.thumbnail((448, 448), Image.Resampling.LANCZOS)
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": request["prompt"]},
        ]}]
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = processor(
            text=[prompt], images=[photo], add_special_tokens=False, padding=True,
            return_mm_token_type_ids=True, return_tensors="pt",
        ).to(device=device, dtype=dtype)
        length = inputs["input_ids"].shape[-1]
        budget = min(opts["num_predict"], opts["num_ctx"] - length)
        if budget < 1:
            return {"error": "Промпт вместе с фото превышает контекст модели."}

        timer = DecodeTimer()
        sampling = {"do_sample": opts["temperature"] > 0}
        if sampling["do_sample"]:
            sampling["temperature"] = opts["temperature"]
        output = model.generate(
            **inputs, **sampling, use_cache=True, max_new_tokens=budget, streamer=timer,
            repetition_penalty=opts["repeat_penalty"], eos_token_id=end_token,
            pad_token_id=processor.tokenizer.pad_token_id)
        ids = output[0, length:]
        count = ids.numel()
        limited = count == budget and ids[-1].item() != end_token
        text = processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        del ids, output, inputs
        memory = torch.cuda.memory_allocated() if gpu else model.get_memory_footprint()
        return {
            "text": text, "done_reason": "length" if limited else "stop",
            "load_duration": loaded, "eval_count": count,
            "eval_duration": timer.finished - timer.started if count > 1 else None,
            "decode_count": max(count - 1, 0), "size": memory,
            "size_vram": memory if gpu else 0,
            "memory_source": "PyTorch CUDA allocated" if gpu else "PyTorch CPU weights",
            "base_model": base,
        }

    for line in sys.stdin.buffer:
        try:
            result = infer(json.loads(line))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            result = {"error": "Ошибка обработки в Qwen с LoRA. См. logs/qwen_lora.log."}
        print(json.dumps(result), flush=True)
        loaded = 0


if __name__ == "__main__":
    main(sys.argv[1])
