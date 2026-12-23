import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
import torch
from safetensors.torch import load_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel


DONOR_ID = "Qwen/Qwen3.5-9B"
DONOR_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DONOR_URL = f"https://huggingface.co/{DONOR_ID}/resolve/{DONOR_REVISION}"
VISION_PREFIX = "model.visual."


def download_vision_checkpoint(cache_dir):
    cache_dir = Path(cache_dir) / f"Qwen3.5-9B-vision-{DONOR_REVISION}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    config_path = cache_dir / "config.json"
    weights_path = cache_dir / "vision.safetensors"
    if config_path.is_file() and weights_path.is_file():
        return config_path, weights_path

    with requests.Session() as session:
        response = session.get(f"{DONOR_URL}/config.json", timeout=60)
        response.raise_for_status()
        config = response.json()
        response = session.get(f"{DONOR_URL}/model.safetensors.index.json", timeout=60)
        response.raise_for_status()
        weight_map = response.json()["weight_map"]
        vision_names = {key for key in weight_map if key.startswith(VISION_PREFIX)}
        shard, = {weight_map[key] for key in vision_names}
        shard_url = f"{DONOR_URL}/{shard}"

        def open_range(start, stop):
            requested = f"bytes={start}-{stop}"
            result = session.get(shard_url, headers={"Range": requested}, stream=True, timeout=90)
            if result.status_code != 206 or not result.headers.get("Content-Range", "").startswith(
                f"bytes {start}-{stop}/"
            ):
                result.close()
                raise RuntimeError(f"Hugging Face did not return the requested range {requested}.")
            return result

        with open_range(0, 7) as response:
            header_size = int.from_bytes(response.content, "little")
        if not 0 < header_size < 8 * 1024 * 1024:
            raise RuntimeError(f"Unexpected safetensors header size: {header_size}.")
        with open_range(8, 7 + header_size) as response:
            header = json.loads(response.content)

        tensors = sorted(vision_names, key=lambda key: header[key]["data_offsets"][0])
        data_start = header[tensors[0]]["data_offsets"][0]
        data_end = data_start
        subset_header = {}
        for key in tensors:
            spec = header[key]
            start, end = spec["data_offsets"]
            if start != data_end or end <= start:
                raise RuntimeError("The donor vision tensors must occupy a contiguous range.")
            subset_header[key.removeprefix(VISION_PREFIX)] = {
                **spec, "data_offsets": [start - data_start, end - data_start],
            }
            data_end = end

        encoded = json.dumps(subset_header, separators=(",", ":")).encode("utf-8")
        encoded += b" " * (-len(encoded) % 8)
        total_bytes = data_end - data_start
        payload_offset = 8 + header_size
        print(f"Скачиваю {total_bytes / 10**6:.0f} МБ весов энкодера {DONOR_ID}.", flush=True)
        with NamedTemporaryFile(dir=cache_dir, suffix=".partial", delete=False) as file:
            temporary = Path(file.name)
            try:
                file.write(len(encoded).to_bytes(8, "little"))
                file.write(encoded)
                received = 0
                next_update = 64 * 1024 * 1024
                with open_range(data_start + payload_offset, data_end + payload_offset - 1) as response:
                    for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                        file.write(chunk)
                        received += len(chunk)
                        if received >= next_update:
                            print(f"Веса энкодера {received / total_bytes:.0%}", flush=True)
                            next_update += 64 * 1024 * 1024
                if received != total_bytes:
                    raise IOError(f"Expected {total_bytes} vision bytes, received {received}.")
                file.close()
                temporary.replace(weights_path)
                config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            finally:
                file.close()
                temporary.unlink(missing_ok=True)
    return config_path, weights_path


class HybridVision(torch.nn.Module):
    def __init__(self, encoder, input_size, language_size):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.projector = torch.nn.Linear(input_size, language_size, dtype=torch.float32)
        self.spatial_merge_size = encoder.spatial_merge_size

    @property
    def dtype(self):
        return self.encoder.dtype

    def forward(self, pixel_values, grid_thw, **kwargs):
        with torch.no_grad():
            self.encoder.eval()
            output = self.encoder(pixel_values, grid_thw=grid_thw, **kwargs)
        output.pooler_output = self.projector(output.pooler_output.float())
        return output


def install_donor(model, cache_dir, dtype):
    config_path, weights_path = download_vision_checkpoint(cache_dir)
    source = json.loads(config_path.read_text(encoding="utf-8"))["vision_config"]
    current = model.config.vision_config.to_dict()
    for field in ("patch_size", "temporal_patch_size", "spatial_merge_size", "in_channels"):
        if source[field] != current[field]:
            raise ValueError(f"The donor image processor differs in {field}.")
    config = Qwen3_5VisionConfig(**source)
    config._attn_implementation = "sdpa"
    weights = load_file(weights_path)
    with torch.device("meta"):
        encoder = Qwen3_5VisionModel(config)
    # The vision rotary frequencies are a non-persistent buffer and are not in the checkpoint.
    encoder.rotary_pos_emb = type(encoder.rotary_pos_emb)(config.hidden_size // config.num_heads // 2)
    encoder.load_state_dict(weights, assign=True, strict=True)
    encoder.to(dtype=dtype)
    model.requires_grad_(False)
    model.model.visual = HybridVision(encoder, config.out_hidden_size, model.config.text_config.hidden_size)
    return model.model.visual.projector
