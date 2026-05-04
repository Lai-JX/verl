import copy
import json
from pathlib import Path
from typing import Any, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    from .ref.alpamayo1_5.load_physical_aiavdataset_local import load_physical_aiavdataset
    from .ref.common import (
        build_prompt_from_messages,
        build_prompt_messages,
    )
except ImportError:
    from examples.alpamayo.ref.alpamayo1_5.load_physical_aiavdataset_local import (
        load_physical_aiavdataset,
    )
    from examples.alpamayo.ref.common import (
        build_prompt_from_messages,
        build_prompt_messages,
    )

DEFAULT_T0_US = 5_100_000
DEFAULT_NUM_FRAMES = 1
# DEFAULT_CAMERA_FEATURES = ["camera_front_wide_120fov"]

class AlpamayoDemoDataset(Dataset):
    def __init__(
        self,
        data_files: str | list[str],
        tokenizer: Any,
        config: Any,
        processor: Optional[Any] = None,
        max_samples: int = -1,
    ):
        del processor

        if isinstance(data_files, str):
            data_files = [data_files]

        self.data_files = [str(Path(data_file).expanduser()) for data_file in data_files]
        self.tokenizer = tokenizer
        self.config = config
        self.max_samples = max_samples
        self.prompt_key = config.get("prompt_key", "prompt")
        self.clip_id_key = config.get("clip_id_key", "clip_id")
        self.default_data_source = config.get("default_data_source", "alpamayo_demo")
        self.default_t0_us = int(config.get("t0_us", DEFAULT_T0_US))
        self.default_num_frames = int(config.get("num_frames", DEFAULT_NUM_FRAMES))
        # self.default_camera_features = config.get("camera_features", DEFAULT_CAMERA_FEATURES)
        self.default_ncore_manifest_path = config.get("ncore_manifest_path")
        self.default_ncore_root = config.get("ncore_root")
        self.default_extract_cache_dir = config.get("extract_cache_dir")
        self._read_files()

    def _read_one_file(self, data_file: str) -> Any:
        if data_file.endswith(".jsonl"):
            return [json.loads(line) for line in Path(data_file).read_text(encoding="utf-8").splitlines() if line.strip()]
        if data_file.endswith(".json"):
            payload = json.loads(Path(data_file).read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                raise ValueError(f"JSON demo data must be a list of records: {data_file}")
            return payload
        raise ValueError(f"Unsupported file format: {data_file}")

    def _read_files(self) -> None:
        self.dataframe: list[dict[str, Any]] = []
        for data_file in self.data_files:
            self.dataframe.extend(self._read_one_file(data_file))
        if 0 < self.max_samples < len(self.dataframe):
            self.dataframe = self.dataframe[: self.max_samples]

    def __len__(self) -> int:
        return len(self.dataframe)

    @classmethod
    async def process_vision_info(
        cls,
        messages: list[dict],
        image_patch_size,
        config: Any,
    ) -> tuple[list[Image.Image], list[tuple[torch.Tensor, dict]]]:
        del config
        from qwen_vl_utils import process_vision_info

        images, videos = process_vision_info(
            messages,
            image_patch_size=image_patch_size,
            return_video_metadata=True,
        )
        return images, videos

    def _build_messages_from_clip(self, row_dict: dict[str, Any]) -> dict[str, Any]:
        clip_id = row_dict.get(self.clip_id_key)
        if not clip_id:
            raise ValueError(f"Each Alpamayo raw sample must contain '{self.clip_id_key}'.")

        loaded_sample = load_physical_aiavdataset(
            clip_id=clip_id,
            t0_us=int(row_dict.get("t0_us", self.default_t0_us)),
            # camera_features=row_dict.get("camera_features", self.default_camera_features),
            num_frames=int(row_dict.get("num_frames", self.default_num_frames)),
            ncore_manifest_path=row_dict.get("ncore_manifest_path", self.default_ncore_manifest_path),
            ncore_root=row_dict.get("ncore_root", self.default_ncore_root),
            extract_cache_dir=row_dict.get("extract_cache_dir", self.default_extract_cache_dir),
        )

        frames = loaded_sample["image_frames"].flatten(0, 1)
        
        messages = build_prompt_messages(
            camera_indices=loaded_sample["camera_indices"],
            num_frames_per_camera=int(loaded_sample["image_frames"].shape[1]),
        )

        from vllm_omni.model_executor.stage_input_processors.alpamayo1_5 import (
            build_alpamayo_stage0_prompt_text,
            build_alpamayo_stage0_tokenizer,
        )

        tokenizer = build_alpamayo_stage0_tokenizer("/share/models/Alpamayo-1.5-10B")
        prompt, _ = build_prompt_from_messages(
            messages,
            data=loaded_sample,
            frames=frames,
            tokenizer=tokenizer,
            build_stage0_prompt_text=build_alpamayo_stage0_prompt_text,
        )
        return prompt

    def __getitem__(self, item: int) -> dict[str, Any]:
        row_dict = copy.deepcopy(self.dataframe[item])
        row_dict["raw_prompt"] = self._build_messages_from_clip(row_dict)
        # row_dict["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)

        # row_dict.setdefault("data_source", self.default_data_source)
        # row_dict["ground_truth"] = resolve_ground_truth(row_dict)
        # reward_model = copy.deepcopy(row_dict.get("reward_model") or {})
        # reward_model.setdefault("ground_truth", row_dict["ground_truth"])
        # row_dict["reward_model"] = reward_model

        # extra_info = copy.deepcopy(row_dict.get("extra_info") or {})
        # extra_info.setdefault("index", item)
        # extra_info.update({key: value for key, value in clip_meta.items() if value is not None})
        # row_dict["extra_info"] = extra_info
        # row_dict["index"] = extra_info["index"]
        # row_dict["tools_kwargs"] = extra_info.get("tools_kwargs", {})
        # row_dict["interaction_kwargs"] = extra_info.get("interaction_kwargs", {})
        return row_dict
