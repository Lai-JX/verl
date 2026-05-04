# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("vllm_omni")

from examples.alpamayo import dataset as dataset_module


def test_alpamayo_demo_dataset_builds_structured_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_file = tmp_path / "alpamayo_samples.jsonl"
    row = {
        "clip_id": "clip-001",
        "t0_us": 5_100_000,
        "num_frames": 1,
        "ncore_manifest_path": "/tmp/manifest.json",
        "ncore_root": "/tmp/ncore",
        "extract_cache_dir": "/tmp/cache",
    }
    data_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

    fake_loaded_sample = {
        "image_frames": torch.zeros((2, 1, 3, 4, 4), dtype=torch.uint8),
        "camera_indices": torch.tensor([0, 2], dtype=torch.int64),
        "ego_history_xyz": torch.zeros((1, 1, 16, 3), dtype=torch.float32),
        "ego_history_rot": torch.zeros((1, 1, 16, 3, 3), dtype=torch.float32),
    }
    captured: dict[str, Any] = {}

    def fake_load_physical_aiavdataset(**kwargs):
        captured["loader_kwargs"] = kwargs
        return fake_loaded_sample

    def fake_build_prompt_messages(camera_indices: torch.Tensor, num_frames_per_camera: int):
        captured["camera_indices"] = camera_indices.clone()
        captured["num_frames_per_camera"] = num_frames_per_camera
        return [{"role": "user", "content": "fake alpamayo prompt"}]

    def fake_build_prompt_from_messages(
        messages,
        *,
        data,
        frames,
        tokenizer,
        build_stage0_prompt_text,
    ):
        captured["messages"] = messages
        captured["frames_shape"] = tuple(frames.shape)
        captured["tokenizer"] = tokenizer
        captured["build_stage0_prompt_text"] = build_stage0_prompt_text
        assert data is fake_loaded_sample
        return (
            {
                "prompt": "structured prompt text",
                "multi_modal_data": {"image": ["img0", "img1"]},
                "additional_information": {
                    "ego_history_xyz": data["ego_history_xyz"],
                    "ego_history_rot": data["ego_history_rot"],
                },
            },
            "structured prompt text",
        )

    monkeypatch.setattr(dataset_module, "load_physical_aiavdataset", fake_load_physical_aiavdataset)
    monkeypatch.setattr(dataset_module, "build_prompt_messages", fake_build_prompt_messages)
    monkeypatch.setattr(dataset_module, "build_prompt_from_messages", fake_build_prompt_from_messages)

    import vllm_omni.model_executor.stage_input_processors.alpamayo1_5 as alpamayo_stage_input

    monkeypatch.setattr(alpamayo_stage_input, "build_alpamayo_stage0_tokenizer", lambda _: "fake-tokenizer")
    monkeypatch.setattr(
        alpamayo_stage_input,
        "build_alpamayo_stage0_prompt_text",
        lambda model_path, messages, tokenizer=None: "unused",
    )

    config = OmegaConf.create(
        {
            "t0_us": 5_100_000,
            "num_frames": 1,
            "ncore_manifest_path": "/default/manifest.json",
            "ncore_root": "/default/ncore",
            "extract_cache_dir": "/default/cache",
        }
    )

    dataset = dataset_module.AlpamayoDemoDataset(
        data_files=str(data_file),
        tokenizer=None,
        config=config,
        max_samples=1,
    )

    assert len(dataset) == 1

    sample = dataset[0]
    prompt = sample["raw_prompt"]

    assert sample["clip_id"] == "clip-001"
    assert isinstance(prompt, dict)
    assert prompt["prompt"] == "structured prompt text"
    assert prompt["multi_modal_data"]["image"] == ["img0", "img1"]
    assert set(prompt["additional_information"]) == {"ego_history_xyz", "ego_history_rot"}

    assert captured["loader_kwargs"]["clip_id"] == "clip-001"
    assert captured["loader_kwargs"]["t0_us"] == 5_100_000
    assert captured["loader_kwargs"]["num_frames"] == 1
    assert captured["loader_kwargs"]["ncore_manifest_path"] == "/tmp/manifest.json"
    assert captured["loader_kwargs"]["ncore_root"] == "/tmp/ncore"
    assert captured["loader_kwargs"]["extract_cache_dir"] == "/tmp/cache"
    assert captured["num_frames_per_camera"] == 1
    assert captured["frames_shape"] == (2, 3, 4, 4)
    assert captured["tokenizer"] == "fake-tokenizer"
