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

from typing import Any, Optional

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

pytest.importorskip("datasets")
pytest.importorskip("vllm_omni")

from verl.experimental.agent_loop.agent_loop import DictConfigWrap
from verl.experimental.agent_loop.diffusion_agent_loop import DiffusionAgentLoopOutput
from verl.experimental.agent_loop.single_turn_agent_loop import AlpamayoSingleTurnAgentLoop
from verl.workers.rollout.replica import DiffusionOutput


class _DummyDataset:
    @classmethod
    async def process_vision_info(cls, messages, image_patch_size, config):
        del cls, messages, image_patch_size, config
        return [], []


class _FakeBaseTokenizer:
    padding_side = "right"

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict]] = None,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        **kwargs,
    ) -> list[int]:
        del messages, tools, add_generation_prompt, tokenize, kwargs
        return [101, 102]

    def pad(
        self,
        encoded_inputs: dict[str, list[int]],
        *,
        padding: str,
        max_length: int,
        return_tensors: str,
        return_attention_mask: bool,
    ) -> dict[str, torch.Tensor]:
        del padding, return_tensors
        input_ids = encoded_inputs["input_ids"]
        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]

        pad_len = max_length - len(input_ids)
        if self.padding_side == "left":
            padded_ids = [0] * pad_len + input_ids
            attention_mask = [0] * pad_len + [1] * len(input_ids)
        else:
            padded_ids = input_ids + [0] * pad_len
            attention_mask = [1] * len(input_ids) + [0] * pad_len

        output = {"input_ids": torch.tensor([padded_ids], dtype=torch.long)}
        if return_attention_mask:
            output["attention_mask"] = torch.tensor([attention_mask], dtype=torch.long)
        return output


class _FakeAlpamayoTokenizer:
    pad_token_id = 7
    traj_token_ids = {"future_start": 99}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del text, add_special_tokens
        return [901, 902, 903]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del ids, skip_special_tokens
        return "<alpamayo-cot>"


class _FakeServerManager:
    def __init__(self, output: DiffusionOutput):
        self.output = output
        self.calls: list[dict[str, Any]] = []

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: list[Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        **kwargs: Any,
    ) -> DiffusionOutput:
        self.calls.append(
            {
                "request_id": request_id,
                "prompt_ids": prompt_ids,
                "sampling_params": sampling_params,
                "image_data": image_data,
                "video_data": video_data,
                **kwargs,
            }
        )
        return self.output


@pytest.mark.asyncio
async def test_alpamayo_single_turn_agent_loop_accepts_structured_prompt(monkeypatch: pytest.MonkeyPatch):
    import verl.experimental.agent_loop.single_turn_agent_loop as loop_module

    fake_alpamayo_tokenizer = _FakeAlpamayoTokenizer()
    monkeypatch.setattr(loop_module, "build_alpamayo_stage0_tokenizer", lambda _: fake_alpamayo_tokenizer)

    pred_xyz = torch.tensor(
        [[[[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [2.0, 1.0, 0.0], [3.0, 1.5, 0.0]]]],
        dtype=torch.float32,
    )
    cot_token_ids = torch.tensor([[[11, 12, 13]]], dtype=torch.long)
    server_manager = _FakeServerManager(
        DiffusionOutput(
            diffusion_output=pred_xyz,
            log_probs=None,
            extra_fields={
                "pred_xyz": pred_xyz,
                "cot_token_ids": cot_token_ids,
                "stage0_context_used": True,
            },
        )
    )

    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 16,
                    "response_length": 16,
                    "multi_turn": {"tool_config_path": None},
                },
                "model": {
                    "path": "/share/models/Alpamayo-1.5-10B",
                },
            },
            "data": {
                "tool_config_path": None,
                "apply_chat_template_kwargs": {},
            },
        }
    )

    loop = AlpamayoSingleTurnAgentLoop(
        trainer_config=DictConfigWrap(config),
        server_manager=server_manager,
        tokenizer=_FakeBaseTokenizer(),
        processor=None,
        dataset_cls=_DummyDataset,
        data_config=DictConfigWrap(config.data),
    )

    image = Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8))
    raw_prompt = {
        "prompt": "alpamayo structured prompt",
        "multi_modal_data": {"image": [image]},
        "additional_information": {
            "ego_history_xyz": torch.zeros((1, 1, 16, 3), dtype=torch.float32),
            "ego_history_rot": torch.zeros((1, 1, 16, 3, 3), dtype=torch.float32),
        },
    }
    ego_future_xyz = pred_xyz.clone()

    out = await loop.run(
        sampling_params={"seed": 123, "num_inference_steps": 8, "guidance_scale": 5.0},
        raw_prompt=raw_prompt,
        ego_future_xyz=ego_future_xyz,
    )

    assert isinstance(out, DiffusionAgentLoopOutput)
    assert out.prompt_ids == [901, 902, 903]
    assert out.response_diffusion_output is pred_xyz
    assert out.extra_fields["cot_text"] == "<alpamayo-cot>"
    assert out.extra_fields["stage0_context_used"] is True
    assert out.extra_fields["minADE_m"] == pytest.approx(0.0)
    assert out.multi_modal_data["images"] == [image]

    assert len(server_manager.calls) == 1
    call = server_manager.calls[0]
    assert call["prompt_ids"] == [901, 902, 903]
    assert call["prompt"]["prompt"] == "alpamayo structured prompt"
    assert call["prompt"]["multi_modal_data"]["image"] == [image]
    assert call["prompt"]["additional_information"]["alpamayo_model_path"] == "/share/models/Alpamayo-1.5-10B"
    assert len(call["sampling_params"]) == 2
    assert call["sampling_params"][0].seed == 123
    assert call["sampling_params"][0].stop_token_ids == [7]
    assert call["sampling_params"][0].extra_args["alpamayo_stop_after_token_id"] == 99
    assert call["sampling_params"][0].extra_args["alpamayo_forced_stop_token_id"] == 7
    assert call["sampling_params"][1].seed == 123
    assert call["sampling_params"][1].num_inference_steps == 8
    assert call["sampling_params"][1].guidance_scale == pytest.approx(5.0)
