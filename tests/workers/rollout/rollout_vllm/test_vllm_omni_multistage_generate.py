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

"""
E2E test for vLLMOmniMultiStageHttpServer using the Alpamayo two-stage flow.

Usage:
    pytest tests/workers/rollout/rollout_vllm/test_vllm_omni_multistage_generate.py -v -s
    python tests/workers/rollout/rollout_vllm/test_vllm_omni_multistage_generate.py
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import ray
from omegaconf import OmegaConf
import torch
import yaml
from PIL import Image
from vllm import SamplingParams
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.stage_input_processors.alpamayo1_5 import (
    build_alpamayo_stage0_prompt_text,
    build_alpamayo_stage0_tokenizer,
)

from verl.workers.rollout.replica import DiffusionOutput, RolloutMode
from verl.workers.rollout.vllm_rollout.vllm_omni_multistage_server import (
    vLLMOmniMultiStageHttpServer,
)

from alpamayo1_5 import helper
from alpamayo1_5.load_physical_aiavdataset_local import load_physical_aiavdataset

MODEL_PATH = "/share/models/Alpamayo-1.5-10B"
DATASET_PATH = "/share/datasets/ncore_10clips"
CLIP_ID = "100ae358-f548-49b8-af4d-c0afdbcfe9ed"
T0_US = 5_100_000
YAML_PATH = str(
    Path(__import__("vllm_omni").__file__).resolve().parent / "model_executor" / "stage_configs" / "alpamayo1_5.yaml"
)


def get_clip_msg(clip_id: str = CLIP_ID) -> dict[str, object]:
    json_path = Path(DATASET_PATH) / "train.jsonl"
    with json_path.open("r") as f:
        for line in f:
            item = json.loads(line)
            if item["clip_id"] == clip_id:
                return item
    raise ValueError(f"clip_id not found: {clip_id}")


def load_clip_data(clip_id: str = CLIP_ID, t0_us: int = T0_US) -> dict[str, object]:
    clip_msg = get_clip_msg(clip_id)
    return load_physical_aiavdataset(
        clip_id=clip_id,
        t0_us=t0_us,
        ncore_manifest_path=clip_msg["ncore_manifest_path"],
        ncore_root=clip_msg["ncore_root"],
        extract_cache_dir=clip_msg["extract_cache_dir"],
    )


def tensor_to_pil(frame: torch.Tensor) -> Image.Image:
    image = frame.detach().cpu()
    if image.ndim != 3:
        raise ValueError(f"unexpected frame shape: {tuple(image.shape)}")
    if image.shape[0] in (1, 3):
        image = image.permute(1, 2, 0)
    if image.dtype != torch.uint8:
        if image.max() <= 1.0:
            image = (image * 255).clamp(0, 255)
        else:
            image = image.clamp(0, 255)
        image = image.to(torch.uint8)
    return Image.fromarray(image.numpy())


def flatten_frames(data: dict[str, object]) -> torch.Tensor:
    return data["image_frames"].flatten(0, 1)


def build_prompt_messages(camera_indices: torch.Tensor, num_frames_per_camera: int) -> list[dict[str, object]]:
    num_traj_token = 48
    hist_traj_placeholder = (
        f"<|traj_history_start|>{'<|traj_history|>' * num_traj_token}<|traj_history_end|>"
    )
    user_text = (
        f"{hist_traj_placeholder}"
        "output the chain-of-thought reasoning of the driving process, "
        "then output the future trajectory."
    )

    content: list[dict[str, object]] = []
    for cam_id_tensor in camera_indices:
        cam_id = int(cam_id_tensor.item())
        cam_name = helper.CAMERA_DISPLAY_NAMES.get(cam_id, f"Camera {cam_id}")
        content.append({"type": "text", "text": f"{cam_name}: "})
        for frame_idx in range(num_frames_per_camera):
            content.append({"type": "text", "text": f"frame {frame_idx} "})
            content.append({"type": "image"})

    content.append({"type": "text", "text": user_text})
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a driving assistant that generates safe and accurate actions.",
                }
            ],
        },
        {
            "role": "user",
            "content": content,
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "<|cot_start|>"}],
        },
    ]


def load_shared_data() -> tuple[dict[str, object], torch.Tensor, list[dict[str, object]]]:
    data = load_clip_data()
    frames = flatten_frames(data)
    messages = build_prompt_messages(
        camera_indices=data["camera_indices"],
        num_frames_per_camera=int(data["image_frames"].shape[1]),
    )
    return data, frames, messages


def build_additional_information(data: dict[str, object]) -> dict[str, object]:
    return {
        "ego_history_xyz": data["ego_history_xyz"].cpu(),
        "ego_history_rot": data["ego_history_rot"].cpu(),
        "alpamayo_model_path": MODEL_PATH,
    }


def build_prompt_from_messages(
    messages: list[dict[str, object]],
    *,
    data: dict[str, object],
    frames: torch.Tensor,
    tokenizer: object,
) -> tuple[dict[str, object], str]:
    prompt_text = build_alpamayo_stage0_prompt_text(MODEL_PATH, messages, tokenizer=tokenizer)
    prompt = {
        "prompt": prompt_text,
        "multi_modal_data": {
            "image": [tensor_to_pil(frame) for frame in frames],
        },
        "additional_information": build_additional_information(data),
    }
    return prompt, prompt_text


def build_stage_params(tokenizer: object) -> tuple[SamplingParams, OmniDiffusionSamplingParams]:
    future_start_token_id = int(tokenizer.traj_token_ids["future_start"])
    pad_token_id = int(tokenizer.pad_token_id)
    stage0_params = SamplingParams(
        temperature=0.6,
        top_p=0.98,
        top_k=40,
        max_tokens=256,
        stop_token_ids=[pad_token_id],
        detokenize=False,
        seed=42,
        n=1,
        extra_args={
            "alpamayo_stop_after_token_id": future_start_token_id,
            "alpamayo_forced_stop_token_id": pad_token_id,
        },
    )
    stage1_params = OmniDiffusionSamplingParams(
        seed=42,
        num_outputs_per_prompt=1,
        num_inference_steps=10,
        guidance_scale=7.5,
    )
    return stage0_params, stage1_params


def build_two_stage_yaml(src_yaml_path: str = YAML_PATH) -> str:
    with open(src_yaml_path, "r") as f:
        config = yaml.safe_load(f)

    stage0 = dict(config["stage_args"][0])
    stage1 = dict(config["stage_args"][1])

    stage0_engine_args = dict(stage0.get("engine_args") or {})
    stage0_engine_args["gpu_memory_utilization"] = 0.65
    stage0_engine_args["max_num_seqs"] = 1
    stage0_engine_args["max_num_batched_tokens"] = 4096
    stage0_engine_args["max_model_len"] = 4096
    stage0["engine_args"] = stage0_engine_args

    stage1_engine_args = dict(stage1.get("engine_args") or {})
    stage1_engine_args["gpu_memory_utilization"] = 0.15
    stage1_engine_args["max_num_seqs"] = 1
    stage1["engine_args"] = stage1_engine_args

    config["stage_args"] = [stage0, stage1]
    runtime_cfg = dict(config.get("runtime") or {})
    runtime_defaults = dict(runtime_cfg.get("defaults") or {})
    runtime_defaults["max_inflight"] = 1
    runtime_cfg["defaults"] = runtime_defaults
    config["runtime"] = runtime_cfg

    _, temp_path = tempfile.mkstemp(prefix="alpamayo_2stage_", suffix=".yaml")
    Path(temp_path).write_text(yaml.safe_dump(config, sort_keys=False))
    return temp_path


@pytest.fixture(scope="module")
def init_server():
    model_path = MODEL_PATH
    if not Path(model_path).exists():
        pytest.skip(f"model path not found: {model_path}")

    ray.init(
        runtime_env={
            "env_vars": {
                "TOKENIZERS_PARALLELISM": "true",
                "NCCL_DEBUG": "WARN",
                "VLLM_LOGGING_LEVEL": "INFO",
            }
        },
        ignore_reinit_error=True,
    )

    two_stage_yaml_path = build_two_stage_yaml()

    rollout_cfg = OmegaConf.create(
        {
            "_target_": "verl.workers.config.DiffusionRolloutConfig",
            "name": "vllm_omni_multistage",
            "mode": "async",
            "tensor_model_parallel_size": 1,
            "data_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "gpu_memory_utilization": 0.85,
            "max_num_batched_tokens": 32768,
            "max_num_seqs": 4,
            "max_model_len": 8192,
            "dtype": "bfloat16",
            "load_format": "auto",
            "enforce_eager": False,
            "enable_chunked_prefill": False,
            "enable_prefix_caching": False,
            "enable_sleep_mode": False,
            "free_cache_engine": True,
            "disable_log_stats": True,
            "engine_kwargs": {
                "vllm_omni": {
                    "stage_configs_path": two_stage_yaml_path,
                }
            },
        }
    )

    model_cfg = OmegaConf.create(
        {
            "_target_": "verl.workers.config.HFModelConfig",
            "path": model_path,
            "trust_remote_code": True,
            "load_tokenizer": False,
        }
    )

    ServerCls = ray.remote(vLLMOmniMultiStageHttpServer)
    server = ServerCls.options(
        runtime_env={
            "env_vars": {
                "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
                "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "1",
                "NCCL_CUMEM_ENABLE": "0",
            }
        },
        max_concurrency=10,
    ).remote(
        config=rollout_cfg,
        model_config=model_cfg,
        rollout_mode=RolloutMode.STANDALONE,
        workers=[],
        replica_rank=0,
        node_rank=0,
        gpus_per_node=1,
        nnodes=1,
        cuda_visible_devices="0",
    )

    ray.get(server.launch_server.remote())

    yield server, two_stage_yaml_path

    Path(two_stage_yaml_path).unlink(missing_ok=True)
    ray.shutdown()

def print_dict_keys_recursive(obj: Any, prefix: str = "") -> None:
    if not isinstance(obj, dict):
        return
    for key, value in obj.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        print(path)
        print_dict_keys_recursive(value, path)
        if isinstance(value, list):
            for item in value:
                print_dict_keys_recursive(item, path)

def test_generate_two_stage_alpamayo(init_server):
    server, _ = init_server

    data, frames, prompt_messages = load_shared_data()
    tokenizer = build_alpamayo_stage0_tokenizer(MODEL_PATH)
    prompt, _ = build_prompt_from_messages(
        prompt_messages,
        data=data,
        frames=frames,
        tokenizer=tokenizer,
    )
    stage0_params, stage1_params = build_stage_params(tokenizer)

    request_id = f"alpamayo_multistage_{uuid4().hex[:8]}"
    output = ray.get(
        server.generate.remote(
            prompt_ids=None,
            prompt=prompt,
            sampling_params=[stage0_params, stage1_params],
            request_id=request_id,
        ),
        timeout=600,
    )

    assert isinstance(output, DiffusionOutput)
    assert output.stop_reason in ("completed", "aborted", None)

    extra = output.extra_fields
    print_dict_keys_recursive(extra)
    structured = extra.get("structured_output") or {}

    pred_xyz = extra.get("pred_xyz")
    if pred_xyz is None:
        pred_xyz = structured.get("pred_xyz")

    pred_rot = extra.get("pred_rot")
    if pred_rot is None:
        pred_rot = structured.get("pred_rot")

    cot_token_ids = extra.get("cot_token_ids")
    if cot_token_ids is None:
        cot_token_ids = structured.get("cot_token_ids")

    assert pred_xyz is not None, "pred_xyz should be present in extra_fields"
    assert pred_rot is not None, "pred_rot should be present in extra_fields"
    assert cot_token_ids is not None, "cot_token_ids should be present in extra_fields"

    assert tuple(pred_xyz.shape)[-1] == 3, f"unexpected pred_xyz shape: {tuple(pred_xyz.shape)}"
    assert len(tuple(cot_token_ids.shape)) >= 2, f"unexpected cot_token_ids shape: {tuple(cot_token_ids.shape)}"

    gt_xy = data["ego_future_xyz"].cpu()[0, 0, :, :2].numpy().T
    pred_xyz_np = pred_xyz.detach().cpu().numpy()
    if pred_xyz_np.ndim == 5:
        pred_xy = pred_xyz_np[0, 0, :, :, :2].transpose(0, 2, 1)
    elif pred_xyz_np.ndim == 4:
        pred_xy = pred_xyz_np[0, :, :, :2].transpose(0, 2, 1)
    else:
        raise ValueError(f"unexpected pred_xyz shape: {pred_xyz_np.shape}")
    ade = np.linalg.norm(pred_xy - gt_xy[None, ...], axis=1).mean(-1)
    min_ade = float(ade.min())

    stage0_context_used = extra.get("stage0_context_used")
    if stage0_context_used is None:
        stage0_context_used = structured.get("stage0_context_used")

    print("stage0_context_used:", stage0_context_used)
    print("pred_xyz.shape:", tuple(pred_xyz.shape))
    print("pred_rot.shape:", tuple(pred_rot.shape))
    print("cot_token_ids.shape:", tuple(cot_token_ids.shape))
    print("cot_token_ids:", cot_token_ids)
    print("cot_text:", tokenizer.decode(cot_token_ids[0, 0].tolist(), skip_special_tokens=False))
    print("minADE:", min_ade, "meters")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
