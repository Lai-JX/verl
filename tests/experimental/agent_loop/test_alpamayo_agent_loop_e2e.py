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
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import ray
import torch
import yaml
from omegaconf import OmegaConf

pytest.importorskip("datasets")
pytest.importorskip("vllm_omni")

from examples.alpamayo.dataset import AlpamayoDemoDataset
from examples.alpamayo.ref.alpamayo1_5.load_physical_aiavdataset_local import (
    load_physical_aiavdataset,
)
from verl.experimental.agent_loop.agent_loop import AgentLoopManager, DictConfigWrap
from verl.experimental.agent_loop.single_turn_agent_loop import AlpamayoSingleTurnAgentLoop
from verl.protocol import DataProto
from verl.workers.rollout.replica import DiffusionOutput, RolloutMode
from verl.workers.rollout.vllm_rollout.vllm_omni_multistage_server import (
    vLLMOmniMultiStageHttpServer,
)

MODEL_PATH = "/share/models/Alpamayo-1.5-10B"
DATASET_PATH = "/share/datasets/ncore_10clips/train.jsonl"
CLIP_ID = "100ae358-f548-49b8-af4d-c0afdbcfe9ed"
YAML_PATH = str(
    Path(__import__("vllm_omni").__file__).resolve().parent / "model_executor" / "stage_configs" / "alpamayo1_5.yaml"
)

pytestmark = [pytest.mark.vllm_omni, pytest.mark.asyncio]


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
    ) -> dict[str, Any]:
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

        import torch

        output = {"input_ids": torch.tensor([padded_ids], dtype=torch.long)}
        if return_attention_mask:
            output["attention_mask"] = torch.tensor([attention_mask], dtype=torch.long)
        return output


class _RayServerManager:
    def __init__(self, server):
        self.server = server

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
        del image_data, video_data
        return await self.server.generate.remote(
            request_id=request_id,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            **kwargs,
        )


def _get_clip_row(clip_id: str = CLIP_ID) -> dict[str, Any]:
    with Path(DATASET_PATH).open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item["clip_id"] == clip_id:
                return item
    raise ValueError(f"clip_id not found: {clip_id}")


def _build_two_stage_yaml(src_yaml_path: str = YAML_PATH) -> str:
    with open(src_yaml_path, "r", encoding="utf-8") as f:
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

    _, temp_path = tempfile.mkstemp(prefix="alpamayo_agent_loop_", suffix=".yaml")
    Path(temp_path).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return temp_path


@pytest.fixture(scope="module")
def init_alpamayo_server():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"model path not found: {MODEL_PATH}")
    if not Path(DATASET_PATH).exists():
        pytest.skip(f"dataset path not found: {DATASET_PATH}")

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

    two_stage_yaml_path = _build_two_stage_yaml()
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
            "path": MODEL_PATH,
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

    yield server

    Path(two_stage_yaml_path).unlink(missing_ok=True)
    ray.shutdown()


async def test_alpamayo_dataset_to_single_turn_agent_loop_e2e(
    init_alpamayo_server,
):
    clip_row = _get_clip_row()

    dataset_cfg = OmegaConf.create(
        {
            "t0_us": clip_row.get("t0_us", 5_100_000),
            # "num_frames": 1,
        }
    )
    dataset = AlpamayoDemoDataset(
        data_files=DATASET_PATH,
        tokenizer=None,
        config=dataset_cfg,
        max_samples=1,
    )
    sample = dataset[0]

    gt_data = load_physical_aiavdataset(
        clip_id=clip_row["clip_id"],
        t0_us=int(clip_row.get("t0_us", 5_100_000)),
        ncore_manifest_path=clip_row["ncore_manifest_path"],
        ncore_root=clip_row["ncore_root"],
        extract_cache_dir=clip_row["extract_cache_dir"],
        num_frames=1,
    )

    loop_cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 4096,
                    "response_length": 512,
                    "multi_turn": {"tool_config_path": None},
                },
                "model": {
                    "path": MODEL_PATH,
                },
            },
            "data": {
                "tool_config_path": None,
                "apply_chat_template_kwargs": {},
            },
        }
    )

    loop = AlpamayoSingleTurnAgentLoop(
        trainer_config=DictConfigWrap(loop_cfg),
        server_manager=_RayServerManager(init_alpamayo_server),
        tokenizer=_FakeBaseTokenizer(),
        processor=None,
        dataset_cls=AlpamayoDemoDataset,
        data_config=DictConfigWrap(loop_cfg.data),
    )

    out = await loop.run(
        sampling_params={
            "seed": 42,
            "num_inference_steps": 10,
            "guidance_scale": 7.5,
        },
        raw_prompt=sample["raw_prompt"],
        ego_future_xyz=gt_data["ego_future_xyz"],
    )

    assert out.response_diffusion_output is not None
    assert out.extra_fields.get("pred_xyz") is not None
    assert out.extra_fields.get("cot_token_ids") is not None
    assert "minADE_m" in out.extra_fields
    assert out.extra_fields["minADE_m"] >= 0.0
    assert out.extra_fields.get("cot_text")


@pytest.mark.skipif(
    os.environ.get("RUN_ALPAMAYO_MANAGER_E2E") != "1",
    reason="heavy local e2e; set RUN_ALPAMAYO_MANAGER_E2E=1 to enable",
)
def test_alpamayo_agent_loop_manager_generate_sequences_e2e():
    if not Path(MODEL_PATH).exists():
        pytest.skip(f"model path not found: {MODEL_PATH}")
    if not Path(DATASET_PATH).exists():
        pytest.skip(f"dataset path not found: {DATASET_PATH}")

    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    with initialize_config_dir(config_dir=os.path.abspath("verl/trainer/config")):
        config = compose(config_name="diffusion_trainer")

    config.actor_rollout_ref.model.path = MODEL_PATH
    config.actor_rollout_ref.model.model_type = "diffusion_model"
    config.actor_rollout_ref.model.trust_remote_code = True
    with open_dict(config.actor_rollout_ref.model):
        config.actor_rollout_ref.model.lora_rank = 0
        config.actor_rollout_ref.model.lora = {"rank": 0, "merge": False}
    config.actor_rollout_ref.rollout.name = "vllm_omni_multistage"
    config.actor_rollout_ref.rollout.mode = "async"
    config.actor_rollout_ref.rollout.nnodes = 1
    config.actor_rollout_ref.rollout.n_gpus_per_node = 1
    config.actor_rollout_ref.rollout.tensor_model_parallel_size = 1
    config.actor_rollout_ref.rollout.data_parallel_size = 1
    config.actor_rollout_ref.rollout.pipeline_model_parallel_size = 1
    config.actor_rollout_ref.rollout.agent.num_workers = 1
    config.actor_rollout_ref.rollout.agent.default_agent_loop = "alpamayo_single_turn_agent"
    config.actor_rollout_ref.rollout.agent.agent_loop_config_path = None
    config.actor_rollout_ref.rollout.calculate_log_probs = False
    config.actor_rollout_ref.rollout.num_inference_steps = 10
    config.actor_rollout_ref.rollout.engine_kwargs.vllm_omni = {
        "stage_configs_path": _build_two_stage_yaml(),
    }
    config.data.custom_cls.path = "pkg://examples.alpamayo.dataset"
    config.data.custom_cls.name = "AlpamayoDemoDataset"
    config.data.apply_chat_template_kwargs = {}
    config.data.tool_config_path = None
    config.data.max_prompt_length = 4096
    with open_dict(config.actor_rollout_ref.model.extra_configs):
        config.actor_rollout_ref.model.extra_configs.max_sequence_length = 4096

    clip_row = _get_clip_row()

    dataset_cfg = OmegaConf.create(
        {
            "t0_us": clip_row.get("t0_us", 5_100_000),
            # "num_frames": 1,
        }
    )
    dataset = AlpamayoDemoDataset(
        data_files=DATASET_PATH,
        tokenizer=None,
        config=dataset_cfg,
        max_samples=1,
    )
    sample = dataset[0]
    gt_data = load_physical_aiavdataset(
        clip_id=clip_row["clip_id"],
        t0_us=int(clip_row.get("t0_us", 5_100_000)),
        ncore_manifest_path=clip_row["ncore_manifest_path"],
        ncore_root=clip_row["ncore_root"],
        extract_cache_dir=clip_row["extract_cache_dir"],
        num_frames=1,
    )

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

    try:
        agent_loop_manager = AgentLoopManager.create(config)

        batch = DataProto(
            non_tensor_batch={
                "raw_prompt": np.array([sample["raw_prompt"]], dtype=object),
                "ego_future_xyz": np.array([gt_data["ego_future_xyz"]], dtype=object),
                "data_source": np.array(["alpamayo_demo"], dtype=object),
                "reward_model": np.array([{"style": "rule", "ground_truth": ""}], dtype=object),
            },
        )

        result = agent_loop_manager.generate_sequences(prompts=batch)

        assert len(result) == 1
        assert "responses" in result.batch
        assert "prompts" in result.batch
        assert result.batch["responses"].shape[0] == 1
        assert "pred_xyz" in result.batch
        assert result.batch["pred_xyz"].shape[0] == 1
        assert "cot_token_ids" in result.batch
        assert result.batch["cot_token_ids"].shape[0] == 1

        non_tensor = result.non_tensor_batch
        assert "__num_turns__" in non_tensor
        assert int(non_tensor["__num_turns__"][0]) == 2
        assert non_tensor["cot_text"][0]
        assert float(non_tensor["minADE_m"][0]) >= 0.0
        print(non_tensor["minADE_m"][0])
    finally:
        stage_configs_path = config.actor_rollout_ref.rollout.engine_kwargs.vllm_omni["stage_configs_path"]
        Path(stage_configs_path).unlink(missing_ok=True)
        ray.shutdown()
