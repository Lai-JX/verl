# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import importlib
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generator, Optional

import torch
from omegaconf import MISSING
from torch.distributed.device_mesh import DeviceMesh

from verl import DataProto
from verl.base_config import BaseConfig
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.fs import copy_to_local
from verl.utils.import_utils import import_external_libs
from verl.utils import hf_processor, hf_tokenizer
from verl.workers.config import DiffusionModelConfig, HFModelConfig, RolloutConfig

__all__ = ["BaseRollout"]


@dataclass
class _OmniMultiStageRolloutModelConfig(BaseConfig):
    """Lightweight model config for stage-config driven vLLM-Omni rollouts.

    Alpamayo-style multistage Omni models are described by a stage YAML and do
    not expose a top-level diffusers `model_index.json`, so the standard
    `DiffusionModelConfig` cannot be used here.
    """

    _mutable_fields = {
        "model_type",
        "tokenizer_path",
        "tokenizer",
        "processor",
        "local_path",
        "local_tokenizer_path",
        "architecture",
    }

    path: str = MISSING
    architecture: Optional[str] = None
    local_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    local_tokenizer_path: Optional[str] = None
    model_type: str = "diffusion_model"
    load_tokenizer: bool = True
    tokenizer: Any = None
    processor: Any = None
    use_shm: bool = False
    trust_remote_code: bool = False
    custom_chat_template: Optional[str] = None
    external_lib: Optional[str] = None
    enable_gradient_checkpointing: bool = True
    lora_rank: int = 0
    lora_alpha: int = 64
    lora_init_weights: str = "gaussian"
    target_modules: Optional[Any] = "all-linear"
    target_parameters: Optional[list[str]] = None
    exclude_modules: Optional[str] = None
    lora_adapter_path: Optional[str] = None
    lora: dict[str, Any] = field(default_factory=dict)
    height: int = 512
    width: int = 512
    num_inference_steps: int = 10
    extra_configs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        import_external_libs(self.external_lib)
        if self.tokenizer_path is None:
            candidate = os.path.join(self.path, "tokenizer")
            self.tokenizer_path = candidate if os.path.exists(candidate) else self.path
        self.local_path = copy_to_local(self.path, use_shm=self.use_shm)

        if self.load_tokenizer:
            try:
                from vllm_omni.model_executor.stage_input_processors.alpamayo1_5 import (
                    build_alpamayo_stage0_tokenizer,
                )

                self.tokenizer = build_alpamayo_stage0_tokenizer(self.path)
                self.local_tokenizer_path = self.tokenizer_path
            except Exception:
                self.local_tokenizer_path = copy_to_local(self.tokenizer_path, use_shm=self.use_shm)
                self.tokenizer = hf_tokenizer(
                    self.local_tokenizer_path,
                    trust_remote_code=self.trust_remote_code,
                    use_fast=True,
                )
            processor_path = os.path.join(self.local_path, "processor")
            if os.path.exists(processor_path):
                self.processor = hf_processor(processor_path, trust_remote_code=self.trust_remote_code)
            else:
                self.processor = None


class BaseRollout(ABC):
    """Base class for rollout."""

    def __init__(
        self,
        config: RolloutConfig,
        model_config: HFModelConfig | DiffusionModelConfig,
        device_mesh: DeviceMesh,
        *args,
        **kwargs,
    ):
        self.config = omega_conf_to_dataclass(config)
        if self.config.name == "vllm_omni_multistage":
            self.model_config = omega_conf_to_dataclass(
                model_config,
                dataclass_type=_OmniMultiStageRolloutModelConfig,
            )
        else:
            self.model_config = omega_conf_to_dataclass(model_config)
        self.device_mesh = device_mesh

    @abstractmethod
    async def resume(self, tags: list[str]):
        """Resume rollout weights or kv cache in GPU memory.

        Args:
            tags: weights or kv_cache.
        """
        pass

    @abstractmethod
    async def update_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        **kwargs,
    ):
        """Update the weights of the rollout model.

        Args:
            weights: A generator that yields the name of the weight tensor and the tensor itself.
        """
        pass

    @abstractmethod
    async def release(self):
        """Release weights and kv cache in GPU memory."""
        pass

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """Batch generate sequences in sync mode.

        Args:
            prompts: The input prompts.

        Returns:
            The output sequences.
        """
        raise NotImplementedError


_ROLLOUT_REGISTRY = {
    ("vllm", "async"): "verl.workers.rollout.vllm_rollout.ServerAdapter",
    ("vllm_omni", "async"): "verl.workers.rollout.vllm_rollout.ServerAdapter",
    ("vllm_omni_multistage", "async"): "verl.workers.rollout.vllm_rollout.ServerAdapter",
    ("sglang", "async"): "verl.workers.rollout.sglang_rollout.sglang_rollout.ServerAdapter",
    ("trtllm", "async"): "verl.workers.rollout.trtllm_rollout.trtllm_rollout.ServerAdapter",
}


def get_rollout_class(rollout_name: str, mode: str = "async") -> type[BaseRollout]:
    """Get the rollout class by name.

    Args:
        rollout_name: The name of the rollout.
        mode: The mode of the rollout, async: server mode.

    Returns:
        The rollout class.
    """
    assert (rollout_name, mode) in _ROLLOUT_REGISTRY, f"Rollout {rollout_name} with mode {mode} not found"
    fqdn = _ROLLOUT_REGISTRY[(rollout_name, mode)]
    module_name, class_name = fqdn.rsplit(".", 1)
    rollout_module = importlib.import_module(module_name)
    return getattr(rollout_module, class_name)
