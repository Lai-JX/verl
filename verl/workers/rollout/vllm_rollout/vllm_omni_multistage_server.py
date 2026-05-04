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
Multi-stage vLLM-Omni server for complex diffusion/multi-modal workflows.

Inherits from vLLMOmniHttpServer and adds support for:
1. Stage configuration files (stage_configs_path)
2. Multi-stage sampling parameters (sampling_params_list instead of single sampling_params)
3. Flexible custom_output extraction from multi-stage results
"""

import argparse
import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import ray
from vllm import SamplingParams
from omegaconf import MISSING
from vllm_omni.entrypoints.openai.utils import get_stage_type
from vllm_omni.engine.arg_utils import OmniEngineArgs
from vllm_omni.entrypoints import AsyncOmni
from vllm_omni.entrypoints.openai.api_server import omni_init_app_state
from vllm_omni.inputs.data import OmniCustomPrompt, OmniDiffusionSamplingParams
from vllm.entrypoints.openai.api_server import build_app

from verl.base_config import BaseConfig
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.fs import copy_to_local
from verl.utils.import_utils import import_external_libs
from verl.utils.tokenizer import normalize_token_ids
from verl.utils import hf_processor, hf_tokenizer
from verl.workers.config import DiffusionModelConfig, DiffusionRolloutConfig
from verl.workers.rollout.replica import DiffusionOutput
from verl.workers.rollout.utils import run_uvicorn
from verl.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniHttpServer, vLLMOmniReplica

logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)


@dataclass
class _OmniMultiStageModelConfig(BaseConfig):
    """Minimal model config for stage-config driven Omni rollouts.

    Unlike verl's HFModelConfig / DiffusionModelConfig, this lightweight config
    intentionally avoids HuggingFace AutoConfig / generation_config probing.
    Multi-stage Omni setups such as Alpamayo are described by the stage YAML and
    do not require the top-level model path to look like a standalone HF or
    diffusers bundle.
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
    trust_remote_code: bool = False
    use_shm: bool = False
    load_tokenizer: bool = True
    external_lib: Optional[str] = None
    enable_gradient_checkpointing: bool = True
    lora_rank: int = 0      # Do not support LoRA currently; this is just for config compatibility. Actual LoRA usage should be via lora_request in sampling params.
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
    processor: Any = None
    tokenizer: Any = None
    custom_chat_template: Optional[str] = None

    def __post_init__(self) -> None:
        import_external_libs(self.external_lib)
        if self.tokenizer_path is None:
            candidate = f"{self.path}/tokenizer"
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
            processor_path = f"{self.local_path}/processor"
            if os.path.exists(processor_path):
                self.processor = hf_processor(processor_path, trust_remote_code=self.trust_remote_code)
            else:
                self.processor = None


class vLLMOmniMultiStageHttpServer(vLLMOmniHttpServer):
    """
    Multi-stage vLLM-Omni HTTP server supporting stage configuration files and multiple sampling params.
    
    Key differences from vLLMOmniHttpServer:
    1. Reads stage_configs_path from engine_kwargs.vllm_omni
    2. Accepts sampling_params as a list (multiple stages) instead of single dict
    3. Flexible extraction of custom_output from multi-stage results
    
    Example usage in config:
        actor_rollout_ref.rollout.name=vllm_omni_multistage
        +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.stage_configs_path=/path/to/config.yaml
        +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.stage0_num_inference_steps=20
        +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.stage1_num_inference_steps=50
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stage_configs_path = None
        self.num_stages = 1
        self._stage_types: list[str] = []

    def _init_model_config(self, model_config):
        """Use a lightweight config for stage-config driven Omni models."""
        cfg_dict = dict(model_config)
        cfg_dict.pop("_target_", None)
        return _OmniMultiStageModelConfig(**cfg_dict)

    async def run_server(self, args: argparse.Namespace):
        """Override to support stage_configs_path initialization."""
        engine_args = OmniEngineArgs.from_cli_args(args)
        engine_args = asdict(engine_args)

        # Extract stage_configs_path from engine_kwargs
        vllm_omni_kwargs = self.config.engine_kwargs.get("vllm_omni", {})
        self.stage_configs_path = vllm_omni_kwargs.get("stage_configs_path", None)

        if self.stage_configs_path is not None:
            # Multi-stage mode: use stage config file
            logger.info(f"Initializing multi-stage engine with config: {self.stage_configs_path}")
            engine_args["stage_configs_path"] = self.stage_configs_path
            # Remove custom_pipeline if present (incompatible with stage_configs_path)
            engine_args.pop("enable_dummy_pipeline", None)
            engine_args.pop("custom_pipeline_args", None)
        else:
            # Single-stage mode: use custom_pipeline (same as parent)
            custom_pipeline = vllm_omni_kwargs.get("custom_pipeline", None)
            if custom_pipeline is not None:
                engine_args["enable_dummy_pipeline"] = True
                engine_args["custom_pipeline_args"] = {"pipeline_class": custom_pipeline}

        # Initialize AsyncOmni engine
        engine_client = AsyncOmni(**engine_args)
        self._stage_types = [
            get_stage_type(stage_cfg) for stage_cfg in (getattr(engine_client, "stage_configs", None) or [])
        ]
        app = build_app(args)
        await omni_init_app_state(engine_client, app.state, args)

        self.engine = engine_client
        self._server_port, self._server_task = await run_uvicorn(app, args, self._server_address)

    async def generate(
        self,
        prompt_ids: Optional[list[int]],
        sampling_params: dict[str, Any] | list[dict[str, Any]] | list[Any],
        request_id: str,
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        negative_prompt_ids: Optional[list[int]] = None,
        additional_information: Optional[dict[str, Any]] = None,
        prompt: Optional[Any] = None,
        priority: int = 0,
    ) -> DiffusionOutput:
        """
        Generate with support for multi-stage sampling parameters.

        Supports two prompt styles:
        1. Legacy verl style: token ids + optional image/video payloads.
        2. Alpamayo/offline style: a prebuilt Omni prompt dict containing
           prompt text, multi_modal_data and additional_information.
        
        Args:
            prompt_ids: Tokenized prompt for legacy token-based requests
            sampling_params: Either a single dict (single-stage) or list of dicts (multi-stage)
            request_id: Unique request identifier
            image_data: Optional image data
            video_data: Optional video data
            negative_prompt_ids: Optional negative prompt
            additional_information: Optional extra metadata merged into the prompt
            prompt: Optional prebuilt Omni prompt, e.g. the dict returned by
                alpamoya_2stage_test/common.py::build_prompt_from_messages
            priority: Request priority
            
        Returns:
            DiffusionOutput with results and custom_output from all stages
        """
        # Add lora request if needed
        lora_request = None
        if self.lora_as_adapter:
            from vllm_omni.lora.request import LoRARequest
            from verl.workers.rollout.vllm_rollout.utils import (
                VLLM_LORA_INT_ID,
                VLLM_LORA_NAME,
                VLLM_LORA_PATH,
            )

            lora_loaded = VLLM_LORA_INT_ID in await self.engine.list_loras()
            if lora_loaded:
                lora_request = LoRARequest(
                    lora_name=VLLM_LORA_NAME, lora_int_id=VLLM_LORA_INT_ID, lora_path=VLLM_LORA_PATH
                )

        custom_prompt = self._build_omni_prompt(
            prompt_ids=prompt_ids,
            prompt=prompt,
            image_data=image_data,
            video_data=video_data,
            negative_prompt_ids=negative_prompt_ids,
            additional_information=additional_information,
        )

        # Convert sampling_params to list format (support both single and multi-stage)
        if isinstance(sampling_params, (dict, SamplingParams, OmniDiffusionSamplingParams)):
            # Single-stage mode: wrap in list
            sampling_params_list = [sampling_params]
        else:
            # Multi-stage mode: already a list
            sampling_params_list = sampling_params

        # Convert each stage params object using the actual stage type when known.
        stage_sampling_params_list = [
            self._build_stage_sampling_params(
                stage_index=stage_index,
                stage_params=stage_params,
                lora_request=lora_request,
            )
            for stage_index, stage_params in enumerate(sampling_params_list)
        ]

        # Call AsyncOmni with multi-stage support
        generator = self.engine.generate(
            prompt=custom_prompt,
            request_id=request_id,
            sampling_params_list=stage_sampling_params_list,
        )

        # Get final response from async generator
        final_res = None
        async for output in generator:
            final_res = output
        assert final_res is not None

        mm_output = final_res.custom_output or {}

        diffusion_output = None
        if hasattr(final_res, "images") and final_res.images and len(final_res.images) > 0:
            diffusion_output = self._to_tensor(final_res.images[0]).float() / 255.0

        log_probs = None
        last_stage_params = sampling_params_list[-1]
        if isinstance(last_stage_params, dict) and last_stage_params.get("logprobs", False):
            all_log_probs = mm_output.get("all_log_probs")
            log_probs = all_log_probs[0] if all_log_probs is not None else None

        extra_fields = {
            "global_steps": self.global_steps,
            "structured_output": {
                "pred_xyz": mm_output.get("pred_xyz"),
                "pred_rot": mm_output.get("pred_rot"),
                "cot_token_ids": mm_output.get("cot_token_ids"),
                "stage0_context_used": mm_output.get("stage0_context_used"),
            },
            "raw_custom_output": {k: v for k, v in mm_output.items() if k != "logprobs"},
        }

        # Preserve top-level access for the most common Alpamayo outputs.
        for key in ("pred_xyz", "pred_rot", "cot_token_ids", "stage0_context_used"):
            if key in mm_output:
                extra_fields[key] = mm_output[key]

        finish_reason = "stop"
        request_output = getattr(final_res, "request_output", None)
        if request_output is not None:
            if hasattr(request_output, "finish_reason") and request_output.finish_reason is not None:
                finish_reason = request_output.finish_reason
            elif hasattr(request_output, "outputs") and request_output.outputs:
                finish_reason = request_output.outputs[0].finish_reason or "stop"

        if finish_reason == "abort":
            stop_reason = "aborted"
        elif finish_reason in ("stop", "length"):
            stop_reason = "completed"
        else:
            stop_reason = finish_reason

        num_preempted = None
        if final_res.request_output is not None and hasattr(final_res.request_output, "num_preempted"):
            num_preempted = final_res.request_output.num_preempted

        return DiffusionOutput(
            diffusion_output=diffusion_output,
            log_probs=log_probs,
            stop_reason=stop_reason,
            num_preempted=num_preempted,
            extra_fields=extra_fields,
        )

    def _build_omni_prompt(
        self,
        *,
        prompt_ids: Optional[list[int]],
        prompt: Optional[Any],
        image_data: Optional[list[Any]],
        video_data: Optional[list[Any]],
        negative_prompt_ids: Optional[list[int]],
        additional_information: Optional[dict[str, Any]],
    ) -> OmniCustomPrompt:
        if isinstance(prompt, dict):
            custom_prompt: OmniCustomPrompt = dict(prompt)
        elif isinstance(prompt, str):
            custom_prompt = {"prompt": prompt}
        else:
            if prompt_ids is None:
                raise ValueError("Either prompt_ids or prompt must be provided.")
            custom_prompt = {"prompt_ids": normalize_token_ids(prompt_ids)}

        if negative_prompt_ids is not None and "negative_prompt_ids" not in custom_prompt:
            custom_prompt["negative_prompt_ids"] = negative_prompt_ids

        multi_modal_data = dict(custom_prompt.get("multi_modal_data") or {})
        if image_data is not None and "image" not in multi_modal_data:
            multi_modal_data["image"] = image_data
        if video_data is not None and "video" not in multi_modal_data:
            multi_modal_data["video"] = video_data
        if multi_modal_data:
            custom_prompt["multi_modal_data"] = multi_modal_data

        if additional_information:
            merged_info = dict(custom_prompt.get("additional_information") or {})
            merged_info.update(additional_information)
            custom_prompt["additional_information"] = merged_info

        return custom_prompt

    def _build_stage_sampling_params(
        self,
        *,
        stage_index: int,
        stage_params: Any,
        lora_request: Any,
    ) -> Any:
        if isinstance(stage_params, OmniDiffusionSamplingParams):
            if lora_request is not None and getattr(stage_params, "lora_request", None) is None:
                stage_params.lora_request = lora_request
            return stage_params

        if isinstance(stage_params, SamplingParams):
            if lora_request is not None and getattr(stage_params, "lora_request", None) is None:
                stage_params.lora_request = lora_request
            return stage_params

        if not isinstance(stage_params, dict):
            raise TypeError(f"Unsupported stage sampling params type: {type(stage_params).__name__}")

        stage_type = self._stage_types[stage_index] if stage_index < len(self._stage_types) else "diffusion"
        if stage_type == "diffusion":
            sampling_kwargs: dict[str, Any] = {}
            extra_args: dict[str, Any] = {}
            for k, v in stage_params.items():
                if hasattr(OmniDiffusionSamplingParams, k):
                    sampling_kwargs[k] = v
                else:
                    extra_args[k] = v
            sampling_kwargs["extra_args"] = extra_args
            if lora_request is not None:
                sampling_kwargs["lora_request"] = lora_request
            return OmniDiffusionSamplingParams(**sampling_kwargs)

        sampling_kwargs = dict(stage_params)
        if lora_request is not None and sampling_kwargs.get("lora_request") is None:
            sampling_kwargs["lora_request"] = lora_request
        return SamplingParams(**sampling_kwargs)


class vLLMOmniMultiStageReplica(vLLMOmniReplica):
    """Replica for multi-stage vLLM-Omni server."""

    def __init__(
        self,
        replica_rank: int,
        config: DiffusionRolloutConfig,
        model_config: DiffusionModelConfig,
        gpus_per_node: int = 8,
        is_reward_model: bool = False,
    ):
        super().__init__(replica_rank, config, model_config, gpus_per_node, is_reward_model)
        self.server_class = ray.remote(vLLMOmniMultiStageHttpServer)

    def _get_server_name_prefix(self) -> str:
        return "vllm_omni_multistage_"
