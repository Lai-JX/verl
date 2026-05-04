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
import logging
import os
from typing import Any
from uuid import uuid4

import numpy as np
import torch
from PIL import Image
from vllm import SamplingParams
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.stage_input_processors.alpamayo1_5 import (
    build_alpamayo_stage0_prompt_text,
    build_alpamayo_stage0_tokenizer,
)

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.experimental.agent_loop.diffusion_agent_loop import DiffusionAgentLoopOutput
from verl.utils.chat_template import apply_chat_template
from verl.utils.profiler import simple_timer
from verl.utils.tokenizer import normalize_token_ids
from verl.workers.rollout.replica import TokenOutput

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@register("single_turn_agent")
class SingleTurnAgentLoop(AgentLoopBase):
    """Naive agent loop that only do single turn chat completion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        messages = list(kwargs["raw_prompt"])

        # 1. extract images and videos from messages
        multi_modal_data = await self.process_vision_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")

        # 2. apply chat template and tokenize
        prompt_ids = await self.apply_chat_template(
            messages,
            images=images,
            videos=videos,
        )

        # 3. generate sequences
        metrics = {}
        with simple_timer("generate_sequences", metrics):
            output: TokenOutput = await self.server_manager.generate(
                request_id=uuid4().hex,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=images,
                video_data=videos,
            )
        if metrics.get("num_preempted") is None:
            metrics["num_preempted"] = output.num_preempted if output.num_preempted is not None else -1
        response_mask = [1] * len(output.token_ids)

        output: AgentLoopOutput = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=output.token_ids[: self.response_length],
            response_mask=response_mask[: self.response_length],
            response_logprobs=output.log_probs[: self.response_length] if output.log_probs else None,
            routed_experts=(
                output.routed_experts[: len(prompt_ids) + self.response_length]
                if output.routed_experts is not None
                else None
            ),
            multi_modal_data=multi_modal_data,
            num_turns=2,
            metrics=metrics,
            extra_fields=output.extra_fields,
        )

        # keeping the schema consistent with tool_agent_loop
        output.extra_fields.update({"turn_scores": [], "tool_rewards": []})

        return output


@register("diffusion_single_turn_agent")
class DiffusionSingleTurnAgentLoop(AgentLoopBase):
    """Agent loop for diffusion model serving."""

    # Keys from non_tensor_batch that are pipeline/dataset metadata and must
    # NOT be forwarded to server_manager.generate() (which passes **kwargs
    # down to the vllm-omni server that has a fixed signature).
    _KEYS_EXCLUDED_FROM_GENERATE = frozenset(
        {
            "raw_prompt",
            "raw_negative_prompt",
            "data_source",
            "reward_model",
            "index",
        }
    )

    async def apply_chat_template(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        images: list[Image.Image] | None = None,
        videos: list[tuple[torch.Tensor, dict]] | None = None,
        remove_system_prompt: bool = False,
    ) -> list[int]:
        """Tokenize on the asyncio thread for fast tokenizers when no processor is used.

        Rust-backed fast tokenizers are not reliably safe across ``run_in_executor`` thread
        boundaries with recent transformers (``RuntimeError: Already borrowed``). The diffusion
        path is tokenizer-only for Qwen-Image-style models; keep tokenization on the event-loop
        thread in that case.
        """
        if self.processor is not None:
            return await super().apply_chat_template(
                messages,
                tools=tools,
                images=images,
                videos=videos,
                remove_system_prompt=remove_system_prompt,
            )
        if getattr(self.tokenizer, "is_fast", False):
            tokenized_prompt = apply_chat_template(
                self.tokenizer,
                messages,
                tools=tools,
                add_generation_prompt=True,
                tokenize=True,
                **self.apply_chat_template_kwargs,
            )
            prompt_ids = normalize_token_ids(tokenized_prompt)
            if remove_system_prompt:
                prompt_ids = prompt_ids[len(self.system_prompt) :]
            return prompt_ids
        return await super().apply_chat_template(
            messages,
            tools=tools,
            images=images,
            videos=videos,
            remove_system_prompt=remove_system_prompt,
        )

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> DiffusionAgentLoopOutput:
        raw_prompt = kwargs.pop("raw_prompt")
        raw_negative_prompt = kwargs.pop("raw_negative_prompt", None)
        for key in self._KEYS_EXCLUDED_FROM_GENERATE:
            kwargs.pop(key, None)

        # 1. extract images and videos from messages
        multi_modal_data = await self.process_vision_info(raw_prompt)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")

        # 2. apply chat template and tokenize
        prompt_ids = await self.apply_chat_template(raw_prompt, images=images, videos=videos)

        if raw_negative_prompt is not None:
            negative_prompt_ids = await self.apply_chat_template(raw_negative_prompt, images=images, videos=videos)
        else:
            negative_prompt_ids = None

        # 3. generate sequences
        metrics = {}
        with simple_timer("generate_sequences", metrics):
            output = await self.server_manager.generate(
                request_id=uuid4().hex,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=images,
                video_data=videos,
                negative_prompt_ids=negative_prompt_ids,
                **kwargs,
            )
        if metrics.get("num_preempted") is None:
            metrics["num_preempted"] = output.num_preempted if output.num_preempted is not None else -1

        output = DiffusionAgentLoopOutput(
            prompt_ids=prompt_ids,
            response_diffusion_output=output.diffusion_output,
            response_logprobs=output.log_probs,
            multi_modal_data=multi_modal_data,
            num_turns=2,
            metrics=metrics,
            extra_fields=output.extra_fields,
        )
        return output


@register("alpamayo_single_turn_agent")
class AlpamayoSingleTurnAgentLoop(AgentLoopBase):
    """Single-turn agent loop for Alpamayo two-stage vLLM-Omni rollout.

    This loop follows the same request construction pattern as
    ``tests/.../alpamoya_2stage_test.py``:
    1. Build stage-0 prompt text with Alpamayo tokenizer.
    2. Package images + additional_information into a structured Omni prompt.
    3. Call the multi-stage vLLM-Omni server with ``sampling_params_list``.
    4. Interpret ``custom_output`` trajectory tensors from the final result.
    """

    _KEYS_EXCLUDED_FROM_GENERATE = DiffusionSingleTurnAgentLoop._KEYS_EXCLUDED_FROM_GENERATE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._alpamayo_tokenizer = None

    def _resolve_model_path(self) -> str:
        if self.config.get("actor_rollout_ref") is not None:
            return str(self.config.actor_rollout_ref.model.path)
        return str(self.config.model.path)

    def _get_alpamayo_tokenizer(self):
        if self._alpamayo_tokenizer is None:
            self._alpamayo_tokenizer = build_alpamayo_stage0_tokenizer(self._resolve_model_path())
        return self._alpamayo_tokenizer

    @staticmethod
    def _tensor_to_pil(frame: torch.Tensor) -> Image.Image:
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

    def _extract_images(self, kwargs: dict[str, Any], messages: list[dict[str, Any]]) -> list[Image.Image]:
        multi_modal_data = kwargs.get("multi_modal_data")
        if isinstance(multi_modal_data, dict) and multi_modal_data.get("image") is not None:
            images = multi_modal_data["image"]
            return list(images) if isinstance(images, (list, tuple)) else [images]

        image_data = kwargs.get("image_data")
        if image_data is not None:
            return list(image_data)

        images = kwargs.get("images")
        if images is not None:
            return list(images)

        frames = kwargs.get("frames")
        if isinstance(frames, torch.Tensor):
            if frames.ndim == 5:
                frames = frames.flatten(0, 1)
            return [self._tensor_to_pil(frame) for frame in frames]

        image_frames = kwargs.get("image_frames")
        if isinstance(image_frames, torch.Tensor):
            if image_frames.ndim == 5:
                image_frames = image_frames.flatten(0, 1)
            return [self._tensor_to_pil(frame) for frame in image_frames]

        raise ValueError(
            "AlpamayoSingleTurnAgentLoop requires image inputs. "
            "Provide one of: multi_modal_data['image'], image_data, images, frames, or image_frames."
        )

    def _build_additional_information(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        if isinstance(kwargs.get("additional_information"), dict):
            info = dict(kwargs["additional_information"])
        else:
            info = {}

        for key in ("ego_history_xyz", "ego_history_rot", "initial_noise_x0"):
            value = kwargs.get(key)
            if value is not None and key not in info:
                info[key] = value.detach().cpu() if isinstance(value, torch.Tensor) else value

        info.setdefault("alpamayo_model_path", self._resolve_model_path())
        return info

    def _build_prompt(
        self,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        additional_information: dict[str, Any],
    ) -> tuple[dict[str, Any], list[int]]:
        tokenizer = self._get_alpamayo_tokenizer()
        prompt_text = build_alpamayo_stage0_prompt_text(
            self._resolve_model_path(),
            messages,
            tokenizer=tokenizer,
        )
        prompt = {
            "prompt": prompt_text,
            "multi_modal_data": {"image": images},
            "additional_information": additional_information,
        }
        prompt_ids = normalize_token_ids(tokenizer.encode(prompt_text, add_special_tokens=False))
        return prompt, prompt_ids

    def _extract_prompt_ids_from_prompt(self, prompt: dict[str, Any]) -> list[int]:
        prompt_ids = prompt.get("prompt_token_ids")
        if prompt_ids is not None:
            return normalize_token_ids(prompt_ids)

        prompt_text = prompt.get("prompt")
        if not isinstance(prompt_text, str):
            raise ValueError(
                "Alpamayo structured prompt must contain either `prompt_token_ids` "
                "or string field `prompt`."
            )
        tokenizer = self._get_alpamayo_tokenizer()
        return normalize_token_ids(tokenizer.encode(prompt_text, add_special_tokens=False))

    def _normalize_structured_prompt(
        self,
        raw_prompt: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> tuple[dict[str, Any], list[int], dict[str, Any]]:
        prompt = dict(raw_prompt)

        additional_information = self._build_additional_information(kwargs)
        prompt_info = prompt.get("additional_information")
        if isinstance(prompt_info, dict):
            merged_info = dict(prompt_info)
            merged_info.update(
                {key: value for key, value in additional_information.items() if key not in merged_info}
            )
            additional_information = merged_info
        prompt["additional_information"] = additional_information

        multi_modal_data = dict(prompt.get("multi_modal_data") or {})
        if multi_modal_data.get("image") is None:
            images = self._extract_images(kwargs, [])
            multi_modal_data["image"] = images
        prompt["multi_modal_data"] = multi_modal_data

        prompt_ids = self._extract_prompt_ids_from_prompt(prompt)
        output_multi_modal_data = {"images": list(multi_modal_data.get("image") or [])}
        return prompt, prompt_ids, output_multi_modal_data

    def _build_sampling_params_list(
        self,
        sampling_params: dict[str, Any] | list[dict[str, Any]],
    ) -> list[SamplingParams | OmniDiffusionSamplingParams]:
        if isinstance(sampling_params, list):
            return list(sampling_params)

        tokenizer = self._get_alpamayo_tokenizer()
        future_start_token_id = int(tokenizer.traj_token_ids["future_start"])
        pad_token_id = int(tokenizer.pad_token_id)

        stage0_seed = sampling_params.get("stage0_seed", sampling_params.get("seed", 42))
        stage0_params = SamplingParams(
            temperature=sampling_params.get("stage0_temperature", sampling_params.get("temperature", 0.6)),
            top_p=sampling_params.get("stage0_top_p", sampling_params.get("top_p", 0.98)),
            top_k=sampling_params.get("stage0_top_k", sampling_params.get("top_k", 40)),
            max_tokens=sampling_params.get("stage0_max_tokens", sampling_params.get("max_tokens", 256)),
            stop_token_ids=sampling_params.get("stage0_stop_token_ids", [pad_token_id]),
            detokenize=sampling_params.get("stage0_detokenize", False),
            seed=stage0_seed,
            n=int(sampling_params.get("stage0_n", 1)),
            extra_args={
                "alpamayo_stop_after_token_id": sampling_params.get(
                    "alpamayo_stop_after_token_id",
                    future_start_token_id,
                ),
                "alpamayo_forced_stop_token_id": sampling_params.get(
                    "alpamayo_forced_stop_token_id",
                    pad_token_id,
                ),
                **dict(sampling_params.get("stage0_extra_args", {})),
            },
        )

        stage1_params = OmniDiffusionSamplingParams(
            seed=sampling_params.get("stage1_seed", sampling_params.get("seed", 42)),
            num_outputs_per_prompt=int(sampling_params.get("num_outputs_per_prompt", 1)),
            num_inference_steps=sampling_params.get("num_inference_steps", 10),
            guidance_scale=float(sampling_params.get("guidance_scale", 7.5)),
        )
        return [stage0_params, stage1_params]

    @staticmethod
    def _to_float_array(value: Any) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().float().numpy()

        if isinstance(value, np.ndarray):
            if value.dtype != object:
                return value.astype(np.float32, copy=False)

            if value.shape == ():
                return AlpamayoSingleTurnAgentLoop._to_float_array(value.item())

            if value.size == 1:
                return AlpamayoSingleTurnAgentLoop._to_float_array(value.reshape(-1)[0])

            try:
                return value.astype(np.float32)
            except (TypeError, ValueError):
                return np.asarray(value.tolist(), dtype=np.float32)

        return np.asarray(value, dtype=np.float32)

    @staticmethod
    def _extract_pred_xy(pred_xyz: torch.Tensor) -> np.ndarray:
        pred_xyz_np = AlpamayoSingleTurnAgentLoop._to_float_array(pred_xyz)
        if pred_xyz_np.ndim == 5:
            return pred_xyz_np[0, 0, :, :, :2].transpose(0, 2, 1).astype(np.float32, copy=False)
        if pred_xyz_np.ndim == 4:
            return pred_xyz_np[0, :, :, :2].transpose(0, 2, 1).astype(np.float32, copy=False)
        if pred_xyz_np.ndim == 3:
            return pred_xyz_np[:, :, :2].transpose(0, 2, 1).astype(np.float32, copy=False)
        raise ValueError(f"unexpected pred_xyz shape: {pred_xyz_np.shape}")

    @staticmethod
    def _extract_gt_xy(gt_future_xyz: Any) -> np.ndarray:
        gt_future_xyz = AlpamayoSingleTurnAgentLoop._to_float_array(gt_future_xyz)

        if gt_future_xyz.ndim == 4:
            return gt_future_xyz[0, 0, :, :2].T.astype(np.float32, copy=False)
        if gt_future_xyz.ndim == 3:
            return gt_future_xyz[0, :, :2].T.astype(np.float32, copy=False)
        if gt_future_xyz.ndim == 2:
            return gt_future_xyz[:, :2].T.astype(np.float32, copy=False)
        raise ValueError(f"unexpected ego_future_xyz shape: {gt_future_xyz.shape}")

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> DiffusionAgentLoopOutput:
        raw_prompt = kwargs.pop("raw_prompt")
        for key in self._KEYS_EXCLUDED_FROM_GENERATE:
            kwargs.pop(key, None)

        if isinstance(raw_prompt, dict):
            prompt, prompt_ids, multi_modal_data = self._normalize_structured_prompt(raw_prompt, kwargs)
        else:
            raw_messages = list(raw_prompt)
            try:
                images = self._extract_images(kwargs, raw_messages)
            except ValueError:
                multi_modal_data = await self.process_vision_info(raw_messages)
                images = multi_modal_data.get("images")
                if images is None:
                    raise
            else:
                multi_modal_data = {"images": images}

            additional_information = self._build_additional_information(kwargs)
            prompt, prompt_ids = self._build_prompt(raw_messages, images, additional_information)

        sampling_params_list = self._build_sampling_params_list(sampling_params)

        metrics = {}
        with simple_timer("generate_sequences", metrics):
            output = await self.server_manager.generate(
                request_id=uuid4().hex,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params_list,
                prompt=prompt,
            )

        if metrics.get("num_preempted") is None:
            metrics["num_preempted"] = output.num_preempted if output.num_preempted is not None else -1

        extra_fields = dict(output.extra_fields or {})
        pred_xyz = extra_fields.get("pred_xyz")
        if pred_xyz is None:
            structured_output = extra_fields.get("structured_output") or {}
            pred_xyz = structured_output.get("pred_xyz")
            for key in ("pred_rot", "cot_token_ids", "stage0_context_used"):
                extra_fields.setdefault(key, structured_output.get(key))
        if pred_xyz is None:
            raise RuntimeError("Alpamayo output is missing pred_xyz in extra_fields.")

        cot_token_ids = extra_fields.get("cot_token_ids")
        if isinstance(cot_token_ids, torch.Tensor):
            extra_fields["cot_text"] = self._get_alpamayo_tokenizer().decode(
                cot_token_ids[0, 0].detach().cpu().tolist(),
                skip_special_tokens=False,
            )

        gt_future_xyz = kwargs.get("ego_future_xyz")
        if gt_future_xyz is not None:
            gt_xy = self._extract_gt_xy(gt_future_xyz)
            pred_xy = self._extract_pred_xy(pred_xyz)
            ade = np.linalg.norm(pred_xy - gt_xy[None, ...], axis=1).mean(-1)
            extra_fields["minADE_m"] = float(ade.min())

        return DiffusionAgentLoopOutput(
            prompt_ids=prompt_ids,
            response_diffusion_output=pred_xyz,
            response_logprobs=output.log_probs,
            multi_modal_data=multi_modal_data,
            num_turns=2,
            metrics=metrics,
            extra_fields=extra_fields,
        )
