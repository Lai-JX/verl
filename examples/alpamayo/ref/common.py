from __future__ import annotations

from typing import Any

import torch
from PIL import Image

CAMERA_DISPLAY_NAMES = {
    0: "Front left camera",
    1: "Front camera",
    2: "Front right camera",
    3: "Rear left camera",
    4: "Rear camera",
    5: "Rear right camera",
    6: "Front telephoto camera",
}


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


def build_prompt_messages(
    camera_indices: torch.Tensor,
    num_frames_per_camera: int,
) -> list[dict[str, Any]]:
    num_traj_token = 48
    hist_traj_placeholder = (
        f"<|traj_history_start|>{'<|traj_history|>' * num_traj_token}<|traj_history_end|>"
    )
    user_text = (
        f"{hist_traj_placeholder}"
        "output the chain-of-thought reasoning of the driving process, "
        "then output the future trajectory."
    )

    content: list[dict[str, Any]] = []
    for cam_id_tensor in camera_indices:
        cam_id = int(cam_id_tensor.item())
        cam_name = CAMERA_DISPLAY_NAMES.get(cam_id, f"Camera {cam_id}")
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


def build_additional_information(
    data: dict[str, Any],
    *,
    initial_noise_x0: torch.Tensor | None = None,
    model_path: str = "/share/models/Alpamayo-1.5-10B",
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "ego_history_xyz": data["ego_history_xyz"].cpu(),
        "ego_history_rot": data["ego_history_rot"].cpu(),
        "alpamayo_model_path": model_path,
    }
    if initial_noise_x0 is not None:
        info["initial_noise_x0"] = initial_noise_x0.detach().cpu().to(torch.float32).contiguous()
    return info


def build_prompt_from_messages(
    messages: list[dict[str, Any]],
    *,
    data: dict[str, Any],
    frames: torch.Tensor,
    tokenizer: Any,
    build_stage0_prompt_text: Any,
    model_path: str = "/share/models/Alpamayo-1.5-10B",
    initial_noise_x0: torch.Tensor | None = None,
) -> tuple[dict[str, Any], str]:
    prompt_text = build_stage0_prompt_text(
        model_path,
        messages,
        tokenizer=tokenizer,
    )
    prompt = {
        "prompt": prompt_text,
        "multi_modal_data": {
            "image": [tensor_to_pil(frame) for frame in frames],
        },
        "additional_information": build_additional_information(
            data,
            initial_noise_x0=initial_noise_x0,
            model_path=model_path,
        ),
    }
    return prompt, prompt_text
