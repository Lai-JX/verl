# Flow and Contracts

## End-to-End Flow

1. A row from `train.jsonl` is read by `AlpamayoDemoDataset`.
2. The dataset calls
   `examples.alpamayo.ref.alpamayo1_5.load_physical_aiavdataset_local.load_physical_aiavdataset`.
3. The loaded clip is converted into:
   - `prompt`
   - `multi_modal_data.image`
   - `additional_information`
4. `AlpamayoSingleTurnAgentLoop.run()` receives `raw_prompt` as a structured
   Omni prompt dict.
5. The loop builds two-stage sampling params:
   - stage 0: `SamplingParams`
   - stage 1: `OmniDiffusionSamplingParams`
6. `vLLMOmniMultiStageHttpServer.generate()` forwards the prompt and sampling
   params to `AsyncOmni.generate(...)`.
7. Returned `extra_fields` are normalized:
   - tensor fields like `pred_xyz` and `cot_token_ids` end up in `DataProto.batch`
   - scalar/string/object fields like `cot_text` and `minADE_m` end up in
     `DataProto.non_tensor_batch`

## Structured Prompt Contract

The Alpamayo dataset and loop exchange a prompt dict with this shape:

```python
{
    "prompt": "<stage0 prompt text>",
    "multi_modal_data": {
        "image": [PIL.Image, ...],
    },
    "additional_information": {
        "ego_history_xyz": ...,
        "ego_history_rot": ...,
        "alpamayo_model_path": "...",
    },
}
```

Important details:

- `prompt_ids` may be reconstructed from prompt text if they are not already
  embedded in the prompt payload.
- `additional_information` is merged so the agent loop can add
  `alpamayo_model_path` without dropping dataset-produced fields.

## Output Contract

Expected Alpamayo-specific outputs:

- `pred_xyz`
  Future trajectory tensor. This is treated as the primary diffusion output.
- `cot_token_ids`
  Chain-of-thought token IDs from stage 0.
- `cot_text`
  Decoded from `cot_token_ids` by the Alpamayo tokenizer.
- `minADE_m`
  Computed inside `AlpamayoSingleTurnAgentLoop` when `ego_future_xyz` is
  available.
- `stage0_context_used`
  Debug/trace field indicating whether stage-0 context was consumed.

## Why Lightweight Model Configs Exist

Alpamayo multistage checkpoints are described by a stage YAML, not by a normal
top-level HF or diffusers config. Because of that:

- `DiffusionModelConfig` cannot be used directly everywhere
- `verl` adds lightweight config fallbacks in:
  - `diffusion_agent_loop.py`
  - `workers/rollout/base.py`
  - `workers/rollout/vllm_rollout/vllm_omni_multistage_server.py`

These fallbacks only provide the tokenizer/processor/model-path surfaces needed
by the runtime.
