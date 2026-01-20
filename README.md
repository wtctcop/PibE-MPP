# PibE-MPP

- **Note:** This repository currently prioritizes achieving the research objectives and reproducing the experimental pipeline. Some steps may involve directly modifying third-party libraries (e.g., `lm_eval`) (i.e., intrusive changes). Such changes may be lost after updating or reinstalling dependencies and may need to be reapplied.

- **Workflow:** The codebase follows a step-by-step workflow and is organized into two parts: **Preparation** and **Execution**.

## Preparation

### Step 1: Enable attention extraction in lm-eval
To ensure the model returns attention matrices (`attentions`) during inference/evaluation, an intrusive modification to `lm_eval` is required.

- File: `lm_eval/models/huggingface.py`
- Location: `_create_model`, where the model is loaded via `self._model = self.AUTO_MODEL_CLASS.from_pretrained(...)`
- Change: Insert `output_attentions=True` into the `from_pretrained(...)` argument list

Example (diff):

```diff
self._model = self.AUTO_MODEL_CLASS.from_pretrained(
    pretrained,
    revision=revision,
    torch_dtype=get_dtype(dtype),
    trust_remote_code=trust_remote_code,
+   output_attentions=True,
    evaluation_name=self.evaluation_name,
    gguf_file=gguf_file,
    quantization_config=quantization_config,
    **model_kwargs,
)

