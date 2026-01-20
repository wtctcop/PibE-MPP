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
``` 

### Step 2: Multi-task fusion features & fast multi-task masking (`evaluation_name`)
An additional task identifier `evaluation_name` is required when running evaluation (kept consistent with the task name).

Command change (diff to mark the newly added argument):
```diff
 command = [
     "lm_eval",
     "--model", "hf",
     "--model_args", "pretrained=/path/to/%s" % m,
     "--tasks", "%s" % i,
+    "--evaluation_name", "%s" % i,
     "--device", "cuda:0",
     "--batch_size", "1",
     "--output_path", "./%s/%s.json" % (cal, i),
 ]
``` 

**Requirement:** evaluation_name must be correctly received in the following locations (for subsequent multi-task fusion and fast masking logic): - File: lm_eval/models/huggingface.py - Locations: _create_model, _loglikelihood_tokens, _model_generate - File: modeling_llama.py - Location: LlamaAttention - File: modeling_qwen2.py - Location: Qwen2Attention

### Step 3: Return and collect attentions in `lm_eval/models/huggingface.py`

This step enables attentions to be returned/collected in both **inference** and **generation** paths by modifying `lm_eval/models/huggingface.py`.

#### 3.1 Inference path: return `(logits, attentions)` in `_model_call` (under `torch.no_grad()`)
```diff
 with torch.no_grad():
     if attn_mask is not None or labels is not None:
         assert attn_mask is not None and labels is not None
         assert self.AUTO_MODEL_CLASS == transformers.AutoModelForSeq2SeqLM
         return self.model(
             input_ids=inps, attention_mask=attn_mask, labels=labels
         ).logits
     else:
         assert self.AUTO_MODEL_CLASS in (
             transformers.AutoModelForCausalLM,
             transformers.AutoModelForVision2Seq,
         )
-        return self.model(inps).logits
+        # NEW: return both logits and attentions (single forward pass)
+        out = self.model(inps)
+        return out.logits, out.attentions
```

#### 3.2 **`_loglikelihood_tokens`**: unpack **(logits, attentions)** from **`_model_call`**


```diff
- multi_logits = F.log_softmax(
-     self._model_call(batched_inps, **call_kwargs),
-     dim=-1,
-     dtype=self.softmax_dtype,
- )
+ # NEW: unpack (logits, attentions)
+ llogits, aattentions = self._model_call(batched_inps, **call_kwargs)
+ multi_logits = F.log_softmax(
+     llogits,
+     dim=-1,
+     dtype=self.softmax_dtype,
+ )
```

#### 3.3 **`_model_generate`**: collect **attentions** before returning
```diff
+ # NEW: collect attentions during generation
+ aattentions = self.model(
+     input_ids=context,
+     max_length=max_length,
+     stopping_criteria=stopping_criteria,
+     pad_token_id=self.tokenizer.pad_token_id,
+     use_cache=True,
+     **generation_kwargs,
+ ).attentions
```

## Execution

### Step 1: Multi-task Fusion Feature Extraction

This step appends a code patch in `lm_eval/models/huggingface.py` after `aattentions` is obtained, in order to extract the final-layer attention features and save them as `.pt` files. After saving, the process is terminated via `exit()`.

Apply the same patch at both locations (right after `aattentions` is available):
- `_loglikelihood_tokens`: after `llogits, aattentions = self._model_call(batched_inps, **call_kwargs)`
- `_model_generate`: after `aattentions = self.model(...).attentions`

```diff
+ final_layers_aattentions = aattentions[-1]
+ mean_vector = final_layers_aattentions[:, :, -1, :].mean(dim=1).squeeze(0)
+ all_vectors = final_layers_aattentions[:, :, -1, :].squeeze(0)
+ print(all_vectors.shape, mean_vector.shape)
+ save_dir = "/path/to/save_dir"  # anonymized path
+ torch.save(all_vectors, f"{save_dir}/all_vectors_%s.pt" % self.evaluation_name)
+ torch.save(mean_vector, f"{save_dir}/mean_vector_%s.pt" % self.evaluation_name)
+ exit()
```
Then run the feature extraction scripts:
- `scripts/Fusion_Feature_Extraction_General.py`
- `scripts/Fusion_Feature_Extraction_Math.py`
- `scripts/Fusion_Feature_Extraction_Code.py`

Notes:
- These scripts support multiple model variants, including general LLMs and domain-specific models (e.g., **Math** / **Coder**).
- Open the corresponding script in **VSCode** and click **Run** (top-right) to execute.

### Step 2: Generate candidate combinations and select a combination based on axis-variance minimization

Run `candidate_combo_axisvar_selection.ipynb` to obtain the adaptive masking target indices (attention head indices).


