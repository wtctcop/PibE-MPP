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
+ save_dir = "/path/to/..." 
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

Run `candidate_combo_axisvar_selection.ipynb` to obtain the PibE masking target indices (attention head indices).

### Step 3: Apply the PibE masking targets (attention head indices) during inference/generation

#### 3.1 Comment out the “feature extraction patch”
Comment out the entire patch added in Step 1 that saves `all_vectors/mean_vector` and calls `exit()`, so that `lm-eval` runs with the normal inference/generation logic (no feature dumping).

#### 3.2 Fix generation length: use `max_new_tokens` in `_model_generate` (`huggingface.py`)
To avoid length mismatch issues between `max_new_tokens` and `max_length` (when `context` is included), modify the generation call as follows:
```diff
 return self.model.generate(
     input_ids=context,
-    max_length=max_length,
+    max_new_tokens=max_length - context.shape[1],
     stopping_criteria=stopping_criteria,
     pad_token_id=self.tokenizer.pad_token_id,
     use_cache=True,
     **generation_kwargs,
 )
```


#### 3.3 Load PibE masking head indices in `LlamaAttention` / `Qwen2Attention`

In `modeling_llama.py` (`LlamaAttention.__init__`) and `modeling_qwen2.py` (`Qwen2Attention.__init__`), after initializing `self.config` / `self.layer_idx`, add:
```diff
+ self.mask_heads = None
+ if self.evaluation_name is not None:
+     config_path = "/path/to/.../mask_config_all.json" 
+     if os.path.exists(config_path):
+         with open(config_path, "r") as f:
+             mask_config = json.load(f)
+             if self.evaluation_name in mask_config:
+                self.mask_heads = mask_config[self.evaluation_name]
```

#### 3.4 Apply attention-head masking at the last layer (`layer_idx`)

Insert the masking logic in `forward()` right after the following lines:

- `attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)`
- `attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)`

Then append the patch below (mask at the last layer; `NUM_LAYERS` is the total number of layers of the model):
```diff
+ if self.layer_idx == NUM_LAYERS - 1:
+    if self.mask_heads is not None:
+       for head_idx in self.mask_heads:
+            attn_weights[:, head_idx, :, :] = 0
+    else:
+        attn_weights[:, :, :, :] = 0
```

#### 3.5 Run the final PibE-MPP scripts

Run the final scripts:

- `PibE_MPP_General.py`
- `PibE_MPP_Math.py`
- `PibE_MPP_Code.py`

**Note:** 

Baseline (no-masking) performance can also be obtained by running the same three final scripts.  
However, you must comment out/disable the code patches added in **3.3** and **3.4** (i.e., do not load `mask_config_all.json` and do not apply masking to `attn_weights`).

The random-masking experiment can be performed by running `PibE_MPP_General.py`. In this setting, replace `mask_config_all.json` used in **3.3** with `random_mask_config_all.json`. This file contains masking head indices randomly generated based on the number of attention heads in the model’s last layer.  
If needed, we can provide additional details such as the random seed and other experimental settings.




