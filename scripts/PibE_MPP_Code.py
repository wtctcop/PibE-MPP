import os
import subprocess
import gc,subprocess
os.environ["HF_ALLOW_CODE_EVAL"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
Multi_task = [
'humaneval_plus',
'mbpp_plus',
'bigbench_code_line_description_multiple_choice',
]

Model_path = [
"Qwen/Qwen2.5-Coder-3B"
]

Model_name = [
'Qwen2.5_Coder'
    ]

for mp,ma in zip(Model_path,Model_name):
    print(mp,ma)
    for k in range(len(Multi_task)):
        i = Multi_task[k]
        print(i)
        command = [
                    "lm_eval", 
                    "--model", "hf", 
                    "--model_args", "pretrained=%s"%mp, 
                    "--tasks", "%s"%i,
                    "--evaluation_name","%s"%i,
                    "--device", "cuda:0", 
                    "--batch_size", "1",
                    "--confirm_run_unsafe_code",
                    "--output_path", "./path/to/.../%s/%s.json"%(ma,i)
                ]
        subprocess.run(command, check=True)
        gc.collect()


