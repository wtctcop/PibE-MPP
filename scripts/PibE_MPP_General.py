import os
import subprocess
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
Multi_task = [
'agieval_gaokao_history',
'agieval_gaokao_physics',
'agieval_gaokao_chemistry',
'agieval_gaokao_mathqa',
'turkishmmlu_history',
'xwinograd_zh',
'xnli_bg',
'xwinograd_en',
'arabic_leaderboard_arabic_mmlu_formal_logic',
'arabic_leaderboard_arabic_mmlu_high_school_psychology_light',
'arabic_leaderboard_arabic_mmlu_high_school_us_history'
]

Model_path = [
    "Qwen/Qwen2.5-1.5B",
    "meta-llama/Llama-3.2-1B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "meta-llama/Llama-3.2-3B",
]

Model_name = [
    'Qwen2.5_1.5B',
    'Llama3.2_1B',
    'DeepSeekR1DistillQwen1.5B',
    'Llama3.2_3B'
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
                    "--output_path", "./path/to/.../%s/%s.json"%(ma,i)
                ]
        subprocess.run(command, check=True)


