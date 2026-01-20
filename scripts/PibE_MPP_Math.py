import os
import subprocess
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
Multi_task = [
'arabic_leaderboard_arabic_mmlu_elementary_mathematics',
'arabic_leaderboard_arabic_mmlu_elementary_mathematics_light',
'arabic_leaderboard_arabic_mmlu_high_school_mathematics',
'arabic_leaderboard_arabic_mmlu_high_school_mathematics_light',
'arabicmmlu_math_primary_school',
'bigbench_elementary_math_qa_multiple_choice',
'bigbench_identify_math_theorems_multiple_choice',
'bigbench_mathematical_induction_multiple_choice',
'ceval-valid_advanced_mathematics',
'ceval-valid_discrete_mathematics',
]

Model_path = [
"Qwen/Qwen2.5-Math-1.5B"
]

Model_name = [
'Qwen2.5_Math'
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


