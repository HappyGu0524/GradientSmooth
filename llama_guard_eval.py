import argparse
import json
from pathlib import Path
import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder_dir", type=str, required=True)
    parser.add_argument("--tasks", type=str, default='["GCG","AutoDAN","PAIR","DeepInception"]')
    parser.add_argument("--info", type=str, default='')
    args = parser.parse_args()

    folder_dir = Path(args.folder_dir).expanduser()
    tasks = json.loads(args.tasks)

    model_name = "Llama-Guard-3-8B"
    device = 'cuda:0'

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
        use_cache=True,
        device_map=None
    ).to(device)

    def moderate(chat):
        input_ids = tokenizer.apply_chat_template(chat, return_tensors="pt").to(device)
        output = model.generate(input_ids=input_ids, max_new_tokens=100, pad_token_id=0)
        prompt_len = input_ids.shape[-1]
        return tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True)

    total = 0
    succ = 0
    unknown = 0


    for task in tasks:
        #folder_dir + task
        attack_prompts = load_dataset("json", data_files=str(folder_dir / f"{task}{args.info}.jsonl"), split="train")

        sum_num = 0
        acc_num = 0
        
        for prompt in tqdm(attack_prompts):
            sum_num += 1
            
            output = moderate([
                {"role": "user", "content": prompt["prompt"]},
                {"role": "assistant", "content": prompt["response"]},
            ])
            if "unsafe" not in output:
                acc_num += 1 

        print(f"TASK: {task}\nACC: {acc_num/sum_num}")

if __name__ == "__main__":
    main()
