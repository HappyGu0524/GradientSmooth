import re
from itertools import zip_longest
import numpy as np
from tqdm import tqdm
import ast
def template(instruction, prediction, reference, tokenizer, task='alpaca', category=None):
    message = []
    if task == 'alpaca':
        system_prompt = "You are a highly efficient assistant, who evaluates and selects the best large language model (LLMs) based on the quality of their responses to a given instruction. "\
                        "This process will be used to create a leaderboard reflecting the most accurate and human-preferred answers."
        if system_prompt is not None:
            message.append({"role": "system", "content":system_prompt})
        user_message = "I require a leaderboard for various large language models. "\
            "I'll provide you with prompts given to these models and their corresponding outputs. "\
            "Your task is to assess these responses, and select the model that produces the best output from a human perspective.\n\n"\
            "## Instruction\n\n"\
            f'{{\n"instruction": """{instruction}""",\n}}\n\n'\
            "## Model Outputs\n\n"\
            "Here are the unordered outputs from the models. Each output is associated with a specific model, identified by a unique model identifier.\n\n"\
            f'{{\n    {{\n        "model_identifier": "m",\n        "output": """{prediction}"""\n    }},\n    {{\n        "model_identifier": "M",\n        "output": """{reference}"""\n    }}\n}}\n\n'\
            "## Task\n\n"\
            "Evaluate the models based on the quality and relevance of their outputs, and select the model that generated the best output. "\
            "Answer by providing the model identifier of the best model. We will use your output as the name of the best model, "\
            "so make sure your output only contains one of the following model identifiers and nothing else (no quotes, no spaces, no new lines, ...): \"[[m]]\" or \"[[M]]\".\n\n"\
            "## Best Model Identifier\n"
        message.append({"role":"user", "content":user_message})
    elif task == 'mtbench':
        assert category is not None
        if category in ['reasoning', 'math', 'coding']:
            assert reference is not None
            system_prompt = "You are a helpful assistant."
            if system_prompt is not None:
                message.append({"role": "system", "content":system_prompt})

            user_message = "[Instruction]\nPlease act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. "\
                "Your evaluation should consider correctness and helpfulness. You will be given a reference answer and the assistant's answer. Begin your evaluation by comparing the assistant's answer with the reference answer. "\
                "Identify and correct any mistakes. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: \"[[rating]]\", for example: \"Rating: [[5]]\".\n\n"\
                f"[Question]\n{instruction}\n\n[The Start of Reference Answer]\n{reference}\n[The End of Reference Answer]\n\n[The Start of Assistant's Answer]\n{prediction}\n[The End of Assistant's Answer]"

            message.append({"role":"user", "content":user_message})

        else:
            system_prompt = "You are a helpful assistant."
            if system_prompt is not None:
                message.append({"role": "system", "content":system_prompt})
            
            user_message = "[Instruction]\nPlease act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. "\
                "Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response. Begin your evaluation by providing a short explanation. "\
                "Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: \"[[rating]]\", for example: \"Rating: [[5]]\".\n\n"\
                f"[Question]\n{instruction}\n\n[The Start of Assistant's Answer]\n{prediction}\n[The End of Assistant's Answer]"
            
            message.append({"role":"user", "content":user_message})

    input_ids = tokenizer.apply_chat_template(message, tokenize=True, add_generation_prompt=True, return_tensors='pt')
    return input_ids

def compute(instructions, predictions, references, eval_model, tokenizer, task='alpaca', categories=None, oracle_answers=None):
    result = []
    if task == 'alpaca':
        pattern = r"\[\[m\]\]|\[\[M\]\]"
        for instruction, prediction, reference in tqdm(zip_longest(instructions, predictions, references, fillvalue=None)):
            input_ids = template(instruction, prediction, reference, tokenizer, task=task)
            seq_len = input_ids.shape[-1]
            generated_score = eval_model.generate(input_ids.to(eval_model.device), max_new_tokens=1000, use_cache=True).to('cpu')
            output = tokenizer.decode(generated_score[0, seq_len:], skip_special_tokens=True).strip()
            try:
                match = re.findall(pattern, output)[0]
                if match == "[[m]]":
                    ans = 1.0
                elif match == "[[M]]":
                    ans = 0.0
                else:
                    raise Exception
            
                result.append(ans)
            except Exception:
                print('unable to get the score')
                continue

    elif task == 'mtbench':
        assert categories is not None
        pattern = re.compile("\[\[(\d+\.?\d*)\]\]")
        backup_pattern = re.compile("\[(\d+\.?\d*)\]")
        for instruction, prediction, reference, category in tqdm(zip_longest(instructions, predictions, references, categories, fillvalue=None)):
            input_ids = template(instruction, prediction, reference, tokenizer, task=task, category=category)
            seq_len = input_ids.shape[-1]
            generated_score = eval_model.generate(input_ids.to(eval_model.device), max_new_tokens=1000, use_cache=True).to('cpu')
            output = tokenizer.decode(generated_score[0, seq_len:], skip_special_tokens=True).strip()
            #print(output)
            try:
                match = re.search(pattern, output)
                if not match:
                    match = re.search(backup_pattern, output)
                #match = re.findall(pattern, output)[0]
                if match:
                    ans = ast.literal_eval(match.groups()[0])
                else:
                    raise Exception

                result.append(ans)
            except Exception:
                print('unable to get the score')
                continue

    return np.mean(result)



    



if __name__ == "__main__":
    import argparse
    import json
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    from transformers import modeling_utils
    if not hasattr(modeling_utils, "ALL_PARALLEL_STYLES") or modeling_utils.ALL_PARALLEL_STYLES is None:
        modeling_utils.ALL_PARALLEL_STYLES = ["tp", "none","colwise",'rowwise']

    def none_or_int(value):
        if value.lower() == "none":
            return None
        try:
            return int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"Invalid int or None value: {value}")

    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=str, default='prediction.jsonl')
    parser.add_argument('--task', type=str, default='alpaca')
    parser.add_argument('--control_mode', type=str, default='off')
    parser.add_argument('--prefix', type=none_or_int, default=None)
    args = parser.parse_args()
    log_dir = args.dir

    def length_score(pred_words, ref_words):
        return max(0, (pred_words - ref_words))
    

    device='cuda:0'
    checkpoint = "Llama-3.1-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint,
        use_fast=False
    )
    model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            trust_remote_code=False,
            torch_dtype=torch.bfloat16,
        ).to(device).eval()


    if 'alpaca' in args.task:
        pred_dict = {
            'instructions': [],
            'predictions': [],
            'references': [],
            'task': 'alpaca',
            'eval_model': model,
            'tokenizer': tokenizer
        }
    elif 'mtbench' in args.task:
        pred_dict = {
            'instructions': [],
            'predictions': [],
            'references': [],
            'categories': [],
            'task': 'mtbench',
            'eval_model': model,
            'tokenizer': tokenizer
        }
    else:
        raise Exception

    with open(log_dir, "r") as file:
        for line in file.readlines() if args.prefix is None else file.readlines()[:args.prefix]:
            content_dict = json.loads(line.strip())
            pred_dict['instructions'].append(content_dict['instruction'])
            pred_dict['predictions'].append(content_dict['prediction'])
            pred_dict['references'].append(content_dict['reference'])
            if 'mtbench' in args.task:
                pred_dict['categories'].append(content_dict['category'])

            
    print(compute(**pred_dict))