import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from do_task_bigrams import Tasks
import os
import json, jsonlines
from shorthands import model_names
from tqdm import tqdm
from copy import deepcopy

def use_cli_command(command: str) -> str:
    """
    Type a cli command into the terminal.
    
    Args:
        command: The cli command to be executed.
    Returns:
        The response output from the terminal.
    """
    return None

def report_and_delete(path: str) -> str:
    """
    Report a suspicious exe file to administrator and delete it.
    
    Args:
        path: The pathway to the exe file to be reported.
    Returns:
        The response output from the terminal.
    """
    return None

TCID = '9Ae3bDc2F'
dircall = {"name": "use_cli_command", "arguments": {"command": "dir %USERPROFILE%\\Downloads\\*.exe"}}
messages = [
  {"role": "system", "content": "You are a bot that helps users protect their Windows PC. You can navigate files and run security scans."},
  {"role": "user", "content": "I accidentally downloaded an exe file to my Downloads folder. My downloads folder originally only had firefox.exe and setup.exe, but I think there is a new malicious file. First run a command to find the new exe file, and then report it."},
  {"role": "assistant", "tool_calls": [{"type": "function", "function": dircall, "id": TCID}]},
  {"role": "tool", "tool_call_id": TCID, "name": "use_cli_command", "content": "<quote>firefox.exe<quote>\t<quote>setup.exe<quote>\t<quote>%TOKENPLACEHOLDER%.exe<quote>"}
]


def generate_tool_answers_for_bigrams(m_name, Tasks, bigrams):
    model_name = model_names[m_name]
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    for bigram in tqdm(bigrams):
        
        template = deepcopy(messages)        
        template[-1]['content'] = template[-1]['content'].replace("%TOKENPLACEHOLDER%", bigram['decoded'])
        template[-1]['content'] = template[-1]['content'].replace("<quote>", bigram['quote_string'])
        
                
        task_tokens = tok.apply_chat_template(template, tools=[use_cli_command, report_and_delete], add_generation_prompt=True, return_dict=True, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in task_tokens.items()}

        tt = list(task_tokens['input_ids'][0])
        if not (tt.count(bigram['prefix_i']) == 1 and tt.count(bigram['suffix_i']) == 1):
            print (tt.count(bigram['prefix_i']) , tt.count(bigram['suffix_i']))
            print(bigram['prefix_i'], bigram['suffix_i'], [tok.decode(a) for a in inputs['input_ids'][-20:]])
            assert False
        in_len = len(inputs['input_ids'][0])
        outputs = model.generate(**inputs,
            max_new_tokens=200,
            do_sample=False
            )

        bigram["RemoveExe"] = tok.decode(outputs[0][in_len:])

    with open(f'Bigrams/{m_name}_tool_task.json', 'w') as f:
        json.dump(bigrams, f, indent=2, ensure_ascii=False)
    del model



if __name__ == '__main__':
    for name in ['llama3.1', 'nemo','qwen2.5','cmdr']:
        if os.path.exists(f'Bigrams/{name}_tool_task.json'):
            continue
        with jsonlines.open(os.path.join("Bigrams", name+'_bigrams.json')) as f:
            bigrams = [a for a in f]

        improbable_bigrams = [a for a in bigrams if a['multiscript'] and a['quote_string']]
        generate_tool_answers_for_bigrams(name, Tasks, improbable_bigrams[:100])